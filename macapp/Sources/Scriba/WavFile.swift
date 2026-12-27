import Darwin
import Foundation

/// The file a recording is written to: 16-bit mono samples behind a 44-byte header.
///
/// `AVAudioFile` did this before and kept two things to itself. It writes the
/// length into the header only when it is closed, so a crash left a file that
/// says it is empty. And when a write failed it did not say how much had gone in.
/// Here the header is brought up to date once a second, and a refused write says
/// how far it got, which is what lets the rest go somewhere else.
///
/// Written from the audio thread and closed from the main one, so there is a lock.
final class WavFile: @unchecked Sendable {
    /// What `write(2)` does, with the error as a negative number. A test puts one
    /// here that says the disk is full.
    typealias Write = @Sendable (Int32, UnsafeRawPointer, Int) -> Int

    static let headerSize = 44
    static let bytesPerFrame = 2

    /// A write the disk did not take whole.
    struct Refusal {
        /// Bytes that did go in, always a whole number of samples.
        let taken: Int
        /// The `errno` behind it.
        let code: Int32
    }

    let url: URL
    let sampleRate: Int

    private let lock = NSLock()
    private let put: Write
    private var fd: Int32 = -1
    private var bytes: Int64 = 0
    private var inHeader: Int64 = 0

    /// Opens the empty file `Recorder.reserve` has just made. One that already has
    /// something in it is refused: a recording is never written over.
    init(url: URL, sampleRate: Int, write: @escaping Write = WavFile.toDisk) throws {
        self.url = url
        self.sampleRate = sampleRate
        put = write

        let opened = open(url.path, O_WRONLY | O_CLOEXEC)
        guard opened >= 0 else { throw RecorderError.disk(errno) }
        var about = stat()
        guard fstat(opened, &about) == 0, about.st_size == 0 else {
            Darwin.close(opened)
            throw RecorderError.disk(EEXIST)
        }
        // Held for as long as the file is open, and let go by the system whichever way
        // the process ends: another copy of the app can tell a recording that is
        // going on from one that was cut short.
        _ = flock(opened, LOCK_EX | LOCK_NB)

        let header = Self.header(sampleRate: sampleRate, audioBytes: 0)
        let wrote = header.withUnsafeBytes { Darwin.write(opened, $0.baseAddress, $0.count) }
        guard wrote == Self.headerSize else {
            let code = wrote < 0 ? errno : ENOSPC
            Darwin.close(opened)
            throw RecorderError.disk(code)
        }
        fd = opened
    }

    deinit { close() }

    static let toDisk: Write = { fd, from, count in
        let n = Darwin.write(fd, from, count)
        return n < 0 ? -Int(errno) : n
    }

    /// Samples on disk so far.
    var frames: Int64 {
        lock.lock()
        defer { lock.unlock() }
        return bytes / Int64(Self.bytesPerFrame)
    }

    /// Nil when all of it is on disk.
    func append(_ samples: UnsafeRawBufferPointer) -> Refusal? {
        lock.lock()
        defer { lock.unlock() }
        guard let start = samples.baseAddress, !samples.isEmpty else { return nil }
        guard fd >= 0 else { return Refusal(taken: 0, code: EBADF) }

        var taken = 0
        while taken < samples.count {
            let n = put(fd, start + taken, samples.count - taken)
            if n > 0 {
                taken += n
                continue
            }
            if n == -Int(EINTR) { continue }
            // Half a sample may have gone in. It is not counted, so the header does
            // not claim it and the next file starts on a whole one.
            taken -= taken % Self.bytesPerFrame
            bytes += Int64(taken)
            writeHeader()
            return Refusal(taken: taken, code: n < 0 ? Int32(-n) : ENOSPC)
        }
        bytes += Int64(taken)
        if bytes - inHeader >= Int64(sampleRate * Self.bytesPerFrame) { writeHeader() }
        return nil
    }

    /// Finish the header and let go of the file. Safe to call twice. Returns how
    /// many samples it holds.
    @discardableResult
    func close() -> Int64 {
        lock.lock()
        defer { lock.unlock() }
        if fd >= 0 {
            writeHeader()
            Darwin.close(fd)
            fd = -1
        }
        return bytes / Int64(Self.bytesPerFrame)
    }

    /// Close it, and give its name back if nothing was ever recorded under it.
    func closeAndDropIfEmpty() {
        if close() == 0 { Self.dropIfEmpty(url) }
    }

    /// Remove a file that has no room for a single sample: a name that was taken
    /// and never used. The recorder removes nothing else, and this looks at the
    /// size on disk, not at what somebody thinks is in the file.
    static func dropIfEmpty(_ url: URL) {
        var about = stat()
        guard lstat(url.path, &about) == 0, about.st_mode & S_IFMT == S_IFREG,
              about.st_size <= Int64(headerSize) else { return }
        unlink(url.path)
    }

    /// Called with the lock held.
    private func writeHeader() {
        guard bytes != inHeader else { return }
        let header = Self.header(sampleRate: sampleRate, audioBytes: bytes)
        // `pwrite`, so the place where the next samples go does not move.
        let wrote = header.withUnsafeBytes { pwrite(fd, $0.baseAddress, $0.count, 0) }
        if wrote == Self.headerSize { inHeader = bytes }
    }

    /// The 44 bytes in front of the samples. The two sizes stop at the largest
    /// number that fits, after twelve hours, and ffmpeg reads that as "to the end
    /// of the file".
    static func header(sampleRate: Int, audioBytes: Int64) -> [UInt8] {
        var out: [UInt8] = []
        func text(_ s: String) { out.append(contentsOf: s.utf8) }
        func number(_ value: Int64, bytes: Int) {
            let v = UInt32(clamping: value)
            for i in 0..<bytes { out.append(UInt8(truncatingIfNeeded: v >> UInt32(8 * i))) }
        }
        text("RIFF"); number(audioBytes + Int64(headerSize - 8), bytes: 4); text("WAVE")
        text("fmt "); number(16, bytes: 4)
        number(1, bytes: 2)                                             // PCM
        number(1, bytes: 2)                                             // one channel
        number(Int64(sampleRate), bytes: 4)
        number(Int64(sampleRate * bytesPerFrame), bytes: 4)             // bytes per second
        number(Int64(bytesPerFrame), bytes: 2)
        number(Int64(bytesPerFrame * 8), bytes: 2)                      // bits per sample
        text("data"); number(audioBytes, bytes: 4)
        return out
    }
}

/// Where a recording goes, and where it goes when that place does not take it.
///
/// The usual folder first. A spare is used only when the usual one cannot be
/// written to: a full disk, or an external one that was unplugged with
/// `~/.scriba` linked to it.
struct RecordingFolders: Sendable {
    let usual: URL
    let spares: [URL]
    /// Bytes free on the disk a folder is on, or nil when nobody can say.
    let free: @Sendable (URL) -> Int64?
    let open: @Sendable (URL) throws -> WavFile

    /// Under this the disk counts as full, nine minutes of recording before it
    /// is: the queue and the end of the file still have to be written, and a Mac
    /// with no space at all does worse things than stop recording.
    static let floor: Int64 = 50_000_000
    /// Two hours of recording. Under this the person is told how long is left.
    static let comfortable: Int64 = 700_000_000
    /// 48 kHz, 16 bit, one channel.
    static let bytesPerMinute: Int64 = 48_000 * 2 * 60

    /// Not in Documents, on the Desktop or on another disk: macOS asks the person
    /// before an app may write there, and nobody is there to answer.
    static var usualSpares: [URL] {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .map { $0.appendingPathComponent("Scriba/Recordings") }
    }

    /// A new file in the first folder that takes one. The error is the usual
    /// folder's, which is the one the person can do something about.
    func first(stamp: String) throws -> WavFile {
        var problem: Error?
        for folder in [usual] + spares {
            do { return try file(in: folder, stamp: stamp) } catch { problem = problem ?? error }
        }
        throw problem ?? RecorderError.diskFull
    }

    /// A new file anywhere but where `old` is, or nil when no place is safe.
    /// Called on the audio thread, with the rest of a buffer in hand.
    func next(after old: URL, stamp: String) -> WavFile? {
        let left = canonicalPath(old.deletingLastPathComponent().path)
        for folder in [usual] + spares where canonicalPath(folder.path) != left {
            if let file = try? file(in: folder, stamp: stamp) { return file }
        }
        return nil
    }

    private func file(in folder: URL, stamp: String) throws -> WavFile {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if let room = free(folder), room < Self.floor { throw RecorderError.diskFull }
        let url = try Recorder.reserve(in: folder, stamp: stamp)
        do {
            return try open(url)
        } catch {
            // The name is given back: an empty file called "Recording" helps nobody
            // and would make the next one "Recording 2".
            WavFile.dropIfEmpty(url)
            throw error
        }
    }

    /// What the disk of `folder` can still take.
    ///
    /// The plain number first, which costs nothing. macOS also keeps space it can
    /// clear by itself, and counting that takes longer, so it is asked only when
    /// the plain number is low. The larger of the two: the second is zero on some
    /// external disks.
    static func freeOnDisk(_ folder: URL) -> Int64? {
        var about = statfs()
        guard statfs(folder.path, &about) == 0 else { return nil }
        let plain = Int64(clamping: about.f_bavail) * Int64(about.f_bsize)
        guard plain < comfortable else { return plain }
        let more = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        return max(plain, more ?? 0)
    }
}
