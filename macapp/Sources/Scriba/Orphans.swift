import Darwin
import Foundation

/// Recordings on disk that nothing in the window knows about.
///
/// The row in the queue is made at the Stop. A crash, a Force Quit or a flat
/// battery before that left an hour of conversation in a hidden folder that no
/// code ever read, and somebody who does not know the folder had lost it. The
/// folders are read at launch now, and what is in no list is offered: once,
/// without queueing or starting anything until the person says so.
enum Orphans {
    struct Found: Equatable, Sendable {
        let url: URL
        let seconds: Double
    }

    /// The recordings that were being written when the app was last alive. Empty
    /// after a Stop, so anything in it at launch was cut short.
    static let openKey = "openRecordings"
    /// The ones the person has already decided about: left where they are when
    /// offered, or taken out of the list by hand.
    static let settledKey = "settledRecordings"

    static func settled(in defaults: UserDefaults) -> Set<String> {
        Set(defaults.stringArray(forKey: settledKey) ?? [])
    }

    static func settle(_ paths: [String], in defaults: UserDefaults) {
        let all = settled(in: defaults).union(paths.map { canonicalPath($0) })
        defaults.set(all.sorted(), forKey: settledKey)
    }

    /// Wanted again after all.
    static func unsettle(_ path: String, in defaults: UserDefaults) {
        defaults.set(settled(in: defaults).subtracting([canonicalPath(path)]).sorted(),
                     forKey: settledKey)
    }

    /// Every recording in `folders` that is not in `known` or `settled`, oldest
    /// first. Nothing is written: a header that needs finishing is finished when
    /// the person takes the recording back.
    static func find(in folders: [URL], known: Set<String>, settled: Set<String>) -> [Found] {
        var found: [Found] = []
        for folder in folders {
            let files = (try? FileManager.default.contentsOfDirectory(
                at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
            for url in files where url.pathExtension.lowercased() == "wav" {
                let path = canonicalPath(url.path)
                guard !known.contains(path), !settled.contains(path),
                      // Another copy of the app may be recording it this minute.
                      !WavFile.isBeingRecorded(url),
                      let inside = WavFile.contents(of: url), inside.seconds >= 1
                else { continue }
                found.append(Found(url: url, seconds: inside.seconds))
            }
        }
        return found.sorted { $0.url.lastPathComponent < $1.url.lastPathComponent }
    }

    /// What the offer says. `cutShort` when one of them was open when the app died.
    static func offer(_ found: [Found], cutShort: Bool) -> String {
        let length = shortDuration(found.reduce(0) { $0 + $1.seconds })
        let what = found.count == 1
            ? "A recording of \(length) is on this Mac and in no list: \(found[0].url.lastPathComponent)."
            : "\(found.count) recordings, \(length) in all, are on this Mac and in no list."
        return cutShort ? "Scriba closed while it was recording. What was recorded is safe. " + what
                        : what + " Scriba may have closed while recording."
    }
}

// MARK: - what is really in a file

extension WavFile {
    /// The sound in a WAV file, measured on the file and not taken from its header.
    struct Contents: Equatable {
        let seconds: Double
        /// Bytes of sound on disk.
        let bytes: Int64
        /// Where the sound begins. Its size is written in the four bytes before.
        let start: Int64
        /// The header says there is less than there is: the file was never closed.
        let unfinished: Bool
    }

    /// Nil for a file that is not a WAV with sound in it.
    static func contents(of url: URL) -> Contents? {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        return contents(of: fd)
    }

    /// Bring the two sizes in the header up to what is on disk. Those eight bytes
    /// are all it writes: the sound is not touched, and a file that is closed as
    /// it should be, or still being recorded, is left alone. True when the file
    /// can be read to its end.
    @discardableResult
    static func finishHeader(of url: URL) -> Bool {
        let fd = open(url.path, O_RDWR | O_CLOEXEC)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0, let inside = contents(of: fd) else { return false }
        guard inside.unfinished else { return true }
        return write(inside.start + inside.bytes - 8, at: 4, in: fd)
            && write(inside.bytes, at: inside.start - 4, in: fd)
    }

    /// Whether somebody has it open for recording, this copy of the app or another.
    static func isBeingRecorded(_ url: URL) -> Bool {
        let fd = open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }
        return flock(fd, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK
    }

    private static func contents(of fd: Int32) -> Contents? {
        var about = stat()
        guard fstat(fd, &about) == 0 else { return nil }
        let size = Int64(about.st_size)
        guard name(in: fd, at: 0) == "RIFF", name(in: fd, at: 8) == "WAVE" else { return nil }

        var bytesPerSecond: Int64 = 0, block: Int64 = 0
        var at: Int64 = 12
        // `AVAudioFile` puts two chunks of padding before the sound, so the sound
        // is looked for and not assumed to start at 44.
        while at + 8 <= size, let id = name(in: fd, at: at), let said = number(in: fd, at: at + 4) {
            if id == "fmt " {
                bytesPerSecond = number(in: fd, at: at + 16) ?? 0
                block = (number(in: fd, at: at + 20) ?? 0) & 0xFFFF
            }
            if id == "data" {
                guard bytesPerSecond > 0, block > 0 else { return nil }
                let start = at + 8
                let there = (size - start) / block * block
                let next = start + said + (said & 1)
                // Something may rightly follow the sound, in chunks of its own.
                let complete = said >= there || (said > 0 && onlyChunks(in: fd, from: next, to: size))
                let bytes = complete ? min(said, there) : there
                guard bytes > 0 else { return nil }
                return Contents(seconds: Double(bytes) / Double(bytesPerSecond), bytes: bytes,
                                start: start, unfinished: !complete)
            }
            at += 8 + said + (said & 1)
        }
        return nil
    }

    /// Whether everything from `from` to `to` is whole chunks. Sound read as if it
    /// were chunks does not come out even.
    private static func onlyChunks(in fd: Int32, from: Int64, to: Int64) -> Bool {
        var at = from
        while at + 8 <= to {
            guard name(in: fd, at: at) != nil, let said = number(in: fd, at: at + 4) else { return false }
            at += 8 + said + (said & 1)
        }
        return at == to
    }

    /// Four printable characters, or nil.
    private static func name(in fd: Int32, at offset: Int64) -> String? {
        guard let bytes = fourBytes(in: fd, at: offset),
              bytes.allSatisfy({ (0x20...0x7E).contains($0) }) else { return nil }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func number(in fd: Int32, at offset: Int64) -> Int64? {
        guard let bytes = fourBytes(in: fd, at: offset) else { return nil }
        return bytes.reversed().reduce(Int64(0)) { ($0 << 8) | Int64($1) }
    }

    private static func fourBytes(in fd: Int32, at offset: Int64) -> [UInt8]? {
        var bytes = [UInt8](repeating: 0, count: 4)
        let n = bytes.withUnsafeMutableBytes { pread(fd, $0.baseAddress, 4, offset) }
        return n == 4 ? bytes : nil
    }

    private static func write(_ value: Int64, at offset: Int64, in fd: Int32) -> Bool {
        let v = UInt32(clamping: value)
        let bytes: [UInt8] = (0..<4).map { UInt8(truncatingIfNeeded: v >> UInt32(8 * $0)) }
        let n = bytes.withUnsafeBytes { pwrite(fd, $0.baseAddress, 4, offset) }
        return n == 4
    }
}
