import AVFoundation
import Combine
import Foundation
import Testing

@testable import Scriba

/// What can take a conversation away while it is being recorded, played to the
/// recorder with invented sound: a disk that fills, a crash, a second press, a
/// microphone that goes quiet. Nobody has to be in the room and nothing here
/// touches the real folders, disk or microphone.

// MARK: - stand-ins

/// A value the test changes and another thread reads.
final class Box<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value
    init(_ value: Value) { stored = value }
    var value: Value {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); defer { lock.unlock() }; stored = newValue }
    }
}

/// A disk that takes so many bytes and then refuses, as a full one does: the last
/// write goes in by half.
final class SmallDisk: @unchecked Sendable {
    private let lock = NSLock()
    private var room: Int
    private let code: Int32

    init(bytes: Int, then code: Int32 = ENOSPC) {
        room = bytes
        self.code = code
    }

    func take(_ fd: Int32, _ from: UnsafeRawPointer, _ count: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard room > 0 else { return -Int(code) }
        let n = WavFile.toDisk(fd, from, min(count, room))
        if n > 0 { room -= n }
        return n
    }
}

// MARK: - the file

struct WavFileTests {

    static func folder() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-wav-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// `count` samples counting up, so a lost or repeated one shows.
    static func ramp(_ count: Int, from start: Int = 0) -> [Int16] {
        (0..<count).map { Int16(truncatingIfNeeded: start + $0) }
    }

    @Test("a file that already holds something is never opened for writing")
    func neverWritesOver() throws {
        let dir = try Self.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("Recording.wav")
        try Data("somebody's conversation".utf8).write(to: url)
        #expect(throws: (any Error).self) { try WavFile(url: url, sampleRate: 48_000) }
        #expect(try Data(contentsOf: url) == Data("somebody's conversation".utf8))
        // Nor removed: only a file with no room for a sample is.
        let real = dir.appendingPathComponent("Real.wav")
        try Data(count: WavFile.headerSize + 2).write(to: real)
        WavFile.dropIfEmpty(real)
        #expect(FileManager.default.fileExists(atPath: real.path))
    }

    @Test("a refused write says how much went in, in whole samples, and the header counts only that")
    func refusal() throws {
        let dir = try Self.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = try Recorder.reserve(in: dir, stamp: "2026-12-24 10-00-00")
        let disk = SmallDisk(bytes: 1_001)          // half a sample too many
        let file = try WavFile(url: url, sampleRate: 48_000, write: { disk.take($0, $1, $2) })
        let samples = Self.ramp(1_000)
        let refusal = try #require(samples.withUnsafeBytes { file.append($0) })
        #expect(refusal.taken == 1_000)
        #expect(refusal.code == ENOSPC)
        #expect(file.close() == 500)
        #expect(try AVAudioFile(forReading: url).length == 500)
    }

    @Test("the two sizes in the header stop at the largest that fits instead of starting again from zero")
    func veryLong() {
        let header = WavFile.header(sampleRate: 48_000, audioBytes: 5_000_000_000)
        #expect(header.count == WavFile.headerSize)
        #expect(Array(header[4..<8]) == [255, 255, 255, 255])
        #expect(Array(header[40..<44]) == [255, 255, 255, 255])
    }
}

// MARK: - after a crash

struct OrphanTests {

    /// What `AVAudioFile` left on disk when the app died, byte for byte as read on
    /// 24 December 2026: two chunks of padding, and a size of zero for the sound.
    static func leftByAVAudioFile(_ samples: [Int16], saying size: UInt32 = 0) -> Data {
        var data = Data()
        func text(_ s: String) { data.append(contentsOf: s.utf8) }
        func number(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        text("RIFF"); number(4088); text("WAVE")
        text("JUNK"); number(28); data.append(Data(count: 28))
        // PCM and one channel, 48000 a second, 96000 bytes a second, two bytes of 16 bits.
        text("fmt "); number(16)
        number(0x0001_0001); number(48_000); number(96_000); number(0x0010_0002)
        text("FLLR"); number(4008); data.append(Data(count: 4008))
        text("data"); number(size)
        samples.withUnsafeBytes { data.append(contentsOf: $0) }
        return data
    }

    @Test("a file that was never closed is measured by its size, and its header finished without touching the sound")
    func finishes() throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("Recording.wav")
        let samples = WavFileTests.ramp(96_000)
        let before = Self.leftByAVAudioFile(samples)
        #expect(before.count == 4096 + 192_000)
        try before.write(to: url)

        let inside = try #require(WavFile.contents(of: url))
        #expect(inside.unfinished)
        #expect(inside.seconds == 2)
        #expect(try Data(contentsOf: url) == before)            // looking changes nothing

        #expect(WavFile.finishHeader(of: url))
        let after = try Data(contentsOf: url)
        #expect(after.count == before.count)
        #expect(after.dropFirst(4096) == before.dropFirst(4096))
        #expect(try AVAudioFile(forReading: url).length == 96_000)
        #expect(WavFile.contents(of: url)?.unfinished == false)
        // Asked again, it has nothing left to do.
        #expect(WavFile.finishHeader(of: url))
        #expect(try Data(contentsOf: url) == after)
    }

    @Test("a closed file with something after the sound is left as it is")
    func leavesOthersAlone() throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("Edited elsewhere.wav")
        var data = Self.leftByAVAudioFile(WavFileTests.ramp(48_000), saying: 96_000)
        data.append(contentsOf: "LIST".utf8)
        data.append(contentsOf: [4, 0, 0, 0])
        data.append(contentsOf: "INFO".utf8)
        try data.write(to: url)
        #expect(WavFile.contents(of: url)?.unfinished == false)
        #expect(WavFile.finishHeader(of: url))
        #expect(try Data(contentsOf: url) == data)
    }

    @Test("a file that is being recorded is neither offered nor touched")
    func leavesTheRunningOne() throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = try Recorder.reserve(in: dir, stamp: "2026-12-24 10-00-00")
        let file = try WavFile(url: url, sampleRate: 48_000)
        _ = WavFileTests.ramp(120_000).withUnsafeBytes { file.append($0) }
        #expect(WavFile.isBeingRecorded(url))
        #expect(!WavFile.finishHeader(of: url))
        #expect(Orphans.find(in: [dir], known: [], settled: []).isEmpty)
        file.close()
        #expect(!WavFile.isBeingRecorded(url))
        #expect(Orphans.find(in: [dir], known: [], settled: []).map(\.seconds) == [2.5])
    }

    @Test("what is in a list, what was settled, what is too short and what is not a recording are not offered")
    func offersOnlyTheLost() throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        func put(_ name: String, seconds: Double) throws -> String {
            let url = dir.appendingPathComponent(name)
            try Self.leftByAVAudioFile(WavFileTests.ramp(Int(seconds * 48_000))).write(to: url)
            return canonicalPath(url.path)
        }
        let queued = try put("a.wav", seconds: 3), left = try put("b.wav", seconds: 3)
        _ = try put("c.wav", seconds: 3)
        _ = try put("d.wav", seconds: 0.5)
        try Data("not a recording".utf8).write(to: dir.appendingPathComponent("e.wav"))
        let nowhere = dir.appendingPathComponent("no such folder")
        let found = Orphans.find(in: [dir, nowhere], known: [queued], settled: [left])
        #expect(found.map(\.url.lastPathComponent) == ["c.wav"])
    }
}

// MARK: - the disk

@MainActor
struct FullDiskTests {

    /// A recorder in `folder` whose disk refuses after `bytes`.
    static func recorder(_ folder: InputChangeTests.Folder, _ engine: FakeEngine, disk: SmallDisk,
                         spares: [URL] = []) async -> Recorder {
        let usual = folder.url.path
        let recorder = Recorder(
            directory: folder.url, defaults: folder.defaults,
            makeEngine: { engine }, microphoneAllowed: { true },
            spares: spares, freeSpace: { _ in nil },
            openFile: { url in
                guard url.deletingLastPathComponent().path == usual else {
                    return try WavFile(url: url, sampleRate: 48_000)
                }
                return try WavFile(url: url, sampleRate: 48_000, write: { disk.take($0, $1, $2) })
            })
        await recorder.start(language: "en")
        return recorder
    }

    @Test("a full disk with nowhere else to go ends the recording, keeps what there is, and says so")
    func stopsWhenFull() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await Self.recorder(folder, engine, disk: SmallDisk(bytes: 2 * 96_000))
        var ended: [URL?] = []
        let watch = recorder.stoppedItself.sink { ended.append($0) }
        defer { watch.cancel() }

        await InputChangeTests.play(engine, 1.5)
        #expect(recorder.isRecording)
        await InputChangeTests.play(engine, 1.5)
        #expect(await eventually { !recorder.isRecording })

        let url = try #require(ended.first ?? nil)
        #expect(ended.count == 1)
        #expect(try AVAudioFile(forReading: url).length == 2 * 48_000)
        #expect(try InputChangeTests.loudness(of: url, lastSeconds: 1) > 0.1)
        let warning = try #require(recorder.warning)
        #expect(warning.contains("The disk is full"))
        #expect(warning.contains("2 s, is kept"))
    }

    @Test("a disk that goes away sends the recording to the other folder, with nothing lost on the way")
    func goesOnElsewhere() async throws {
        let folder = InputChangeTests.Folder(), spare = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        // Refused in the middle of a sample, in the middle of a buffer.
        let recorder = await Self.recorder(folder, engine, disk: SmallDisk(bytes: 2 * 96_000 + 1, then: EIO),
                                           spares: [spare.url])
        var closed: [URL] = []
        let watch = recorder.partClosed.sink { closed.append($0) }
        defer { watch.cancel() }

        for _ in 0..<40 { engine.deliver(seconds: 0.1) }
        #expect(await eventually { !closed.isEmpty })
        #expect(recorder.isRecording)
        #expect(recorder.notes.count == 1)
        #expect(recorder.notes.first?.contains("taken out") == true)
        #expect(recorder.notes.first?.contains("goes on in") == true)
        #expect(recorder.writingTo?.path == spare.url.path)

        let last = try #require(await recorder.stop())
        #expect(last.deletingLastPathComponent().path == spare.url.path)
        #expect(closed.count == 1)                          // told once, not again at the stop
        let first = try AVAudioFile(forReading: try #require(closed.first))
        let second = try AVAudioFile(forReading: last)
        #expect(first.length == 2 * 48_000)
        // Against the same sound on a disk that takes everything, and not against four
        // seconds: the converter holds a few hundred samples back for the next buffer.
        let sound = InputChangeTests.Folder()
        let same = FakeEngine(format: InputChangeTests.format(48_000))
        let untroubled = await Self.recorder(sound, same, disk: SmallDisk(bytes: .max))
        for _ in 0..<40 { same.deliver(seconds: 0.1) }
        let whole = try AVAudioFile(forReading: try #require(await untroubled.stop())).length
        #expect(whole > 4 * 48_000 - 1000)
        #expect(first.length + second.length == whole)
        // On a whole sample: one byte off and the tone would be noise at full scale.
        let loudest = try InputChangeTests.loudness(of: last, lastSeconds: 0.9)
        #expect(loudest > 0.1 && loudest < 0.4)
        #expect(recorder.warning?.contains("last part") == true)
    }

    @Test("a part is handed over even when Stop comes before anybody was told that the disk changed")
    func partIsNotForgotten() async throws {
        let folder = InputChangeTests.Folder(), spare = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await Self.recorder(folder, engine, disk: SmallDisk(bytes: 2 * 96_000),
                                           spares: [spare.url])
        var closed: [URL] = []
        let watch = recorder.partClosed.sink { closed.append($0) }
        defer { watch.cancel() }
        engine.deliver(seconds: 4)
        #expect(recorder.finishRecording() != nil)          // no turn for the main thread in between
        #expect(closed.count == 1)
        await idle(0.1)
        #expect(closed.count == 1)
    }

    @Test("with no room on the disk it does not start, says why, and leaves no file")
    func refusesWithoutRoom() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                spares: [], freeSpace: { _ in 10_000_000 })
        await recorder.start(language: "en")
        guard case .failed(let why) = recorder.state else {
            Issue.record("it started with ten megabytes free")
            return
        }
        #expect(why.contains("disk is full"))
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.url.path).isEmpty)
    }

    @Test("with no room in the usual folder it starts in the other one, and says which")
    func startsInTheSpare() async throws {
        let folder = InputChangeTests.Folder(), spare = InputChangeTests.Folder()
        let usual = folder.url.path
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                spares: [spare.url],
                                freeSpace: { $0.path == usual ? 10_000_000 : nil })
        await recorder.start(language: "en")
        #expect(recorder.isRecording)
        #expect(recorder.notes.first?.contains(spare.url.lastPathComponent) == true)
        #expect(recorder.writingTo?.path == spare.url.path)
        await InputChangeTests.play(engine, 1.2)
        let url = try #require(await recorder.stop())
        #expect(url.deletingLastPathComponent().path == spare.url.path)
    }

    @Test("a disk that is filling up is said while there is time, unsaid when there is room again, and left before it is full")
    func lowSpace() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let room = Box<Int64?>(300_000_000)
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                spares: [], freeSpace: { _ in room.value })
        recorder.watchPause = 0.05
        await recorder.start(language: "en")
        // Sound all the time: a microphone that gives nothing is the worse news and
        // would be said instead.
        #expect(await eventually {
            engine.deliver(seconds: 0.1)
            return recorder.alarm == .lowSpace(minutes: 40)
        })
        room.value = 5_000_000_000
        #expect(await eventually {
            engine.deliver(seconds: 0.1)
            return recorder.alarm == nil
        })

        await InputChangeTests.play(engine, 1.5)
        room.value = 20_000_000
        // It ends with the next sound that arrives, and what there was is kept.
        #expect(await eventually {
            engine.deliver(seconds: 0.1)
            return !recorder.isRecording
        })
        let url = try #require(recorder.finished)
        #expect(try AVAudioFile(forReading: url).length >= 70_000)
        #expect(recorder.warning?.contains("The disk is full") == true)
    }
}

// MARK: - the lists that say where a recording is

struct ListsOnDiskTests {

    @Test("a row whose disk is not connected comes back with the list, saying so; a file that is gone does not")
    func missingDisk() {
        let saved = [Queue.Saved(path: "/Volumes/Archive/talk.m4a", language: "it", speakers: 2),
                     Queue.Saved(path: "/Volumes/Here/gone.m4a"),
                     Queue.Saved(path: "/recordings/gone.m4a")]
        let queue = Queue.restore(saved, exists: { $0 == "/Volumes/Here" })
        #expect(queue.items.map(\.url.path) == ["/Volumes/Archive/talk.m4a"])
        #expect(queue.items.first?.language == "it")
        #expect(queue.items.first?.note?.isWarning == true)
        // And it is still in the list that is saved next.
        #expect(queue.saved.map(\.path) == ["/Volumes/Archive/talk.m4a"])
    }

    @Test("what was said of a recording is saved with its row, also while its disk is away")
    func saidIsSaved() throws {
        var queue = Queue()
        queue.add([(url: URL(fileURLWithPath: "/Volumes/Archive/talk.wav"), collection: "")])
        queue.items[0].say("The recording came out silent.", isWarning: true)
        let data = try JSONEncoder().encode(queue.saved)
        let saved = try JSONDecoder().decode([Queue.Saved].self, from: data)

        let back = Queue.restore(saved, exists: { _ in true })
        #expect(back.items.first?.note == queue.items[0].note)
        let away = Queue.restore(saved, exists: { _ in false })
        #expect(away.items.first?.note?.text.contains("is not connected") == true)
        #expect(away.saved == saved)
    }

    @Test("a file that changed in the last seconds is still arriving")
    func stillArriving() throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("memo.wav")
        try Data(count: 1_000).write(to: url)
        #expect(Inbox.isStillArriving(url))
        #expect(!Inbox.isStillArriving(url, now: Date().addingTimeInterval(60)))
        #expect(!Inbox.isStillArriving(dir.appendingPathComponent("nothing.wav")))
    }
}

// MARK: - what the model does with it

extension StandInInterpreterTests {

    /// Beside the other suites that swap the interpreter, because a `Rig` does.
    @MainActor
    struct RecordingModelTests {

        @Test("when the microphone becomes another one the pane names it, and the notification does not")
        func microphoneChanges() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            rig.frontmost = false
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            engine.inputName = "MacBook Air Microphone"
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true },
                                    freeSpace: { _ in nil })
            recorder.watchPause = 0.05
            let model = rig.model(recorder: recorder)
            await model.startRecording()
            // Sound all the time, so nothing else is wrong with it.
            #expect(await eventually {
                engine.deliver(seconds: 0.1)
                return recorder.inputName == "MacBook Air Microphone"
            })
            #expect(recorder.notes.isEmpty)
            engine.inputName = "Ada's AirPods"
            #expect(await eventually {
                engine.deliver(seconds: 0.1)
                return !recorder.notes.isEmpty
            })
            #expect(recorder.notes.count == 1)
            #expect(recorder.notes.first?.contains("changed to Ada's AirPods at") == true)
            #expect(rig.notifier.posted.map(\.body).contains("The recording goes on with another microphone."))
            #expect(!rig.notifier.posted.contains { $0.body.contains("Ada") })
            // A loose cable: the pane writes every change down, and one minute has one notice.
            engine.inputName = "MacBook Air Microphone"
            #expect(await eventually {
                engine.deliver(seconds: 0.1)
                return recorder.notes.count == 2
            })
            #expect(rig.notifier.posted.filter { $0.body.contains("another microphone") }.count == 1)
            model.closeRecording()
        }

        @Test("a dead microphone is told outside the window with Scriba in front too, once for each time and not in a stream")
        func deadMicrophoneIsTold() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            rig.frontmost = true                // the window closed changes nothing about this
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true },
                                    freeSpace: { _ in nil })
            recorder.watchPause = 0.05
            recorder.gapAllowed = 3600
            let model = rig.model(recorder: recorder)
            let words = "Nothing is coming from the microphone."
            func goesQuiet() async -> Bool { await eventually { recorder.alarm == .nothingArriving } }
            func comesBack() async -> Bool {
                await eventually {
                    engine.deliver(seconds: 0.1)
                    return recorder.alarm == nil
                }
            }

            await model.startRecording()
            await InputChangeTests.play(engine, 1.5)
            #expect(await goesQuiet())
            let opened = engine.starts
            #expect(await eventually { engine.starts >= opened + 2 })
            #expect(rig.notifier.posted.map(\.body) == [words])
            // Back for a moment and gone again: the same news.
            #expect(await comesBack())
            #expect(await goesQuiet())
            #expect(rig.notifier.posted.map(\.body) == [words])
            // Later it is news again.
            #expect(await comesBack())
            model.tellAgainAfter = 0
            #expect(await goesQuiet())
            #expect(rig.notifier.posted.map(\.body) == [words, words])
            model.closeRecording()
        }

        @Test("a double click on Record starts a recording and leaves it on; a double click on Stop does not start another")
        func doubleClick() async {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true })
            let model = rig.model(recorder: recorder)

            #expect(model.accepts(.start, at: 100))
            await model.startRecording()
            // The second click finds the same button, which says Stop by now.
            #expect(!model.accepts(.stop, at: 100.3))
            // And held down for three seconds it is still one press.
            for i in 1...30 { #expect(!model.accepts(.stop, at: 100.3 + Double(i) / 10)) }
            #expect(recorder.isRecording)
            await InputChangeTests.play(engine, 1.2)

            #expect(model.accepts(.stop, at: 110))
            #expect(model.closeRecording() != nil)
            #expect(!model.accepts(.start, at: 110.2))
            #expect(model.queue.items.count == 1)
            #expect(model.accepts(.start, at: 120))
        }

        @Test("a recording cut short by a crash is offered at the next launch, joins the queue only when asked, and is offered once")
        func orphanIsOffered() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            func launch() -> AppModel {
                rig.model(recorder: Recorder(directory: folder.url, defaults: folder.defaults,
                                             makeEngine: { engine }, microphoneAllowed: { true },
                                             spares: []))
            }
            // The file as a crash leaves it, and what the recorder had written down.
            let lost = folder.url.appendingPathComponent("Recording 2026-12-24 10-00-00.wav")
            try OrphanTests.leftByAVAudioFile(WavFileTests.ramp(96_000)).write(to: lost)
            folder.defaults.set([lost.path], forKey: Orphans.openKey)

            let model = launch()
            await model.findOrphans()
            #expect(model.orphans.map(\.seconds) == [2])
            #expect(model.orphanOffer.contains("Scriba closed while it was recording"))
            #expect(model.queue.isEmpty)
            #expect(rig.asked().isEmpty)

            await model.takeOrphansBack()
            #expect(model.orphans.isEmpty)
            #expect(model.queue.items.map(\.path) == [canonicalPath(lost.path)])
            #expect(model.queue.items.first?.state == .waiting)
            #expect(rig.asked().isEmpty)                    // nothing started
            #expect(try AVAudioFile(forReading: lost).length == 96_000)

            // Taken out of the list by hand, it is not offered again.
            model.dismiss(model.queue.items[0])
            let next = launch()
            await next.findOrphans()
            #expect(next.orphans.isEmpty)
            #expect(FileManager.default.fileExists(atPath: lost.path))
        }

        @Test("with the list of transcripts unreadable only a recording that was cut short is offered")
        func orphansWithoutAList() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let cut = folder.url.appendingPathComponent("cut.wav")
            let old = folder.url.appendingPathComponent("old.wav")
            try OrphanTests.leftByAVAudioFile(WavFileTests.ramp(96_000)).write(to: cut)
            try OrphanTests.leftByAVAudioFile(WavFileTests.ramp(96_000)).write(to: old)
            folder.defaults.set([cut.path], forKey: Orphans.openKey)
            let model = rig.model(recorder: Recorder(directory: folder.url, defaults: folder.defaults,
                                                     spares: []))
            model.store.problem = "The engine exited with code 1."
            await model.findOrphans()
            #expect(model.orphans.map(\.url.lastPathComponent) == ["cut.wav"])
            // Read at last: the other one is looked for then.
            model.store.problem = nil
            await model.findOrphans()
            #expect(model.orphans.count == 2)
            model.leaveOrphans()
            #expect(model.queue.isEmpty)
            #expect(FileManager.default.fileExists(atPath: old.path))
        }

        @Test("the inbox missing once does not bring back what was swiped away, and a file being copied in waits for the next look")
        func inboxAway() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let inbox = rig.dir.appendingPathComponent("inbox")
            try FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
            let memo = inbox.appendingPathComponent("memo.wav")
            let copying = inbox.appendingPathComponent("copying.wav")
            for url in [memo, copying] { try Data(count: 200 * 1024).write(to: url) }
            let old = [FileAttributeKey.modificationDate: Date().addingTimeInterval(-3_600)]
            try FileManager.default.setAttributes(old, ofItemAtPath: memo.path)
            model.remember(dismissed: memo.path)

            await model.adoptInbox(from: rig.dir.appendingPathComponent("not mounted")).value
            #expect(Dismissed.load(from: rig.defaults) == [canonicalPath(memo.path)])
            await model.adoptInbox(from: inbox).value
            #expect(model.queue.isEmpty)
            try FileManager.default.setAttributes(old, ofItemAtPath: copying.path)
            await model.adoptInbox(from: inbox).value
            #expect(model.queue.items.map { $0.url.lastPathComponent } == ["copying.wav"])
        }

        @Test("a recording made here and taken out of the list says where it still is")
        func removedButKept() async {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true })
            let model = rig.model(recorder: recorder)
            await model.startRecording()
            await InputChangeTests.play(engine, 1.2)
            let url = await model.stopRecording()
            let item = model.queue.items[0]
            #expect(model.dismiss(item) == Recorder.shown(folder.url))
            #expect(model.queue.isEmpty)
            #expect(url.map { FileManager.default.fileExists(atPath: $0.path) } == true)
            #expect(Orphans.settled(in: rig.defaults).contains(item.path))
            // Taken back, the row is as it was and the recording is wanted again.
            model.putBack(item, at: 0)
            #expect(model.queue.items == [item])
            #expect(!Orphans.settled(in: rig.defaults).contains(item.path))
            // Somebody else's file is where they left it, and they know where.
            #expect(model.dismiss(rig.add("a.m4a", to: model)) == nil)
        }

        @Test("what a row says went wrong with its recording is still there at the next launch")
        func saidSurvivesAQuit() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true })
            let model = rig.model(recorder: recorder)
            await model.startRecording()
            engine.deliver(seconds: 2, amplitude: 0)
            #expect(model.closeRecording() != nil)          // what the quit does
            let note = try #require(model.queue.items.first?.note)
            #expect(note.isWarning && note.text.contains("came out silent"))
            #expect(rig.model().queue.items.first?.note == note)
        }

        @Test("where a recording is, is said after looking")
        func leftBehind() throws {
            let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
            let url = dir.appendingPathComponent("talk.wav")
            #expect(whatIsLeft(of: url.path, madeHere: true) == "was not found in \(Recorder.shown(dir)).")
            #expect(whatIsLeft(of: url.path, madeHere: false).hasPrefix("was not found"))
            try Data(count: 10).write(to: url)
            #expect(whatIsLeft(of: url.path, madeHere: true) == "is still in \(Recorder.shown(dir)).")
            #expect(whatIsLeft(of: url.path, madeHere: false) == "was not touched.")
            #expect(deletionText(recordingIsThere: true).contains("can be made again from the recording"))
            #expect(deletionText(recordingIsThere: false).contains("none of this can be made again"))
        }

        @Test("a memo swiped out of the queue and put back is offered again after the next launch")
        func undoneDismissal() {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            rig.add("a.m4a", to: model)
            rig.add("b.m4a", to: model)
            model.queue.items[1].collection = Inbox.collection
            model.queue.items[1].language = "es"
            let item = model.queue.items[1]
            model.dismiss(item)
            #expect(Dismissed.load(from: rig.defaults) == [item.path])
            model.putBack(item, at: 1)
            #expect(Dismissed.load(from: rig.defaults).isEmpty)
            #expect(model.queue.items.map(\.id).last == item.id)
            #expect(model.queue.items.last?.language == "es")
            // Pressed twice, or added again meanwhile: still one row.
            model.putBack(item, at: 0)
            #expect(model.queue.items.count == 2)
        }

        @Test("while it records it is written down which file is open, and no longer after the Stop")
        func openFileIsWrittenDown() async {
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true })
            await recorder.start(language: "en")
            #expect(folder.defaults.stringArray(forKey: Orphans.openKey)?.count == 1)
            await InputChangeTests.play(engine, 1.2)
            recorder.finishRecording()
            #expect(folder.defaults.stringArray(forKey: Orphans.openKey) == nil)
        }

        @Test("each command does what its name says: Record never stops a recording, Stop never starts one")
        func oneCommandEach() async {
            let rig = Rig(); defer { rig.cleanup() }
            let folder = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                    makeEngine: { engine }, microphoneAllowed: { true })
            let model = rig.model(recorder: recorder)
            var ended: [UUID?] = []
            let watch = model.recordingEnded.sink { ended.append($0) }
            defer { watch.cancel() }

            #expect(!model.accepts(.stop, at: 100))
            await model.startRecording()
            #expect(!model.accepts(.start, at: 110))
            #expect(recorder.isRecording)
            await InputChangeTests.play(engine, 1.2)
            // Stopped from the menu: the window hears of it and leaves the pane.
            model.closeRecording()
            #expect(ended == [model.queue.items.first?.id])
        }

        @Test("a part closed by a full disk is in the queue while the recording goes on, and somebody looking elsewhere is told")
        func partIsQueued() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            rig.frontmost = false
            let folder = InputChangeTests.Folder(), spare = InputChangeTests.Folder()
            let engine = FakeEngine(format: InputChangeTests.format(48_000))
            let disk = SmallDisk(bytes: 2 * 96_000)
            let usual = folder.url.path
            let room = Box<Int64?>(nil)
            let recorder = Recorder(
                directory: folder.url, defaults: folder.defaults,
                makeEngine: { engine }, microphoneAllowed: { true },
                spares: [spare.url], freeSpace: { _ in room.value },
                openFile: { url in
                    guard url.deletingLastPathComponent().path == usual else {
                        return try WavFile(url: url, sampleRate: 48_000)
                    }
                    return try WavFile(url: url, sampleRate: 48_000, write: { disk.take($0, $1, $2) })
                })
            recorder.watchPause = 0.05
            let model = rig.model(recorder: recorder)
            await model.startRecording()
            await InputChangeTests.play(engine, 3)
            #expect(await eventually { model.queue.items.count == 1 })
            #expect(recorder.isRecording)
            #expect(model.queue.items.first?.note?.isWarning == true)

            // The notification has fixed words: no file, no folder, no number.
            room.value = 300_000_000
            #expect(await eventually {
                engine.deliver(seconds: 0.1)
                return rig.notifier.posted.contains { $0.body == "The recording is running out of disk space." }
            })
            #expect(rig.notifier.posted.allSatisfy { $0.aboutTheMicrophone })

            await InputChangeTests.play(engine, 1)
            #expect(await model.stopRecording() != nil)
            #expect(model.queue.items.count == 2)
            #expect(model.queue.items.allSatisfy { $0.state == .waiting })
        }
    }
}

// MARK: - the speech model taking its time

/// A few milliseconds that pass even in a task that was cancelled, as a speech
/// model that does not listen would let them pass.
func aMoment() async {
    await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.01) { done.resume() }
    }
}

@MainActor
struct LateLiveTextTests {

    /// A recorder whose speech model is ready when `ready` says so.
    static func recorder(_ folder: InputChangeTests.Folder, _ engine: FakeEngine,
                         _ live: FakeLive, ready: Box<Bool>) -> Recorder {
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                makeLive: { _, _ in
                                    while !ready.value { await aMoment() }
                                    return live
                                })
        recorder.liveTextEnabled = true
        return recorder
    }

    @Test("what is said while the speech model loads is recorded, and the text joins when it can")
    func recordsWhileLoading() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let live = FakeLive(), ready = Box(false)
        let recorder = Self.recorder(folder, engine, live, ready: ready)
        await recorder.start(language: "en")
        #expect(recorder.isRecording)
        #expect(recorder.live.preparing)
        await InputChangeTests.play(engine, 1.5)
        #expect(live.fed == 0)

        // The microphone changes meanwhile: the text has to hear the new one.
        engine.changeInput(to: InputChangeTests.format(16_000), notify: false)
        await recorder.inputChanged()

        ready.value = true
        #expect(await eventually { recorder.hasLiveText })
        #expect(!recorder.live.preparing)
        #expect(live.followed == [16_000])
        await InputChangeTests.play(engine, 1.5)
        #expect(live.fed == 1)
        let url = try #require(await recorder.stop())
        #expect(try AVAudioFile(forReading: url).length >= 3 * 48_000 - 8_000)
    }

    @Test("a speech model that is ready after the Stop is let go, not given to the next recording")
    func readyTooLate() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let live = FakeLive(), ready = Box(false)
        let recorder = Self.recorder(folder, engine, live, ready: ready)
        await recorder.start(language: "en")
        await InputChangeTests.play(engine, 1.5)
        #expect(await recorder.stop() != nil)
        recorder.liveTextEnabled = false
        await recorder.start(language: "en")
        ready.value = true
        #expect(await eventually { live.finished })
        #expect(!recorder.hasLiveText)
        await InputChangeTests.play(engine, 1.5)
        #expect(live.fed == 0)
        #expect(await recorder.stop() != nil)
    }

    @Test("a speech model that gives up half way is said in the pane, and the recording goes on")
    func givesUp() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let live = FakeLive()
        let recorder = await InputChangeTests.recording(folder, engine: engine, live: live)
        await InputChangeTests.play(engine, 1.2)
        live.onFailure?(RecorderError.liveNeedsNewerSystem)
        #expect(await eventually { !recorder.hasLiveText })
        #expect(recorder.live.unavailable?.contains("The recording goes on") == true)
        let before = live.fed
        await InputChangeTests.play(engine, 1.2)
        #expect(live.fed == before)
        #expect(await recorder.stop() != nil)
    }

    @Test("a speech model that cannot be had costs the text and not the recording")
    func noModel() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                makeLive: { _, _ in throw RecorderError.liveNeedsNewerSystem })
        recorder.liveTextEnabled = true
        await recorder.start(language: "en")
        await InputChangeTests.play(engine, 1.5)
        #expect(await eventually { recorder.live.unavailable != nil })
        #expect(!recorder.live.preparing)
        #expect(recorder.isRecording)
        #expect(await recorder.stop() != nil)
    }
}

// MARK: - a microphone that goes quiet

@MainActor
struct QuietMicrophoneTests {

    static func recorder(_ folder: InputChangeTests.Folder, _ engine: FakeEngine) async -> Recorder {
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true },
                                freeSpace: { _ in nil })
        recorder.watchPause = 0.05
        recorder.restartPause = 0.01
        recorder.gapAllowed = 3600          // see InputChangeTests.recording
        await recorder.start(language: "en")
        return recorder
    }

    @Test("a microphone that stops delivering is said on screen and opened again, and the recording goes on in the same file")
    func stalled() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await Self.recorder(folder, engine)
        await InputChangeTests.play(engine, 1.5)
        // Nothing arrives any more, and the system sends no notice.
        #expect(await eventually { recorder.alarm == .nothingArriving })
        #expect(recorder.meter.peak == 0)
        #expect(await eventually { engine.starts >= 2 && engine.running })
        #expect(recorder.isRecording)
        // It comes back: the alarm goes by itself.
        #expect(await eventually {
            engine.deliver(seconds: 0.1)
            return recorder.alarm == nil
        })
        let url = try #require(await recorder.stop())
        #expect(try AVAudioFile(forReading: url).length > 72_000)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.url.path).count == 1)
        #expect(recorder.warning == nil)
    }

    @Test("the alarm stays up for as long as nothing arrives, though the microphone opens every time")
    func alarmStaysUp() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await Self.recorder(folder, engine)
        await InputChangeTests.play(engine, 1.5)
        #expect(await eventually { recorder.alarm == .nothingArriving })
        var wentAway = false
        let watch = recorder.$alarm.sink { if $0 == nil { wentAway = true } }
        // Opened twice more, well, with nothing coming out of it.
        let opened = engine.starts
        #expect(await eventually { engine.starts >= opened + 2 })
        #expect(!wentAway)
        watch.cancel()
        recorder.finishRecording()
    }

    @Test("silence half way is said while there is time, even after a good start, and unsaid at the first word")
    func mutedHalfWay() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await Self.recorder(folder, engine)
        engine.deliver(seconds: 1)
        engine.deliver(seconds: 61, amplitude: 0)
        #expect(await eventually {
            engine.deliver(seconds: 0.1, amplitude: 0)
            return recorder.alarm == .onlySilence
        })
        #expect(await eventually {
            engine.deliver(seconds: 0.1)
            return recorder.alarm == nil
        })
        engine.deliver(seconds: 301, amplitude: 0)
        #expect(await recorder.stop() != nil)
        #expect(recorder.warning?.contains("The last 5 min are silent") == true)
        #expect(recorder.alarm == nil)
    }

    @Test("a cable knocked out and put back a while later does not end the recording, and is said meanwhile")
    func cableKnockedOut() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        let recorder = await InputChangeTests.recording(folder, engine: engine)
        recorder.restartAttempts = 100_000
        await InputChangeTests.play(engine, 1.5)
        var ended = 0
        let watch = recorder.stoppedItself.sink { _ in ended += 1 }
        defer { watch.cancel() }

        engine.changeInput(to: nil)
        #expect(await eventually { recorder.alarm == .microphoneGone })
        #expect(recorder.isRecording)
        engine.format = InputChangeTests.format(48_000)
        #expect(await eventually { recorder.alarm == nil && engine.running })
        #expect(recorder.isRecording)
        #expect(recorder.notes.first?.contains("is back") == true)

        await InputChangeTests.play(engine, 1.5)
        let url = try #require(await recorder.stop())
        #expect(ended == 0)
        #expect(try AVAudioFile(forReading: url).length >= 140_000)
    }

    @Test("ten seconds are enough when nothing was ever heard, and a pause in a conversation is not silence")
    func howQuietIsTooQuiet() {
        #expect(Recorder.isTooQuiet((loudest: 0, quiet: 10)))
        #expect(!Recorder.isTooQuiet((loudest: 0, quiet: 9)))
        #expect(!Recorder.isTooQuiet((loudest: 0.3, quiet: 45)))
        #expect(Recorder.isTooQuiet((loudest: 0.3, quiet: 60)))
    }

    @Test("time that is not in the file is said at the end")
    func gap() throws {
        #expect(Recorder.gapMessage(passed: 3_600, recorded: 3_597) == nil)
        #expect(Recorder.gapMessage(passed: 1, recorded: 300) == nil)
        let slept = try #require(Recorder.gapMessage(passed: 5_400, recorded: 3_600))
        #expect(slept.contains("30 min of this session are not in the recording"))
    }
}

// MARK: - two people, two channels

@MainActor
struct ChannelTests {

    /// A tone of its own on each channel; nil for a channel with nothing on it.
    static func tones(_ format: AVAudioFormat, _ hertz: [Double?], seconds: Double) -> AVAudioPCMBuffer {
        let frames = AVAudioFrameCount(format.sampleRate * seconds)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        buffer.frameLength = frames
        for (c, pitch) in hertz.enumerated() {
            for i in 0..<Int(frames) {
                let t = Double(i) / format.sampleRate
                buffer.floatChannelData![c][i] = pitch.map { Float(0.3 * sin(2 * .pi * $0 * t)) } ?? 0
            }
        }
        return buffer
    }

    /// How much of one pitch there is in a finished file, as an amplitude.
    static func strength(of hertz: Double, in url: URL) throws -> Double {
        let file = try AVAudioFile(forReading: url)
        let rate = file.processingFormat.sampleRate
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                                   frameCapacity: AVAudioFrameCount(rate)))
        try file.read(into: buffer, frameCount: AVAudioFrameCount(rate))
        let channels = try #require(buffer.floatChannelData)
        let sound = channels[0]
        var real = 0.0, imaginary = 0.0
        for i in 0..<Int(buffer.frameLength) {
            let angle = 2 * Double.pi * hertz * Double(i) / rate
            real += Double(sound[i]) * cos(angle)
            imaginary += Double(sound[i]) * sin(angle)
        }
        return 2 * (real * real + imaginary * imaginary).squareRoot() / Double(buffer.frameLength)
    }

    static func record(_ format: AVAudioFormat, _ hertz: [Double?]) async throws
        -> (url: URL, recorder: Recorder, folder: InputChangeTests.Folder) {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: format)
        let recorder = await InputChangeTests.recording(folder, engine: engine)
        engine.deliver(tones(format, hertz, seconds: 1.5))
        let url = try #require(recorder.finishRecording())
        return (url, recorder, folder)
    }

    @Test("two people on the two channels of one microphone are both in the file, equally loud")
    func bothChannels() async throws {
        let done = try await Self.record(InputChangeTests.format(48_000, 2), [440, 1_000])
        let first = try Self.strength(of: 440, in: done.url)
        let second = try Self.strength(of: 1_000, in: done.url)
        #expect(first > 0.1)
        #expect(second > 0.1)
        #expect(abs(first - second) < 0.02)
        // And a pitch nobody made is not there, so the measure means something.
        #expect(try Self.strength(of: 700, in: done.url) < 0.01)
        withExtendedLifetime(done.folder) {}
    }

    @Test("a microphone plugged into the second input alone is recorded, not taken for silence")
    func secondChannelAlone() async throws {
        let done = try await Self.record(InputChangeTests.format(44_100, 2), [nil, 1_000])
        #expect(try Self.strength(of: 1_000, in: done.url) > 0.1)
        #expect(done.recorder.warning == nil)
        withExtendedLifetime(done.folder) {}
    }

    @Test("an interface with four inputs puts all four in")
    func fourChannels() async throws {
        let layout = try #require(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | 4))
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000,
                                   interleaved: false, channelLayout: layout)
        let pitches: [Double] = [300, 500, 800, 1_100]
        let done = try await Self.record(format, pitches)
        for pitch in pitches { #expect(try Self.strength(of: pitch, in: done.url) > 0.05) }
        withExtendedLifetime(done.folder) {}
    }

    @Test("the same voice on both channels keeps its level")
    func sameOnBoth() async throws {
        let done = try await Self.record(InputChangeTests.format(48_000, 2), [440, 440])
        let strength = try Self.strength(of: 440, in: done.url)
        #expect(abs(strength - 0.3) < 0.02)
        withExtendedLifetime(done.folder) {}
    }
}

// MARK: - starting

@MainActor
struct StartingTests {

    @Test("Record pressed again while the first press is still waiting opens one session and one file")
    func oneStartAtATime() async throws {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        var made = 0
        var answered = false
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { made += 1; return engine },
                                microphoneAllowed: {
                                    // The permission dialog is on screen.
                                    await eventually { answered }
                                })
        let first = Task { await recorder.start(language: "en") }
        #expect(await eventually { recorder.isStarting })
        #expect(!recorder.isRecording)
        await recorder.start(language: "en")            // comes back at once, having done nothing
        #expect(!recorder.isRecording)
        #expect(made == 0)

        answered = true
        await first.value
        #expect(recorder.isRecording)
        #expect(!recorder.isStarting)
        #expect(made == 1)
        await InputChangeTests.play(engine, 1.2)
        #expect(await recorder.stop() != nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.url.path).count == 1)
    }

    @Test("a start that fails leaves the button working")
    func failedStartCanBeRepeated() async {
        let folder = InputChangeTests.Folder()
        let engine = FakeEngine(format: InputChangeTests.format(48_000))
        engine.startFailures = 1
        let recorder = Recorder(directory: folder.url, defaults: folder.defaults,
                                makeEngine: { engine }, microphoneAllowed: { true })
        await recorder.start(language: "en")
        #expect(recorder.state == .failed("The device is busy."))
        #expect(!recorder.isStarting)
        await recorder.start(language: "en")
        #expect(recorder.isRecording)
        recorder.finishRecording()
    }
}
