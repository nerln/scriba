import Foundation
import Testing

@testable import Scriba

/// Playing one stretch of a recording: what is heard and what the button says have to
/// be the same thing.
@MainActor
struct ListenTests {
    final class FakeSound: StretchSound {
        private(set) var from: Double?
        private(set) var isPlaying = false
        var lasts = Double.infinity
        func play(from seconds: Double) -> Bool {
            guard seconds < lasts else { return false }
            from = seconds
            isPlaying = true
            return true
        }
        func stop() { isPlaying = false }
    }

    /// Hands out a new sound for each file that opens, and remembers them.
    final class Files {
        var opened: [(path: String, sound: FakeSound)] = []
        var missing: Set<String> = []
        /// How long a file is, for one that is too short.
        var lasts: [String: Double] = [:]
        func open(_ path: String) -> StretchSound? {
            guard !missing.contains(path) else { return nil }
            let sound = FakeSound()
            sound.lasts = lasts[path] ?? .infinity
            opened.append((path, sound))
            return sound
        }
    }

    @Test("play, stop, play: the first ending does not touch the second playback")
    func oldEndingsAreCancelled() async throws {
        let files = Files()
        let player = StretchPlayer(shortest: 0.4, open: files.open)
        _ = player.toggle("SPEAKER_00", from: 10, to: 10, in: ["a.wav"])
        try await Task.sleep(nanoseconds: 250_000_000)
        _ = player.toggle("SPEAKER_00", from: 10, to: 10, in: ["a.wav"])
        #expect(player.playing == nil)
        #expect(files.opened[0].sound.isPlaying == false)
        _ = player.toggle("SPEAKER_00", from: 10, to: 20, in: ["a.wav"])
        // Past the end of the first one, well inside the second.
        try await Task.sleep(nanoseconds: 400_000_000)
        #expect(player.playing == "SPEAKER_00")
        #expect(files.opened[1].sound.isPlaying)
        player.stop()
    }

    @Test("a stretch stops at its end, sound and button together")
    func endsItself() async throws {
        let files = Files()
        let player = StretchPlayer(shortest: 0.1, open: files.open)
        #expect(player.toggle("gap", from: 3, to: 3, in: ["a.wav"]))
        #expect(files.opened[0].sound.from == 3)
        for _ in 0..<100 where player.playing != nil {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        #expect(player.playing == nil)
        #expect(files.opened[0].sound.isPlaying == false)
    }

    @Test("one at a time: a second stretch stops the first")
    func oneAtATime() {
        let files = Files()
        let player = StretchPlayer(open: files.open)
        _ = player.toggle("SPEAKER_00", from: 0, to: 9, in: ["a.wav"])
        _ = player.toggle("SPEAKER_01", from: 30, to: 39, in: ["a.wav"])
        #expect(player.playing == "SPEAKER_01")
        #expect(files.opened.map { $0.sound.isPlaying } == [false, true])
        player.stop()
        #expect(files.opened[1].sound.isPlaying == false)
    }

    @Test("the recording is played when the prepared audio cannot be, and nothing when neither can")
    func fallsBack() {
        let files = Files()
        files.missing = ["audio16k.wav"]
        let player = StretchPlayer(open: files.open)
        #expect(player.toggle("SPEAKER_00", from: 0, to: 9, in: ["audio16k.wav", "memo.m4a"]))
        #expect(files.opened.map { $0.path } == ["memo.m4a"])
        player.stop()
        files.missing = ["audio16k.wav", "memo.m4a"]
        #expect(player.toggle("SPEAKER_00", from: 0, to: 9, in: ["audio16k.wav", "memo.m4a"]) == false)
        #expect(player.playing == nil)
    }

    @Test("a stretch past the end of a file is looked for in the next one, and never played from the start")
    func tooShort() throws {
        let files = Files()
        files.lasts = ["audio16k.wav": 20, "memo.m4a": 60]
        let player = StretchPlayer(open: files.open)
        #expect(player.toggle("SPEAKER_00", from: 30, to: 39, in: ["audio16k.wav", "memo.m4a"]))
        #expect(files.opened.map { $0.sound.isPlaying } == [false, true])
        player.stop()
        #expect(player.toggle("SPEAKER_00", from: 90, to: 99, in: ["audio16k.wav", "memo.m4a"]) == false)
        #expect(player.playing == nil)

        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let short = try Self.silence(in: dir)
        let sound = try #require(FileSound(path: short.path))
        #expect(sound.play(from: 5) == false)
    }

    @Test("a skip past the end of a recording stops at the end, and does not begin again")
    func stopsAtTheEnd() async throws {
        let dir = try WavFileTests.folder(); defer { try? FileManager.default.removeItem(at: dir) }
        let url = try Self.silence(in: dir)
        let player = ReadAlongPlayer()
        player.load(url)
        #expect(player.isLoaded)
        defer { player.stop() }
        player.play()
        player.seek(to: 1, play: true)
        player.skip(10)
        #expect(!player.isPlaying)
        #expect(player.time == player.duration)
        await idle(0.3)
        #expect(player.time == player.duration)
        // And back from there, as anybody would who went too far.
        player.skip(-1)
        #expect(abs(player.time - 1) < 0.1)
    }

    /// Two seconds with nothing in them.
    static func silence(in dir: URL) throws -> URL {
        let url = try Recorder.reserve(in: dir, stamp: "2026-12-25 10-00-00")
        let file = try WavFile(url: url, sampleRate: 48_000)
        _ = [Int16](repeating: 0, count: 96_000).withUnsafeBytes { file.append($0) }
        file.close()
        return url
    }
}
