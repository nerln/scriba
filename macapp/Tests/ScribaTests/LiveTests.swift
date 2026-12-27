import AVFoundation
import Testing

@testable import Scriba

/// Tests for the recording side of the app.
///
/// What can be tested without a person in the room is everything except the
/// microphone itself: the audio conversion, the file the pipeline will later be
/// handed, and the two objects the interface reads while a recording runs.
/// Those are also where the failures were. Pushing a tap buffer into a converter
/// built for another format traps inside the audio layer rather than raising,
/// and an unclosed file has no length in its header, so every tool afterwards
/// reads a recording of unknown duration.
///
/// The microphone is exercised by `live-check`, which feeds a wav through the
/// same streaming path at wall-clock pace. That one needs an audio file and a
/// speech model, so it is a command rather than a test.
struct RecorderTests {

    /// The format the microphone hands over on this machine, or a common stand-in.
    static func tapFormat(rate: Double = 48_000, channels: AVAudioChannelCount = 1)
        -> AVAudioFormat {
        AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                      channels: channels, interleaved: false)!
    }

    static func fileFormat() -> AVAudioFormat {
        AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 48_000,
                      channels: 1, interleaved: true)!
    }

    static func tone(_ format: AVAudioFormat, seconds: Double, amplitude: Float = 0.3)
        -> AVAudioPCMBuffer {
        let frames = AVAudioFrameCount(format.sampleRate * seconds)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        buffer.frameLength = frames
        for channel in 0..<Int(format.channelCount) {
            // Minutes of silence at once: there is nothing to work out, sample by sample.
            guard amplitude != 0 else {
                buffer.floatChannelData![channel].update(repeating: 0, count: Int(frames))
                continue
            }
            for i in 0..<Int(frames) {
                let t = Double(i) / format.sampleRate
                buffer.floatChannelData![channel][i] = amplitude * Float(sin(2 * .pi * 220 * t))
            }
        }
        return buffer
    }

    @Test("a 44.1 kHz microphone is resampled to the file's 48 kHz")
    func resamples() throws {
        let from = Self.tapFormat(rate: 44_100)
        let to = Self.fileFormat()
        let converter = try #require(AVAudioConverter(from: from, to: to))
        let input = Self.tone(from, seconds: 1.0)

        let output = try #require(Recorder.convert(input, with: converter, to: to))
        #expect(output.format.sampleRate == 48_000)
        #expect(output.format.commonFormat == .pcmFormatInt16)
        // A second in, a second out, less the resampler's priming: the filter holds
        // back about 3000 frames on its first call and gives them back on the next
        // one. That is why the recorder keeps one converter for the whole session
        // rather than building one per buffer, and why the test below, which runs
        // twenty buffers through, comes out much closer to the ideal.
        let ideal = 48_000.0
        #expect(Double(output.frameLength) > ideal * 0.9)
        #expect(Double(output.frameLength) <= ideal)
    }

    @Test("a stereo microphone comes out mono, and not silent")
    func mixesDown() throws {
        let from = Self.tapFormat(rate: 48_000, channels: 2)
        let to = Self.fileFormat()
        let converter = try #require(AVAudioConverter(from: from, to: to))

        let output = try #require(Recorder.convert(Self.tone(from, seconds: 0.5),
                                                   with: converter, to: to))
        #expect(output.format.channelCount == 1)
        let samples = UnsafeBufferPointer(start: output.int16ChannelData![0],
                                          count: Int(output.frameLength))
        #expect(samples.contains { abs($0) > 1000 })
    }

    @Test("the same converter is reusable buffer after buffer")
    func reusable() throws {
        // A fresh converter per buffer resets the resampler's filter state and the
        // seam is audible, so the recorder keeps one for the session. This checks
        // that keeping one actually works rather than degrading after the first.
        let from = Self.tapFormat()
        let to = Self.fileFormat()
        let converter = try #require(AVAudioConverter(from: from, to: to))
        var total: AVAudioFrameCount = 0
        for _ in 0..<20 {
            let out = try #require(Recorder.convert(Self.tone(from, seconds: 0.1),
                                                    with: converter, to: to))
            total += out.frameLength
        }
        #expect(abs(Double(total) - 2.0 * 48_000) < 4_000)
    }

    @Test("a file reports the length it was written with, closed or not")
    func fileHasDuration() throws {
        // The failure this stands for: a crash mid-recording left a WAV header that
        // said zero samples. ffprobe works the length out from the size, but the
        // system's own readers believe the header.
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let url = try Recorder.reserve(in: dir, stamp: "2026-12-24 10-00-00")
        let format = Self.fileFormat()
        let from = Self.tapFormat()
        let converter = try #require(AVAudioConverter(from: from, to: format))

        let file = try WavFile(url: url, sampleRate: 48_000)
        for _ in 0..<13 {
            let out = try #require(Recorder.convert(Self.tone(from, seconds: 0.2),
                                                    with: converter, to: format))
            let samples = UnsafeRawBufferPointer(start: out.int16ChannelData![0],
                                                 count: Int(out.frameLength) * WavFile.bytesPerFrame)
            let refused = file.append(samples) != nil
            #expect(!refused)
        }

        // Still open, as a crash would leave it: at most a second is missing.
        let open = try AVAudioFile(forReading: url)
        #expect(Double(open.length) / open.fileFormat.sampleRate > 1.5)

        file.close()
        let reread = try AVAudioFile(forReading: url)
        let seconds = Double(reread.length) / reread.fileFormat.sampleRate
        #expect(abs(seconds - 2.6) < 0.1)
        #expect(reread.length == file.frames)
        #expect(reread.fileFormat.channelCount == 1)
        #expect(reread.fileFormat.sampleRate == 48_000)
    }
}

@MainActor
struct LiveTextTests {

    @Test("a finished utterance joins the settled text and clears the guess")
    func commits() {
        let live = LiveText()
        live.hypothesise("buon")
        live.commit("Buongiorno.")
        #expect(live.settled == "Buongiorno.")
        #expect(live.guess.isEmpty)

        live.commit("Come stai?")
        #expect(live.settled == "Buongiorno. Come stai?")
    }

    @Test("empty results are ignored rather than adding blank space")
    func ignoresEmpty() {
        let live = LiveText()
        live.commit("   ")
        live.commit("\n")
        #expect(live.settled.isEmpty)
    }

    @Test("the hypothesis is published at most ten times a second")
    func coalesces() {
        // Not a nicety. A consumer that redrew on every result pushed the
        // displayed text from three seconds behind the speaker to seven, and the
        // gap grew for the length of the session.
        let live = LiveText()
        live.hypothesise("uno")
        #expect(live.guess == "uno")
        live.hypothesise("uno due")
        #expect(live.guess == "uno", "a second update inside the window is dropped")
    }

    @Test("reset clears everything, including a previous failure")
    func resets() {
        let live = LiveText()
        live.commit("qualcosa")
        live.note(unavailable: "no model")
        live.reset()
        #expect(live.settled.isEmpty)
        #expect(live.unavailable == nil)
    }
}

@MainActor
struct LiveMeterTests {

    @Test("the meter starts at zero and takes the first reading")
    func firstReading() {
        let meter = LiveMeter()
        #expect(meter.peak == 0)
        meter.update(peak: 0.4, seconds: 1.0)
        #expect(meter.peak == 0.4)
        #expect(meter.seconds == 1.0)
    }

    @Test("readings inside the same tenth of a second are dropped")
    func coalesces() {
        let meter = LiveMeter()
        meter.update(peak: 0.4, seconds: 1.0)
        meter.update(peak: 0.9, seconds: 1.05)
        #expect(meter.peak == 0.4)
    }
}

struct KeychainTests {

    @Test("a token saved in a terminal is seen, and removing it leaves none")
    func removes() throws {
        // Against a throwaway service name: the real one holds the user's token and a
        // test has no business touching it. The item is made as `scriba token` makes it
        // (config.py, `keychain_set`), which is also how the old field in Settings did,
        // so this is what Settings meets. It touches the real Keychain, so it is not in
        // the filtered runs.
        let service = "scriba-tests-\(UUID().uuidString)"
        defer { Keychain.forget(service: service) }

        #expect(Keychain.hasToken(service: service) == false)
        #expect(Keychain.forget(service: service) == nil)       // nothing there is no problem

        let made = Keychain.run(input: "add-generic-password -U -s \"\(service)\" "
                                + "-a \"ada\" -w \"hf_notARealToken0123\"\n")
        #expect(made?.status == 0)
        #expect(Keychain.hasToken(service: service))

        #expect(Keychain.forget(service: service) == nil)
        #expect(Keychain.hasToken(service: service) == false)
    }
}
