import Foundation
import Testing

@testable import Scriba

/// What the result panel warns about, read from what the job keeps. Short, right, and
/// nothing at all when all is well.
struct ChecksTests {
    static func info(_ state: String, turns: [Turn] = []) throws -> JobInfo {
        JobInfo(jobDir: "/jobs/a", source: "/a.m4a", turns: turns, outputs: [], dossier: "",
                audio: "", state: try JSONDecoder().decode(JobState.self, from: Data(state.utf8)))
    }

    static func turn(_ start: Double, _ end: Double, sure: Double? = 1) -> Turn {
        Turn(speaker: "SPEAKER_00", start: start, end: end, text: "words", confidence: sure)
    }

    static let wellDone = """
    {"language": "it", "language_note": "it across every window", "language_confidence": 0.95,
     "language_strength": 0.95, "language_samples": [[10.0, "it", 0.95]],
     "untranscribed_seconds": 3.1, "speech_seconds": 600.0, "untranscribed_gaps": [[20.0, 23.1]]}
    """

    @Test("nothing to check, nothing on screen, and an old job without the figures neither")
    func quiet() throws {
        #expect(checks(for: try Self.info(Self.wellDone, turns: [Self.turn(0, 9)])).isEmpty)
        let old = try Self.info(#"{"language": "it"}"#, turns: [Self.turn(0, 9, sure: nil)])
        #expect(checks(for: old).isEmpty)
    }

    @Test("speech that was not transcribed: how much, and the longest places in time order")
    func missing() throws {
        let state = """
        {"untranscribed_seconds": 95.0, "speech_seconds": 600.0,
         "untranscribed_gaps": [[300.0, 330.0], [30.0, 40.0], [100.0, 103.0], [150.0, 152.0],
                                [200.0, 220.0], [250.0, 255.0], [400.0, 425.0]]}
        """
        let found = checks(for: try Self.info(state))
        #expect(found.count == 1)
        let check = try #require(found.first)
        #expect(check.kind == .missing)
        #expect(check.text == "1 min 35 s of speech was not transcribed, in 7 places. "
                              + "Listen to the 5 longest:")
        #expect(check.places.map { $0.start } == [30, 200, 250, 300, 400])
    }

    @Test("gaps with only a breath between them are one place, unless words were heard there")
    func places() {
        let gaps = [[60.0, 65.0], [10.0, 14.0], [16.0, 20.0]]
        #expect(missingPlaces(gaps, turns: []) == [Check.Place(start: 10, end: 20),
                                                   Check.Place(start: 60, end: 65)])
        let between = missingPlaces(gaps, turns: [Self.turn(14.5, 15.5)])
        #expect(between.map { $0.start } == [10, 16, 60])
        #expect(missingPlaces([[1.0]], turns: []).isEmpty)
    }

    @Test("turns that may be under the wrong voice, the least certain offered first")
    func voices() throws {
        let few = [Self.turn(0, 9), Self.turn(10, 19, sure: 0.5), Self.turn(20, 29)]
        let one = try #require(checks(for: try Self.info("{}", turns: few)).first)
        #expect(one.text == "1 of 3 turns may be under the wrong voice, usually where two "
                            + "people talk at once. Listen:")
        #expect(one.places == [Check.Place(start: 10, end: 19)])

        let many = (0..<20).map { (i: Int) -> Turn in
            let start = Double(i) * 10
            return Self.turn(start, start + 9, sure: i < 12 ? 0.7 - Double(i) / 100 : 1)
        }
        let poor = try #require(checks(for: try Self.info("{}", turns: many)).first)
        #expect(poor.text.contains("12 of 20 turns"))
        #expect(poor.text.contains("too many for the mark to mean much"))
        #expect(poor.places.map { $0.start } == [70, 80, 90, 100, 110])
    }

    @Test("a language that was a guess, with the moments that sounded like another one")
    func language() throws {
        let state = """
        {"language": "it", "language_note": "the windows split. Pass --lang if you know which it is.",
         "language_confidence": 0.45, "language_strength": 0.8,
         "language_samples": [[10.0, "it", 0.8], [70.0, "es", 0.7], [130.0, "es", 0.6],
                              [190.0, "it", 0.8]]}
        """
        let check = try #require(checks(for: try Self.info(state)).first)
        #expect(check.kind == .language)
        #expect(check.text.contains("taken for Italian, and parts of it sound like Spanish."))
        // An option of the terminal is no use to somebody in a window.
        #expect(!check.text.contains("--lang"))
        #expect(check.places == [Check.Place(start: 70, end: 100), Check.Place(start: 130, end: 160)])
    }

    @Test("a language chosen by hand is not doubted, whatever an earlier guess left behind")
    func languageByHand() throws {
        let state = #"{"language": "es", "language_note": "set by hand", "language_confidence": 0.3}"#
        #expect(checks(for: try Self.info(state)).isEmpty)
    }

    @Test("an old job kept only how many windows agreed: weak ones agreeing are still a doubt")
    func oldConfidence() throws {
        let state = """
        {"language": "it", "language_note": "it across every window", "language_confidence": 1.0,
         "language_samples": [[10.0, "it", 0.3], [70.0, "it", 0.4]]}
        """
        let check = try #require(checks(for: try Self.info(state)).first)
        #expect(check.places == [Check.Place(start: 10, end: 40)])
    }

    @Test("a document without voices says why, and a refused token is not a missing one")
    func voicesMissing() throws {
        let none = try Self.info(#"{"language": "it", "voices_missing": "no token"}"#)
        let refused = try Self.info(#"{"language": "it", "voices_missing": "token refused"}"#)
        let missing = voicesMissingText(none.state.voicesMissing)
        #expect(missing.contains("there was none") && !missing.contains("refused"))
        let why = voicesMissingText(refused.state.voicesMissing)
        #expect(why.contains("Hugging Face refused it") && !why.contains("there was none"))
        // Nobody wrote down why: neither of the two is claimed, nor that a token had a part.
        let unknown = voicesMissingText(nil)
        #expect(!unknown.contains("token"))
        // Whatever the reason was, the way out today is one, and it is not in Settings.
        for said in [missing, why, unknown] {
            #expect(said.contains("Put the recording back in the queue"))
            #expect(said.contains("nothing to set up") && !said.contains("Settings"))
        }
        #expect(try Self.info(#"{"language": "it"}"#).state.voicesMissing == nil)
    }

    @Test("voices looked for and not found are not voices that were never separated")
    func nobodyFound() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-nobody-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let heard = dir.appendingPathComponent("diarization.json")
        #expect(!separationFoundNobody(in: dir.path))
        try Data("[]".utf8).write(to: heard)
        #expect(separationFoundNobody(in: dir.path))
        try Data(#"[{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]"#.utf8).write(to: heard)
        #expect(!separationFoundNobody(in: dir.path))
    }

    @Test("a figure in a shape nobody expected costs its warning, not the recording")
    func oddState() throws {
        let state = """
        {"duration": 60.0, "names": {"SPEAKER_00": "Ada"}, "untranscribed_gaps": "none",
         "language_samples": [["x"]], "speaker_counts": {"min": 2, "max": 2}}
        """
        let info = try Self.info(state)
        #expect(info.state.names == ["SPEAKER_00": "Ada"])
        #expect(info.state.untranscribedGaps == nil)
        #expect(info.state.speakerCounts == SpeakerCounts(min: 2, max: 2))
    }
}
