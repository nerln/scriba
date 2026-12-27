import Foundation
import Testing

@testable import Scriba

/// What happens to a name between the typing and the document.
///
/// The fields used to hold a copy made when the panel opened. It went stale after a
/// save, after a second run and after `scriba name`, was thrown away by a click on
/// another recording, and a later Save sent it back over the right one.
@MainActor
struct NamesTests {
    static func defaults() -> UserDefaults {
        UserDefaults(suiteName: "scriba-names-\(UUID().uuidString)")!
    }

    static func turn(_ label: String, _ start: Double, _ end: Double) -> Turn {
        Turn(speaker: label, start: start, end: end, text: "words")
    }

    static func voice(_ label: String, name: String = "", heardAt: Double = 0) -> Speaker {
        Speaker(id: label, name: name, suggested: nil, score: 0, reason: "", speechSeconds: 60,
                turnCount: 3, previewStart: heardAt, previewEnd: heardAt + 10, longestQuote: "words")
    }

    static let turns = [turn("SPEAKER_00", 0, 20), turn("SPEAKER_01", 20, 40)]

    @Test("a voice that says little may be nobody. The only one in a recording is somebody")
    func littleSpeech() {
        var brief = Self.voice("SPEAKER_00")
        brief.speechSeconds = 13
        #expect(mayBeNobody(brief, among: 2))
        #expect(!mayBeNobody(brief, among: 1))
        #expect(!mayBeNobody(Self.voice("SPEAKER_00"), among: 2))
    }

    @Test("what is typed is still there after opening another recording, and after a quit")
    func survives() {
        let store = Self.defaults()
        let drafts = NameDrafts(defaults: store)
        drafts.keep("Ada", for: Self.voice("SPEAKER_00"), in: "/jobs/a", turns: Self.turns)
        drafts.keep("Rafiq", for: Self.voice("SPEAKER_00"), in: "/jobs/b", turns: Self.turns)
        #expect(drafts.names(in: "/jobs/a", turns: Self.turns) == ["SPEAKER_00": "Ada"])
        #expect(NameDrafts(defaults: store).names(in: "/jobs/a", turns: Self.turns)
                == ["SPEAKER_00": "Ada"])
    }

    @Test("a field with the name the document has holds nothing, so it follows the document")
    func onlyDifferences() {
        let drafts = NameDrafts(defaults: Self.defaults())
        let ada = Self.voice("SPEAKER_00", name: "Ada")
        drafts.keep("Ad", for: ada, in: "/jobs/a", turns: Self.turns)
        #expect(drafts.names(in: "/jobs/a", turns: Self.turns) == ["SPEAKER_00": "Ad"])
        drafts.keep("Ada", for: ada, in: "/jobs/a", turns: Self.turns)
        #expect(drafts.all.isEmpty)
        // A cleared field is something typed: it is how a name is taken away.
        drafts.keep("", for: ada, in: "/jobs/a", turns: Self.turns)
        #expect(drafts.names(in: "/jobs/a", turns: Self.turns) == ["SPEAKER_00": ""])
    }

    @Test("a save lets go of what it wrote, and keeps what was typed while it ran")
    func savedNames() {
        let drafts = NameDrafts(defaults: Self.defaults())
        drafts.keep(" Ada ", for: Self.voice("SPEAKER_00"), in: "/jobs/a", turns: Self.turns)
        drafts.keep("Rafiq", for: Self.voice("SPEAKER_01", heardAt: 21), in: "/jobs/a", turns: Self.turns)
        drafts.saved(["SPEAKER_00": "Ada"], in: "/jobs/a", turns: Self.turns)
        #expect(drafts.names(in: "/jobs/a", turns: Self.turns) == ["SPEAKER_01": "Rafiq"])
        drafts.saved(["SPEAKER_01": "Rafiq"], in: "/jobs/a", turns: Self.turns)
        #expect(drafts.all.isEmpty)
    }

    @Test("a name typed for a voice that changed label is shown apart and put on nobody")
    func voicesThatMoved() {
        let drafts = NameDrafts(defaults: Self.defaults())
        drafts.keep("Ada", for: Self.voice("SPEAKER_00", heardAt: 5), in: "/jobs/a", turns: Self.turns)
        // Done again: whoever speaks at second 5 is the other label now.
        let after = [Self.turn("SPEAKER_01", 0, 20), Self.turn("SPEAKER_00", 20, 40)]
        #expect(drafts.names(in: "/jobs/a", turns: after).isEmpty)
        #expect(drafts.adrift(in: "/jobs/a", turns: after) == ["Ada"])
        drafts.dropAdrift(in: "/jobs/a", turns: after)
        #expect(drafts.all.isEmpty)
    }

    @Test("typing in the field of a name that lost its voice does not erase that name")
    func adriftNamesStay() {
        let store = Self.defaults()
        let drafts = NameDrafts(defaults: store)
        drafts.keep("Ada", for: Self.voice("SPEAKER_00", heardAt: 5), in: "/jobs/a", turns: Self.turns)
        drafts.keep("Bea", for: Self.voice("SPEAKER_01", heardAt: 25), in: "/jobs/a", turns: Self.turns)
        let after = [Self.turn("SPEAKER_01", 0, 20), Self.turn("SPEAKER_00", 20, 40)]
        #expect(drafts.adrift(in: "/jobs/a", turns: after) == ["Ada", "Bea"])

        // What the panel asks for: listen to Voice 1, who is Bea now, and type it, by letters.
        let first = Self.voice("SPEAKER_00", heardAt: 25), second = Self.voice("SPEAKER_01", heardAt: 5)
        for typed in ["B", "Be", "Bea"] {
            drafts.keep(typed, for: first, in: "/jobs/a", turns: after)
            #expect(drafts.names(in: "/jobs/a", turns: after) == ["SPEAKER_00": typed])
            #expect(drafts.adrift(in: "/jobs/a", turns: after) == ["Ada", "Bea"])
        }
        // A cleared field takes nothing with it either, nor does a quit.
        drafts.keep("", for: second, in: "/jobs/a", turns: after)
        #expect(NameDrafts(defaults: store).adrift(in: "/jobs/a", turns: after) == ["Ada", "Bea"])

        // Saved under its new voice, Bea is not a name that was never saved. Ada still is.
        drafts.saved(["SPEAKER_00": "Bea"], in: "/jobs/a", turns: after)
        #expect(drafts.names(in: "/jobs/a", turns: after).isEmpty)
        #expect(drafts.adrift(in: "/jobs/a", turns: after) == ["Ada"])
        drafts.dropAdrift(in: "/jobs/a", turns: after)
        #expect(drafts.all.isEmpty)
    }

    @Test("voices or names changed by a terminal are noticed before a save is sent, and shown")
    func changedOutside() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-names-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func write(names: String, first: String, second: String) throws {
            try Data(#"{"names": \#(names)}"#.utf8).write(to: dir.appendingPathComponent("state.json"))
            let turns = #"[{"speaker": "\#(first)", "start": 0.0, "end": 9.0, "text": "One."},"#
                + #" {"speaker": "\#(second)", "start": 9.0, "end": 12.0, "text": "Two."}]"#
            try Data(turns.utf8).write(to: dir.appendingPathComponent("turns.json"))
        }
        let none = "{}", ada = #"{"SPEAKER_00": "Ada"}"#
        try write(names: none, first: "SPEAKER_00", second: "SPEAKER_01")
        let engine = Engine()
        engine.load(jobDir: dir.path, source: "/memos/talk.m4a")
        let seen = try #require(engine.info)
        #expect(engine.isStillAsRead(seen))

        try write(names: ada, first: "SPEAKER_00", second: "SPEAKER_01")
        #expect(!engine.isStillAsRead(seen))
        let named = try #require(engine.info)
        #expect(engine.speakers.first?.name == "Ada")
        #expect(engine.isStillAsRead(named))

        // The voices were separated again and change places.
        try write(names: ada, first: "SPEAKER_01", second: "SPEAKER_00")
        #expect(engine.namesForSave(typed: ["SPEAKER_00": "Bea"], seen: named) == nil)
        #expect(engine.info?.turns.first?.speaker == "SPEAKER_01")
        // Seen as it is now, the same press sends.
        let now = try #require(engine.info)
        #expect(engine.namesForSave(typed: ["SPEAKER_00": "Bea"], seen: now) == ["SPEAKER_00": "Bea"])

        // Being done again at this moment: there are no turns, and nothing to put a name on.
        try FileManager.default.removeItem(at: dir.appendingPathComponent("turns.json"))
        #expect(!engine.isStillAsRead(named))
    }

    @Test("what a save did not learn is said in the words of the window, and nothing else of its log is")
    func whatWasNotLearned() {
        let log: [String] = [
            "voice registry: nothing learned from SPEAKER_00. It is Rafiq in this document and "
                + "sounds like Ada. If Rafiq is right, clear the name, save, and type it again",
            "voice registry: SPEAKER_01 is Bea in this document and will not be recognised next "
                + "time: it speaks for 5s, and under 8s one voice cannot be told from another",
            "voice registry: 2 voice prints enrolled. On the next recording these names attach on "
                + "their own",
            "Done"]
        let said = notLearned(in: log, voices: ["SPEAKER_00", "SPEAKER_01"])
        #expect(said.count == 2)
        #expect(said.first?.hasPrefix("Nothing learned from Voice 1. It is Rafiq") == true)
        #expect(said.last?.hasPrefix("Voice 2 is Bea in this document") == true)
        #expect(said.allSatisfy { $0.hasSuffix(".") && !$0.contains("SPEAKER") })
        #expect(notLearned(in: ["Done"], voices: []).isEmpty)
    }

    @Test("with something typed Save sends that alone; with nothing typed, the names on screen")
    func whatSaveSends() {
        let voices = [Self.voice("SPEAKER_00", name: "Ada"), Self.voice("SPEAKER_01")]
        #expect(namesToSave(typed: ["SPEAKER_01": "Rafiq"], speakers: voices)
                == ["SPEAKER_01": "Rafiq"])
        #expect(namesToSave(typed: ["SPEAKER_00": ""], speakers: voices) == ["SPEAKER_00": ""])
        #expect(namesToSave(typed: [:], speakers: voices) == ["SPEAKER_00": "Ada"])
        #expect(namesToSave(typed: [:], speakers: [Self.voice("SPEAKER_00")]).isEmpty)
    }

    @Test("Save says why it waits, and says what was typed is kept only when something was")
    func whyItWaits() {
        func why(running: Bool = false, naming: Bool = false, nothing: Bool = false,
                 typed: Bool = false) -> String? {
            whyNamesWait(running: running, naming: naming, nothingToSave: nothing, typed: typed)
        }
        #expect(why() == nil)
        #expect(why(running: true)?.contains("when the transcription that is running ends") == true)
        #expect(why(running: true)?.contains("kept") == false)
        #expect(why(running: true, typed: true)?.contains("What you typed is kept") == true)
        #expect(why(running: true, naming: true) == "The names are being saved.")
        #expect(why(nothing: true) == "Type a name to save it.")
    }
}
