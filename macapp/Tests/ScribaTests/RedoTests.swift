import Foundation
import Testing

@testable import Scriba

/// Doing a finished recording again: where it starts from, and what is said before.
struct RedoTests {
    static func plan(_ state: String, voices: Int = 3) throws -> RedoPlan {
        RedoPlan(state: try JSONDecoder().decode(JobState.self, from: Data(state.utf8)), voices: voices)
    }

    @Test("it starts from the settings of last time, and a detected language is not one")
    func startsFromLastTime() throws {
        let given = try Self.plan("""
        {"language": "es", "language_note": "set by hand", "speaker_counts": {"min": 2, "max": 2}}
        """)
        #expect(given.language == "es" && given.speakers == 2)
        #expect(given.lastLanguage == "Last time: Spanish, chosen by you.")
        #expect(given.lastPeople == "Last time: 2 people, 3 voices found.")

        let open = try Self.plan(#"{"language": "it", "language_note": "it across every window"}"#)
        #expect(open.language == "auto" && open.speakers == 0)
        #expect(open.lastLanguage == "Last time: Italian, detected.")
        #expect(open.lastPeople == "Last time the number was left open: 3 voices found.")

        // A range is given in a terminal. Its highest number is not how many there were.
        let range = try Self.plan(#"{"language": "it", "speaker_counts": {"min": 2, "max": 5}}"#)
        #expect(range.speakers == 0)
        #expect(range.lastPeople == "Last time, from a terminal: between 2 and 5 people, 3 voices found.")

        let unknown = RedoPlan(state: nil, voices: 0)
        #expect(unknown.language == "auto" && unknown.speakers == 0 && unknown.lastLanguage == nil)
    }

    @Test("the number of people of an older job comes from the list, and the state is believed first")
    func countFromTheList() throws {
        func plan(_ state: String, chosen: Int?) throws -> RedoPlan {
            RedoPlan(state: try JSONDecoder().decode(JobState.self, from: Data(state.utf8)), voices: 3,
                     chosen: chosen)
        }
        let old = try plan(#"{"language": "it"}"#, chosen: 2)
        #expect(old.speakers == 2)
        #expect(old.lastPeople == "Last time: 2 people, 3 voices found.")
        #expect(try plan(#"{"language": "it"}"#, chosen: 0).speakers == 0)
        #expect(try plan(#"{"speaker_counts": {"min": 4, "max": 4}}"#, chosen: 2).speakers == 4)
        #expect(try plan(#"{"speaker_counts": {"min": 2, "max": 5}}"#, chosen: 2).speakers == 0)
    }

    @Test("what changes is said for what was changed, and the document always")
    func whatChanges() throws {
        let plan = try Self.plan(#"{"language": "it", "speaker_counts": {"min": 2, "max": 2}}"#)
        func lines(_ language: String, _ speakers: Int, byHand: Bool = false,
                   unsaved: Bool = false) -> String {
            plan.changes(language: language, speakers: speakers, documentChangedByHand: byHand,
                         namesNotSaved: unsaved).joined(separator: "\n")
        }
        #expect(lines("es", 2).contains("transcribed again, in Spanish"))
        #expect(!lines("es", 2).contains("may change places"))
        #expect(lines("auto", 3).contains("may change places"))
        #expect(!lines("auto", 3).contains("words are transcribed again"))
        #expect(lines("auto", 2).contains("the ones of last time"))
        // The language it was detected as, now chosen: the words stay.
        #expect(lines("it", 2).contains("the ones of last time"))
        #expect(lines("auto", 2).contains("in the place of the one you have now"))
        #expect(lines("auto", 2, byHand: true).contains("the corrected one is kept"))
        #expect(lines("auto", 2, unsaved: true).contains("did not save"))
        // Whatever is chosen, another file or other settings are another start.
        for (language, speakers) in [("auto", 2), ("es", 2), ("auto", 3)] {
            #expect(lines(language, speakers).contains("everything is done again"))
        }
    }

    @Test("a recording that only lacks its voices keeps its words")
    func onlyTheVoices() throws {
        let plan = try Self.plan(#"{"language": "it", "language_note": "set by hand", "voices_missing": "no token"}"#)
        for language in ["it", "auto"] {
            let said = plan.changes(language: language, speakers: 0, documentChangedByHand: false,
                                    namesNotSaved: false).joined(separator: "\n")
            #expect(!said.contains("transcribed before") && !said.contains("token"))
        }
        #expect(!RedoPlan.onlyTheVoices.contains("token"))
        #expect(plan.changes(language: "it", speakers: 0, documentChangedByHand: false,
                             namesNotSaved: false).first?.contains("not transcribed again") == true)
        #expect(plan.changes(language: "es", speakers: 0, documentChangedByHand: false,
                             namesNotSaved: false).first?.contains("in Spanish") == true)
    }

    @Test("words from the older way are done again when only the language goes back to automatic")
    func olderWords() throws {
        let plan = try Self.plan("""
        {"language": "es", "language_note": "set by hand", "speaker_counts": {"min": 2, "max": 2}}
        """)
        func mentionsTheDay(_ language: String, _ speakers: Int) -> Bool {
            plan.changes(language: language, speakers: speakers, documentChangedByHand: false,
                         namesNotSaved: false).contains { $0.contains(RedoPlan.newWay) }
        }
        #expect(mentionsTheDay("es", 2) && mentionsTheDay("auto", 2))
        #expect(!mentionsTheDay("es", 3) && !mentionsTheDay("auto", 3) && !mentionsTheDay("it", 2))
    }

    @Test("a document corrected after it was written is noticed, one just written is not")
    func correctedByHand() throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-redo-\(UUID().uuidString)")
        let output = folder.appendingPathComponent("output")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let written = Date(timeIntervalSince1970: 1_700_000_000)
        for name in ["memo (source).md", "memo.md", "memo.srt", "memo.json"] {
            let path = output.appendingPathComponent(name).path
            FileManager.default.createFile(atPath: path, contents: Data("x".utf8))
            try FileManager.default.setAttributes([.modificationDate: written], ofItemAtPath: path)
        }
        // Something of the person's own in the folder is not a correction.
        FileManager.default.createFile(atPath: output.appendingPathComponent("notes.md").path,
                                       contents: Data("x".utf8))

        let document = try #require(Documents.main(ofJob: folder.path))
        #expect(document.hasSuffix("/output/memo (source).md"))
        #expect(!Documents.changedByHand(document))
        try FileManager.default.setAttributes([.modificationDate: written.addingTimeInterval(600)],
                                              ofItemAtPath: document)
        #expect(Documents.changedByHand(document))
        #expect(!Documents.changedByHand(nil))
        #expect(Documents.main(ofJob: folder.path + "/nowhere") == nil)
    }
}
