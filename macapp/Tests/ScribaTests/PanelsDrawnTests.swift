import AppKit
import Foundation
import SwiftUI
import Testing

@testable import Scriba

/// The panels of the window, drawn off screen with invented people and read back.
///
/// A view can compile and come out empty, squeezed, or without the sentence that
/// matters. With SCRIBA_SHOTS set to a folder the pictures are left there, to be looked
/// at. Beside the other suites that swap the interpreter, because a `Rig` does.
extension StandInInterpreterTests {

    @MainActor
    struct PanelsDrawnTests {

        nonisolated static var shots: String? { ProcessInfo.processInfo.environment["SCRIBA_SHOTS"] }

        /// What can be read on `view`. The width is that of the pane in the smallest window.
        static func text<V: View>(_ name: String, _ view: V, width: CGFloat = 520,
                                  height: CGFloat = 1_000) async throws -> String {
            let image = try #require(WelcomeLayoutTests.draw(view, width: width, height: height),
                                     "no picture of \(name)")
            if let shots {
                let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
                try png?.write(to: URL(fileURLWithPath: shots).appendingPathComponent(name + ".png"))
            }
            return try await WelcomeLayoutTests.read(image).joined(separator: " ")
        }

        /// A job folder as the engine leaves it, opened.
        static func open(_ rig: Rig, state: String, turns: String,
                         source: String = "/memos/talk.m4a") throws -> (Engine, JobInfo) {
            let dir = rig.dir.appendingPathComponent("jobs/talk")
            let output = dir.appendingPathComponent("output")
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            try Data(state.utf8).write(to: dir.appendingPathComponent("state.json"))
            try Data(turns.utf8).write(to: dir.appendingPathComponent("turns.json"))
            try Data("# talk".utf8).write(to: output.appendingPathComponent("talk (source).md"))
            let engine = Engine()
            engine.load(jobDir: dir.path, source: source)
            return (engine, try #require(engine.info))
        }

        static func panel(_ opened: (Engine, JobInfo), beingDoneAgain: Bool = false) -> ResultPanel {
            ResultPanel(engine: opened.0, info: opened.1, enrollOnSave: .constant(true),
                        onRedo: {}, onSeparate: {}, beingDoneAgain: beingDoneAgain)
        }

        static let state = """
        {"duration": 1560.0, "language": "en", "language_note": "en across every window",
         "names": {"SPEAKER_00": "Ada"}, "word_level": true,
         "matches": {"SPEAKER_00": {"name": "Ada", "candidate": null, "score": 0.91, "reason": "close"},
                     "SPEAKER_01": {"name": null, "candidate": "Rafiq", "score": 0.62, "reason": "less close"}},
         "untranscribed_seconds": 42.0, "untranscribed_gaps": [[300.0, 342.0]]}
        """

        static let turns = """
        [{"speaker": "SPEAKER_00", "start": 0.0, "end": 60.0, "confidence": 1.0,
          "text": "We moved the test tables on Friday and nothing broke."},
         {"speaker": "SPEAKER_01", "start": 60.0, "end": 110.0, "confidence": 0.5,
          "text": "Then production can wait for the backup window."}]
        """

        @Test("a finished transcript shows who speaks, what to check and the way to do it again, with the recording gone")
        func result() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let opened = try Self.open(rig, state: Self.state, turns: Self.turns)
            let seen = try await Self.text("result", Self.panel(opened), height: 1_500)
            for words in ["Do it again", "Play and read", "Who is speaking", "Voice 1", "Voice 2", "Ada",
                          "Rafiq", "was not transcribed", "no longer at", "Save the names",
                          "Open the document", "Preview"] {
                #expect(seen.contains(words), "\(words) cannot be read: \(seen)")
            }
        }

        @Test("a recording without voices says why and offers the way to get them, and no empty fields")
        func withoutVoices() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let opened = try Self.open(
                rig, state: #"{"duration": 60.0, "language": "en", "voices_missing": "token refused"}"#,
                turns: #"[{"speaker": null, "start": 0.0, "end": 9.0, "text": "Hello."}]"#)
            let seen = try await Self.text("without-voices", Self.panel(opened))
            for words in ["The voices were not separated", "refused", "no longer needs one",
                          "Put it back in the queue"] {
                #expect(seen.contains(words), "\(words) cannot be read: \(seen)")
            }
            // There is nothing left to set up: the way out is the queue, not Settings.
            #expect(!seen.contains("Open Settings"))
            #expect(!seen.contains("Save the names"))
        }

        @Test("words with nobody on them and no reason written down are voices that were not separated")
        func noReasonForNoVoices() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let opened = try Self.open(
                rig, state: #"{"duration": 60.0, "language": "en"}"#,
                turns: #"[{"speaker": null, "start": 0.0, "end": 9.0, "text": "Hello."}]"#)
            let seen = try await Self.text("no-reason", Self.panel(opened))
            for words in ["The voices were not separated", "Put it back in the queue"] {
                #expect(seen.contains(words), "\(words) cannot be read: \(seen)")
            }
            #expect(!seen.contains("Save the names") && !seen.contains("0 speakers"))
        }

        @Test("a recording that is being done again says so, and not that the run stopped")
        func beingDoneAgain() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let opened = try Self.open(rig, state: Self.state, turns: "[]")
            let seen = try await Self.text("being-done-again", Self.panel(opened, beingDoneAgain: true))
            #expect(seen.contains("being done again now"), "\(seen)")
            #expect(!seen.contains("Put it back in the queue") && !seen.contains("stopped"))
        }

        @Test("a second run that was stopped does not open on empty fields")
        func stoppedSecondRun() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let opened = try Self.open(rig, state: Self.state, turns: "[]")
            let seen = try await Self.text("stopped-second-run", Self.panel(opened))
            #expect(seen.contains("No voices to name"), "\(seen)")
            #expect(!seen.contains("Save the names"))
        }

        @Test("doing it again says what changes and what is kept before it starts")
        func redo() async throws {
            let rig = Rig(); defer { rig.cleanup() }
            let (_, info) = try Self.open(rig, state: Self.state, turns: Self.turns)
            let job = JobSummary(jobDir: info.jobDir, source: "talk.m4a", sourcePath: info.source,
                                 recorded: "2026-12-24", duration: 1_560, state: "done",
                                 names: [:], speakers: 2, sizeMb: 1, hasOutput: true)
            let sheet = RedoSheet(job: job, languages: WelcomeLayoutTests.languages, busy: false,
                                  onStart: { _, _ in })
            let seen = try await Self.text("redo", sheet, height: 720)
            for words in ["Do this recording again", "Language", "People in the room", "What changes",
                          "What is kept", "24 December 2026", "Cancel"] {
                #expect(seen.contains(words), "\(words) cannot be read: \(seen)")
            }
        }

        @Test("a finished recording dropped again says that its document is safe")
        func droppedAgain() async throws {
            var item = QueueItem(url: URL(fileURLWithPath: "/memos/talk.m4a"))
            item.askedAgain = true
            let pane = PendingPanel(item: .constant(item), languages: WelcomeLayoutTests.languages,
                                    engineBusy: false, naming: false, nextPlace: nil,
                                    continues: false, otherWaiting: 2, onKeep: {}, onStart: {},
                                    onApplyToAll: { _, _ in })
            let seen = try await Self.text("dropped-again", pane)
            for words in ["already has a document", "corrected by hand", "Keep the document I have",
                          "Before starting", "Transcribe"] {
                #expect(seen.contains(words), "\(words) cannot be read: \(seen)")
            }
        }

        @Test("one put back for its voices says that the words stay")
        func backForTheVoices() async throws {
            var item = QueueItem(url: URL(fileURLWithPath: "/memos/talk.m4a"))
            item.askedAgain = true
            let pane = PendingPanel(item: .constant(item), languages: WelcomeLayoutTests.languages,
                                    engineBusy: false, naming: false, nextPlace: nil,
                                    continues: false, otherWaiting: 0, onlyVoicesMissing: true,
                                    onKeep: {}, onStart: {}, onApplyToAll: { _, _ in })
            let seen = try await Self.text("back-for-the-voices", pane)
            #expect(seen.contains("not transcribed again"), "\(seen)")
            #expect(!seen.contains("from the start"))
        }

        /// To be looked at, so only when somebody asks for the pictures.
        @Test("the whole window, with a list, a queue and something to say",
              .enabled(if: PanelsDrawnTests.shots != nil))
        func window() async throws {
            let rig = Rig(); defer { unsetenv("SCRIBA_HOME"); rig.cleanup() }
            setenv("SCRIBA_HOME", rig.dir.path, 1)
            rig.listAJob()
            let model = rig.model()
            model.lookAround()
            #expect(await eventually { model.store.hasRead })
            rig.add("budget meeting.m4a", to: model)
            let failed = rig.add("interview.m4a", to: model)
            model.queue.mark(failed.id, .failed("The file has no audio track."))
            model.notice = "The transcription was stopped. The recording goes on: ⇧⌘R ends it."
            let seen = try await Self.text("window", ContentView(model: model), width: 1_000, height: 700)
            #expect(seen.contains("Drop recordings here"), "\(seen)")
        }
    }
}
