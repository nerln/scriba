import Foundation
import Testing

@testable import Scriba

/// What the app does with a recording once the engine has answered, or has not.
///
/// The cases come from a review of the queue that followed every button to the
/// engine and back. The ones that need a child process use the stand-in
/// interpreter and live in `StandInInterpreterTests`, which runs one test at a time.
struct JobFieldTests {

    static func list(_ extra: String) throws -> JobSummary {
        let text = #"[{"job_dir":"/jobs/a","source":"a.m4a","source_path":"/r/a.m4a","#
            + #""recorded":"","duration":0,"state":"done","names":{},"speakers":0,"#
            + #""size_mb":0,"has_output":true,"archived":false,"collection":"","failed":"""#
            + extra + "}]"
        return try JSONDecoder().decode([JobSummary].self, from: Data(text.utf8))[0]
    }

    @Test("a list from an engine that does not send the newer fields still reads")
    func olderEngine() throws {
        let job = try Self.list("")
        #expect(job.voicesMissing == nil)
        #expect(job.isFinished)
    }

    @Test("a finished recording being done again is both readable and running")
    func runningAgain() throws {
        let job = try Self.list(#","running":true"#)
        #expect(job.isFinished)
        #expect(job.isRunningElsewhere)
        let quiet = try Self.list(#","running":false"#)
        #expect(!quiet.isRunningElsewhere)
    }

    @Test("a recording transcribed with no token says that its voices are missing")
    func voicesMissing() throws {
        #expect(try Self.list(#","voices_missing":true"#).voicesMissing == true)
        let state = try JSONDecoder().decode(
            JobState.self, from: Data(#"{"voices_missing":"no token","language":"it"}"#.utf8))
        #expect(state.voicesMissing == "no token")
        #expect(try JSONDecoder().decode(JobState.self, from: Data("{}".utf8)).voicesMissing == nil)
    }
}

/// What was picked by hand for a recording comes back on its row.
struct ChoicesTests {

    static func job(_ path: String, language: String?, speakers: Int?) -> JobSummary {
        var job = ListTests.job(path, state: "nothing")
        job.chosenLanguage = language
        job.chosenSpeakers = speakers
        return job
    }

    @Test("a recording put back in the queue comes with the language and the count it was given")
    func takesTheChoices() {
        var q = Queue()
        let added = q.add([(url: URL(fileURLWithPath: "/r/a.m4a"), collection: ""),
                           (url: URL(fileURLWithPath: "/r/b.m4a"), collection: "")])
        q.takeChoices(added.map(\.id), from: [Self.job("/r/a.m4a", language: "es", speakers: 3)])
        #expect(q.items.map(\.language) == ["es", "auto"])
        #expect(q.items.map(\.speakers) == [3, 0])
    }

    @Test("what the row already says wins, and a list with no choices changes nothing")
    func theRowWins() {
        var q = Queue()
        let added = q.add([(url: URL(fileURLWithPath: "/r/a.m4a"), collection: "")],
                          language: "it", speakers: 2)
        q.takeChoices(added.map(\.id), from: [Self.job("/r/a.m4a", language: "es", speakers: 3)])
        #expect(q.items[0].language == "it")
        #expect(q.items[0].speakers == 2)

        var fresh = Queue()
        let row = fresh.add([(url: URL(fileURLWithPath: "/r/a.m4a"), collection: "")])
        fresh.takeChoices(row.map(\.id), from: [Self.job("/r/a.m4a", language: "", speakers: 0),
                                               Self.job("/r/b.m4a", language: nil, speakers: nil)])
        #expect(fresh.items[0].language == "auto")
        #expect(fresh.items[0].speakers == 0)
    }

    @Test("the fields are read from the list")
    func decoded() throws {
        let job = try JobFieldTests.list(#","chosen_language":"es","chosen_speakers":4"#)
        #expect(job.chosenLanguage == "es")
        #expect(job.chosenSpeakers == 4)
    }
}

/// A row that failed does not stand in front of a transcript.
struct FailedRowTests {

    @Test("a failed row leaves when another run has the recording, and keeps its reason otherwise")
    func overtaken() {
        var q = Queue()
        var again = QueueTests.item("again.m4a", .failed("x"))
        again.askedAgain = true
        q.items = [QueueTests.item("a.m4a", .failed("already being transcribed")),
                   QueueTests.item("b.m4a", .failed("no audio track")), again]
        let gone = q.reconcile(settled: [canonicalPath("/recordings/b.m4a")],
                               overtaken: [canonicalPath("/recordings/a.m4a"),
                                           canonicalPath("/recordings/again.m4a")])
        #expect(gone.count == 1)
        #expect(q.items.map { $0.url.lastPathComponent } == ["b.m4a", "again.m4a"])
    }

    @Test("with nothing waiting, one button tries every failed one again")
    func tryAgainTogether() {
        var q = Queue()
        q.items = [QueueTests.item("a.m4a", .failed("x")), QueueTests.item("b.m4a", .failed("x"))]
        #expect(q.startTitle == "Try the 2 again")
        q.items.append(QueueTests.item("c.m4a"))
        #expect(q.startTitle == "Transcribe this one")
        q.items.removeLast()
        q.retryFailed()
        #expect(q.items.map(\.state) == [.waiting, .waiting])
        q.items = [QueueTests.item("a.m4a", .failed("x"))]
        #expect(q.startTitle == "Try it again")
    }

    @Test("a failed row comes back at the next launch with its reason")
    func failedSurvivesAQuit() throws {
        var q = Queue()
        q.items = [QueueTests.item("a.m4a", .failed("the disk with the models is not connected"))]
        let data = try JSONEncoder().encode(q.saved)
        let back = Queue.restore(try JSONDecoder().decode([Queue.Saved].self, from: data),
                                 exists: { _ in true })
        #expect(back.items.map(\.state) == [.failed("the disk with the models is not connected")])
    }

    @Test("the document of a recording that failed since can still be opened")
    func documentStaysVisible() {
        let done = ListTests.job("/r/a.m4a", state: "done")
        let stopped = ListTests.job("/r/b.m4a", state: "nothing")
        let paths: Set<String> = [canonicalPath("/r/a.m4a"), canonicalPath("/r/b.m4a")]
        #expect(visibleJobs([done, stopped], hidingQueued: paths, failed: paths) == [done])
        #expect(visibleJobs([done, stopped], hidingQueued: paths).isEmpty)
    }
}

/// Recordings on a disk that is not connected.
struct MissingDiskTests {

    static let away = "/Volumes/No such disk \(UUID().uuidString)"

    @Test("a queued recording on a disk that is away stays, says why, and is saved again")
    func staysInTheQueue() {
        let saved = [Queue.Saved(path: "\(Self.away)/memos/a.m4a", language: "it", speakers: 2),
                     Queue.Saved(path: "/no/such/folder/b.m4a")]
        let q = Queue.restore(saved)
        #expect(q.items.count == 1)
        #expect(q.items[0].isAway)
        #expect(q.items[0].state == .waiting)
        #expect(q.items[0].note?.text.contains("is not connected") == true)
        #expect(q.items[0].note?.isWarning == true)
        #expect(q.saved == [saved[0]])
    }

    @Test("a file missing from a disk that is connected, or from the home, is gone")
    func goneIsGone() {
        #expect(Queue.missingDisk(of: "/Volumes/Here/a.m4a", exists: { $0 == "/Volumes/Here" }) == nil)
        #expect(Queue.missingDisk(of: "/Volumes/Away/a.m4a", exists: { _ in false }) == "Away")
        #expect(Queue.missingDisk(of: "/Users/ada/a.m4a", exists: { _ in false }) == nil)
    }

    @Test("the note goes when the file can be reached again")
    func comesBack() throws {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("scriba-away-\(UUID().uuidString).m4a")
        FileManager.default.createFile(atPath: file.path, contents: Data(count: 200 * 1024))
        defer { try? FileManager.default.removeItem(at: file) }
        var q = Queue()
        q.add([(url: file, collection: "")])
        q.items[0].isAway = true
        q.items[0].note = QueueItem.Note(text: "away", isWarning: true)
        let back = q.refreshMissing()
        #expect(back.count == 1)
        #expect(!q.items[0].isAway)
        #expect(q.items[0].note == nil)
        let nothingMore = q.refreshMissing()
        #expect(nothingMore.isEmpty)
        // One made here has something to say of its own, and says it again.
        q.items[0].say("The recording came out silent.", isWarning: true)
        q.items[0].isAway = true
        q.items[0].note = QueueItem.Note(text: "away", isWarning: true)
        let again = q.refreshMissing()
        #expect(again.count == 1)
        #expect(q.items[0].note?.text == "The recording came out silent.")
    }
}

/// What counts as an interpreter while its path is being typed.
struct InterpreterPathTests {

    @Test("a folder on the way there, half a name and a plain file are not interpreters")
    func onlyAProgram() {
        #expect(Engine.isInterpreter("/bin/sh"))
        #expect(!Engine.isInterpreter("/bin"))
        #expect(!Engine.isInterpreter("/bin/s"))
        #expect(!Engine.isInterpreter("/etc/hosts"))
        #expect(!Engine.isInterpreter(""))
    }
}

/// Runs of the stand-in interpreter, one at a time with the other ones.
extension StandInInterpreterTests {

    @MainActor
    struct QueueEndsTests {

        static func state(_ model: AppModel, _ name: String) -> QueueItem.State? {
            model.queue.items.first { $0.url.lastPathComponent == name }?.state
        }

        /// Looking around also looks in the inbox: here an empty one, not the person's.
        static func lookAround(_ model: AppModel, _ rig: Rig) {
            setenv("SCRIBA_HOME", rig.dir.path, 1)
            model.lookAround()
        }

        // MARK: runs that end late

        @Test("Stop, start, Stop: the first run ending late does not turn the second into a failure")
        func twoStops() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let late = rig.add("late.m4a", to: model)
            model.start(late)
            #expect(await eventually { rig.asked().count == 1 })
            await idle(0.3)     // the stand-in sets its trap after it has logged
            model.stopEverything()
            model.start(late)
            #expect(await eventually { rig.asked().count == 2 })
            await idle(0.3)
            model.stopEverything()
            await idle(3)       // both have ended by now
            #expect(Self.state(model, "late.m4a") == .waiting)
            #expect(model.alertText == nil)
            #expect(model.engine.phase == .idle)
        }

        @Test("the engine's input stays open for as long as the run lasts")
        func lifelineIsHeld() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let held = rig.add("held.m4a", to: model)
            model.start(held)
            #expect(await eventually { !model.engine.isRunning })
            #expect(model.engine.failureReason == nil)
            #expect(model.engine.phase == .done)
        }

        @Test("an engine killed by the system says so, and not its last line or an older reason")
        func killedBySystem() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let item = rig.add("killed.m4a", to: model)
            rig.listAJob(source: item.path, failed: "the token was rejected")
            model.start(item)
            #expect(await eventually { !model.engine.isRunning })
            await idle(1.5)     // long enough for the job to have been read
            #expect(Self.state(model, "killed.m4a")
                    == .failed("The system stopped the engine, most likely for lack of memory."))
            #expect(model.alertText?.contains("Close what you are not using") == true)
        }

        @Test("Transcribe all with only failed rows runs them all again")
        func retriesTheList() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            for name in ["a.m4a", "b.m4a"] {
                let item = rig.add(name, to: model)
                model.queue.mark(item.id, .failed("the disk with the models is not connected"))
            }
            model.startAll()
            #expect(model.runningAll)
            #expect(await eventually { model.queue.isEmpty && !model.runningAll })
            #expect(rig.asked() == ["run a.m4a", "run b.m4a"])
        }

        // MARK: the list

        @Test("a list asked for while one is being read is read again, not forgotten")
        func askedMeanwhile() async {
            let rig = Rig(); defer { rig.cleanup() }
            rig.listAJob()
            let store = JobsStore()
            store.reload()
            await idle(0.3)     // the read has looked at the folder and not answered yet
            FileManager.default.createFile(
                atPath: rig.dir.appendingPathComponent("archived").path, contents: Data())
            await store.reloadAndWait()
            #expect(store.jobs.first?.archived == true)
            #expect(!store.isLoading)
        }

        @Test("with the list unreadable the inbox is not offered, and what was dismissed is remembered")
        func inboxWaitsForTheList() async throws {
            let rig = Rig(); defer { unsetenv("SCRIBA_HOME"); rig.cleanup() }
            let model = rig.model()
            model.remember(dismissed: "/in/swiped.m4a")
            Self.lookAround(model, rig)         // the list reads, and there is no inbox
            #expect(await eventually { model.store.hasRead })
            await idle(0.3)
            #expect(Dismissed.load(from: rig.defaults) == [canonicalPath("/in/swiped.m4a")])

            let inbox = rig.dir.appendingPathComponent("inbox")
            try FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: inbox.appendingPathComponent("memo.m4a").path,
                                           contents: Data(count: 200 * 1024))
            let python = Engine.pythonPath
            Engine.pythonPath = rig.dir.appendingPathComponent("not there").path
            Self.lookAround(model, rig)
            #expect(await eventually { model.store.problem != nil })
            await idle(0.3)
            #expect(model.queue.isEmpty)

            Engine.pythonPath = python
            Self.lookAround(model, rig)
            #expect(await eventually { model.queue.items.count == 1 })
        }

        // MARK: installed with pip, no clone

        @Test("with no package folder the list is read and an old job is archived")
        func noPackageFolder() async {
            let rig = Rig()
            let had = UserDefaults.standard.string(forKey: "enginePath")
            defer {
                if let had { Engine.enginePath = had }
                else { UserDefaults.standard.removeObject(forKey: "enginePath") }
                rig.cleanup()
            }
            Engine.enginePath = rig.dir.appendingPathComponent("no clone here").path
            #expect(Engine.workingFolder.path == NSHomeDirectory())
            rig.listAJob()
            let store = JobsStore()
            await store.reloadAndWait()
            #expect(store.problem == nil)
            #expect(store.jobs.count == 1)
            await store.archive(jobDir: "/jobs/a", value: true)
            #expect(FileManager.default.fileExists(
                atPath: rig.dir.appendingPathComponent("archived").path))
        }

        // MARK: names being saved

        @Test("Stop and Quit leave a save of names alone, and the quit can wait for it")
        func aSaveIsNotStopped() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let a = rig.add("a.m4a", to: model)
            var ended: Engine.Outcome?
            model.engine.applyNames(file: a.url, mapping: ["SPEAKER_00": "Ada"], enroll: true) {
                ended = $0
            }
            model.stopEverything()
            model.engine.cancel()
            model.engine.terminateChild()
            #expect(model.engine.isNaming)
            let saved = await model.engine.namesSaved()
            #expect(saved)
            #expect(ended == .finished)
            #expect(rig.asked() == ["name a.m4a"])
        }

        @Test("a save that is refused is said to have failed, with its reason still there")
        func aRefusedSave() async {
            let rig = Rig(); defer { rig.cleanup() }
            let model = rig.model()
            let item = rig.add("refused.m4a", to: model)
            model.engine.applyNames(file: item.url, mapping: ["SPEAKER_00": "Ada"], enroll: true)
            let saved = await model.engine.namesSaved()
            #expect(!saved)
            #expect(model.engine.errorText == "refused.m4a is busy")
        }

        // MARK: added before the list was read

        @Test("a finished recording dropped before the list is read stays, as asked again")
        func droppedTooEarly() async {
            let rig = Rig(); defer { unsetenv("SCRIBA_HOME"); rig.cleanup() }
            let model = rig.model()
            let url = rig.dir.appendingPathComponent("again.m4a")
            FileManager.default.createFile(atPath: url.path, contents: Data(count: 200 * 1024))
            rig.listAJob(source: canonicalPath(url.path), failed: "")
            #expect(!model.store.hasRead)

            model.enqueue([(url: url, collection: "")])
            #expect(model.queue.items.first?.askedAgain == false)
            Self.lookAround(model, rig)
            #expect(await eventually { model.store.hasRead })
            #expect(await eventually { model.queue.items.first?.askedAgain == true })
            await idle(0.3)
            #expect(Self.state(model, "again.m4a") == .waiting)
        }
    }
}
