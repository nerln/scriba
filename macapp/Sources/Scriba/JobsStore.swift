import Foundation

/// One recording scriba knows about, whether it has been processed or not.
struct JobSummary: Codable, Identifiable, Hashable {
    var id: String { jobDir }
    let jobDir: String
    let source: String
    let sourcePath: String
    let recorded: String
    let duration: Double
    let state: String
    let names: [String: String]
    let speakers: Int
    let sizeMb: Double
    let hasOutput: Bool
    /// Out of the everyday list, but every byte still on disk.
    var archived: Bool = false
    /// The subfolder it was found in, when it came from a folder rather than a
    /// single file. It is the only thing that says which recordings belong
    /// together when somebody adds a tree of them at once.
    var collection: String = ""
    /// Why the last run stopped, in the engine's words. Empty when it did not
    /// stop, or when the folder is from before the engine wrote this down.
    var failed: String = ""
    /// Transcribed for want of a Hugging Face token, so there is a document with nobody in
    /// it. Optional, like every field added from here on: a list from an engine
    /// that does not know it still reads.
    var voicesMissing: Bool?
    /// The language and the head count somebody picked by hand for it, empty and 0
    /// when they were left automatic.
    var chosenLanguage: String?
    var chosenSpeakers: Int?
    /// `sourcePath` spelled as the queue spells it, filled in when the list is read.
    var spelledPath: String?
    /// A run is on it now. `state` stays "done" for a recording that has a document
    /// already, so that the document can be read meanwhile.
    var running: Bool?
    /// Where `recorded` comes from, in the engine's words (audio.py, `recorded_at`).
    var recordedSource: String?

    enum CodingKeys: String, CodingKey {
        case jobDir = "job_dir"
        case source
        case sourcePath = "source_path"
        case recorded, duration, state, names, speakers
        case sizeMb = "size_mb"
        case hasOutput = "has_output"
        case archived, collection, failed
        case voicesMissing = "voices_missing"
        case chosenLanguage = "chosen_language"
        case chosenSpeakers = "chosen_speakers"
        case running
        case recordedSource = "recorded_source"
    }

    /// The day of the recording, saying so when it is only the day of the file: a memo
    /// that was exported or copied carries that one.
    var day: String {
        guard !recorded.isEmpty, recordedSource?.hasPrefix("file ") == true else { return recorded }
        return recorded + " (date of the file)"
    }

    /// What to show in the list. The engine's words are for a terminal.
    var label: String {
        switch state {
        case "done":        return "Ready to read"
        case "running":     return "Being transcribed now, outside this window"
        case "transcribed": return "Transcribed, no document written"
        case "voices only": return "Voices separated, words missing"
        case "text only":   return "Words only, voices not separated"
        default:            return "Started and produced nothing"
        }
    }

    var isFinished: Bool { state == "done" }

    /// The recording it was made from, to compare with what is in the queue. Spelling a
    /// path asks the disk about every folder on the way, and the window needs all of
    /// them each time it is drawn.
    var path: String { spelledPath ?? canonicalPath(sourcePath) }

    func spelled() -> JobSummary {
        var job = self
        job.spelledPath = canonicalPath(sourcePath)
        return job
    }

    /// A run somebody else started, from a terminal or another copy of the app,
    /// is on it this minute. The engine leaves a note in the folder while it
    /// works; without it this row read as a failure for as long as the run took.
    var isRunningElsewhere: Bool { state == "running" || running == true }
}

/// The job rows to draw, given which recordings are in the queue right now.
///
/// A recording that is queued is already one row, under "Waiting". The job
/// folder the engine makes for it exists from the first second of the run, so
/// the list would show the same file twice, with two different descriptions,
/// after a Stop, after a failure, or when the list was refreshed mid-run.
///
/// A recording that failed here and has a document from before is the exception.
/// Both rows are true, and hiding the second one hid a transcript that is still
/// there to be read.
func visibleJobs(_ jobs: [JobSummary], hidingQueued paths: Set<String>,
                 failed: Set<String> = []) -> [JobSummary] {
    jobs.filter { job in
        !paths.contains(job.path) || (job.isFinished && failed.contains(job.path))
    }
}

/// One spelling for a path, so the queue and the engine agree on which file
/// they are talking about. The engine resolves symlinks before it writes the
/// path down (pipeline.py, Job.__init__); the queue holds whatever the Finder
/// handed over.
func canonicalPath(_ path: String) -> String {
    guard !path.isEmpty else { return path }
    return URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path
}

/// A recording waiting to be processed, or being processed now.
struct QueueItem: Identifiable, Hashable {
    enum State: Hashable {
        case waiting
        case running
        case finished
        case failed(String)

        var isFailed: Bool {
            if case .failed = self { return true }
            return false
        }
    }
    let id = UUID()
    let url: URL
    /// The file this item stands for, spelled the way the engine spells it. Once, when
    /// the row is made: it was asked of the disk for every row at every redraw.
    private(set) var path: String
    /// Where it sat relative to the folder it was added from, empty for a file
    /// added on its own.
    var collection: String = ""
    var state: State = .waiting
    /// Read once when the file joins the queue. Reading it from the estimate
    /// meant opening every queued file's container on the main thread on every
    /// redraw, which is why dropping a batch of recordings froze the window.
    var minutes: Double?
    /// The two settings that change what comes out, kept with the recording
    /// they were chosen for. They used to be one pair of values for the whole
    /// window, so picking Italian for one file quietly picked it for the next.
    var language: String = "auto"
    /// How many people were in the room, 0 for "as many as it finds".
    var speakers: Int = 0
    /// The recording already had a finished document when this row was added:
    /// somebody dropped it again, which is how a second run is asked for. Only
    /// then does a finished job leave the row in place (`Queue.reconcile`).
    var askedAgain = false
    /// Its file could not be reached when the app started, because the disk it is on
    /// was not connected.
    var isAway = false

    /// Something to know about this file that is not a reason to refuse it. The
    /// row is still waiting and the engine still decides: it is told, and it
    /// explains itself if the file turns out to be empty.
    struct Note: Hashable, Codable {
        var text: String
        /// A warning is drawn in orange. A hint is only said.
        var isWarning = false
    }
    var note: Note?
    /// What the app had to say about a recording made here: minutes that are missing,
    /// silence, that it is one of two parts. Nothing in the file says it, so it is saved
    /// with the row. The other notes are about the file, and worked out again each time.
    var said: Note?

    mutating func say(_ text: String, isWarning: Bool = false) {
        said = Note(text: text, isWarning: isWarning)
        note = said
    }

    init(url: URL, collection: String = "") {
        self.url = url
        self.collection = collection
        path = canonicalPath(url.path)
    }

    /// The disk it is on is connected again. A link on the way there leads somewhere now.
    mutating func isBack() {
        isAway = false
        path = canonicalPath(url.path)
    }
}

/// Which reads of the job list may land on screen.
///
/// A read takes about three seconds. Archive and delete change the screen at
/// once and the disk a moment later, so a read that began before the change, or
/// while it was being written, describes the old state, and landing it put the
/// archived row back in "Ready to read" (or the deleted one back, to be opened
/// into "This job has no readable state"). The follow-up read after a delete was
/// skipped because the stale one was still in flight. Every change moves the
/// generation on, before the engine is told and again once it has answered; a
/// read counts only if it began at the current generation and nothing is being
/// written while it lands.
struct ReadGate {
    private var generation = 0
    private var commands = 0
    private var owed = false

    enum Verdict: Equatable {
        case apply
        /// Thrown away. `readAgain` says whether to start another read now, or
        /// whether the command still in flight will do that when it answers.
        case discard(readAgain: Bool)
    }

    /// Taken when a read starts, handed back when it lands.
    var token: Int { generation }

    /// A change is about to be made on screen and sent to the engine.
    mutating func commandStarted() {
        commands += 1
        generation += 1
    }

    /// The engine answered. True when a read is owed now: one was thrown away
    /// while this was in flight, or the command failed and the screen may be
    /// ahead of the disk.
    mutating func commandEnded(succeeded: Bool) -> Bool {
        commands -= 1
        generation += 1
        if !succeeded { owed = true }
        return settle()
    }

    mutating func landed(_ token: Int) -> Verdict {
        if token == generation && commands == 0 { return .apply }
        owed = true
        return .discard(readAgain: settle())
    }

    private mutating func settle() -> Bool {
        guard owed, commands == 0 else { return false }
        owed = false
        return true
    }
}

/// The list of everything scriba has touched.
///
/// Read through `scriba jobs list --json` rather than by poking at the job folder
/// from Swift. One source of truth for what a job is, and the CLI stays the thing
/// that defines it.
@MainActor
final class JobsStore: ObservableObject {
    @Published var jobs: [JobSummary] = []
    @Published var isLoading = false
    /// Set when the engine could not be asked. The difference between "you have
    /// no recordings" and "I could not find out" matters: the second one used to
    /// be shown as the first, on a machine holding dozens of transcripts.
    @Published var problem: String?
    /// The list has been read at least once. Until then an empty `jobs` means
    /// nobody knows yet, not that there are none.
    private(set) var hasRead = false

    private var gate = ReadGate()
    /// Somebody asked for the list while it was being read. What that read finds may
    /// be from before the thing they want to see, so it is read once more.
    private var askedMeanwhile = false

    /// For callers that need the list to be current before they act on it.
    func reloadAndWait() async {
        reload()
        while isLoading { try? await Task.sleep(nanoseconds: 40_000_000) }
    }

    func reload() {
        // Reading the list starts a Python interpreter, which takes about three
        // seconds. Command-tabbing in and out a few times used to put three or
        // four of them on the processor at once, each one racing to publish.
        // One more read after this one is as good as any number of them.
        guard !isLoading else { askedMeanwhile = true; return }
        isLoading = true
        let token = gate.token
        let python = Engine.pythonPath
        let root = Engine.enginePath
        let folder = Engine.workingFolder

        Task.detached(priority: .utility) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: python)
            proc.arguments = ["-m", "scriba.cli", "jobs", "list", "--json"]
            proc.currentDirectoryURL = folder
            var env = ProcessInfo.processInfo.environment
            env["PYTHONPATH"] = root
            proc.environment = env
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = FileHandle.nullDevice

            var loaded: [JobSummary]?
            var failure: String?
            if (try? proc.run()) != nil {
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                if proc.terminationStatus != 0 {
                    failure = "The engine exited with code \(proc.terminationStatus) "
                            + "when asked for the list of recordings."
                } else {
                    loaded = (try? JSONDecoder().decode([JobSummary].self, from: data))?
                        .map { $0.spelled() }
                    if loaded == nil { failure = "The list of recordings could not be read." }
                }
            } else {
                failure = "Could not run \(python). Open Settings and check the path."
            }

            let result = loaded
            let problem = failure
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isLoading = false
                let asked = self.askedMeanwhile
                self.askedMeanwhile = false
                // Before anybody waiting for the list can look at it: they are on this
                // actor too, and `isLoading` is up again when they do.
                defer { if asked { self.reload() } }
                switch self.gate.landed(token) {
                case .discard(let readAgain):
                    // Older than something done on screen since: it would undo it.
                    if readAgain, !asked { self.reload() }
                case .apply:
                    self.problem = problem
                    if result != nil { self.hasRead = true }
                    // Only replace the list with one that was actually read. A failed
                    // read used to empty the sidebar, and the app looked like a fresh
                    // install with nothing in it.
                    if let result, result != self.jobs { self.jobs = result }
                }
            }
        }
    }

    /// Take a recording out of the everyday list, or put it back.
    ///
    /// The list moves straight away and the engine is told afterwards. Waiting
    /// for a Python interpreter to start means a row that sits there for a
    /// second after the swipe, which reads as a swipe that did not work.
    func archive(jobDir: String, value: Bool) async {
        gate.commandStarted()
        if let i = jobs.firstIndex(where: { $0.jobDir == jobDir }) {
            jobs[i].archived = value
        }
        let ok = await run(["jobs", "archive", jobDir] + (value ? [] : ["--undo"]))
        if gate.commandEnded(succeeded: ok) { reload() }
    }

    /// Delete a job folder. Never the recording: the engine can do that too, and it does
    /// not go through the Trash. False when the engine refused, which it does while a run
    /// has the folder; the row is back with the next read.
    func forget(jobDir: String) async -> Bool {
        gate.commandStarted()
        jobs.removeAll { $0.jobDir == jobDir }
        let ok = await run(["jobs", "forget", jobDir, "--yes"])
        _ = gate.commandEnded(succeeded: ok)
        reload()
        return ok
    }

    /// One engine command, waited for, output discarded. Says whether it worked.
    ///
    /// A failure reads the list again rather than raising a dialog: the sidebar
    /// is the truth, so a row that comes back says the archive did not happen,
    /// and says it where the person is already looking.
    private func run(_ arguments: [String]) async -> Bool {
        let python = Engine.pythonPath
        let root = Engine.enginePath
        let folder = Engine.workingFolder
        return await Task.detached(priority: .userInitiated) { () -> Bool in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: python)
            proc.arguments = ["-m", "scriba.cli"] + arguments
            proc.currentDirectoryURL = folder
            var env = ProcessInfo.processInfo.environment
            env["PYTHONPATH"] = root
            proc.environment = env
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            guard (try? proc.run()) != nil else { return false }
            proc.waitUntilExit()
            return proc.terminationStatus == 0
        }.value
    }
}
