import SwiftUI
import AVFoundation
import UniformTypeIdentifiers

/// The window.
///
/// The sidebar holds two lists: recordings waiting to be processed, and everything
/// processed before. The detail pane shows whatever is selected.
///
/// Nothing starts on its own. Dropping a file adds it to a queue and stops there,
/// because transcription runs for as long as the recording lasts and is not something
/// anybody should begin by accident.
struct ContentView: View {
    /// What has to outlive the window: the engine, the queue, the job list and
    /// the recorder. See AppModel. The three objects are observed here as well,
    /// because observing the model alone does not notice them change.
    @ObservedObject var model: AppModel
    @ObservedObject private var engine: Engine
    @ObservedObject private var store: JobsStore
    @ObservedObject private var recorder: Recorder

    @State private var selection: Selection?
    @State private var enrollOnSave = true
    @State private var isTargeted = false
    @State private var filter = ""
    @State private var showArchived = false
    /// Observed, so that the banner about it goes when Settings has the right one.
    @AppStorage("pythonPath") private var python = Engine.pythonPath
    @State private var deleting: JobSummary?
    /// The recording somebody asked to do again, while the sheet about it is up.
    @State private var redoing: JobSummary?
    /// The last thing taken away that can be put back.
    @State private var undo: UndoOffer?
    /// Stop was chosen from the menu with only a recording to stop.
    @State private var askingToStop = false
    /// How long the queue was before a folder was looked through.
    @State private var beforeFolder: Int?

    init(model: AppModel) {
        self.model = model
        _engine = ObservedObject(wrappedValue: model.engine)
        _store = ObservedObject(wrappedValue: model.store)
        _recorder = ObservedObject(wrappedValue: model.recorder)
    }

    private var queue: Queue { model.queue }

    enum Selection: Hashable {
        case recording
        case pending(UUID)
        case job(String)
    }

    private let languages = [("auto", "Detect automatically"), ("it", "Italian"),
                             ("es", "Spanish"), ("en", "English"), ("fr", "French"),
                             ("de", "German"), ("pt", "Portuguese")]

    /// The window and what it listens to. Apart from `body` only because one chain
    /// with everything on it is more than the compiler types in reasonable time.
    private var window: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 260, ideal: 300, max: 380)
        } detail: {
            detail
        }
        .frame(minWidth: 900, minHeight: 560)
        .onAppear {
            model.lookAround()
            // Opened from the menu, over a recording that is starting or running.
            if recorder.isRecording, selection == nil { selection = .recording }
        }
        // Coming back to the window is the moment to look again. The same engine
        // is usable from a terminal, on purpose, so a transcription can appear
        // while this window is open and it should not take a relaunch to see it.
        .onReceive(NotificationCenter.default.publisher(
            for: NSApplication.didBecomeActiveNotification)) { _ in
            if !engine.isRunning { model.lookAround() }
        }
        .onReceive(NotificationCenter.default.publisher(for: .scribaRefresh)) { _ in
            model.lookAround()
        }
        .onReceive(NotificationCenter.default.publisher(for: .scribaStart)) { _ in
            // Mid-run it means: let the waiting ones follow.
            model.startAll()
        }
        .onReceive(NotificationCenter.default.publisher(for: .scribaStop)) { _ in
            stopFromMenu()
        }
        // A row that leaves the queue under a selection pointing at it, whether
        // swiped away, reconciled with a job or finished, leaves the selection
        // pointing at nothing.
        .onChange(of: queue.items.map(\.id)) { _, ids in
            if case .pending(let id) = selection, !ids.contains(id) { selection = nil }
        }
        .onReceive(model.selectFirst) { _ in
            if selection == nil, let first = queue.items.first {
                selection = .pending(first.id)
            }
        }
        .onChange(of: python) { _, _ in
            // The list could not be read with the old one.
            if Engine.isConfigured { model.lookAround() }
        }
        .onChange(of: model.scanning) { _, now in
            if now == nil { folderWasRead() }
        }
        .onReceive(model.recordingEnded) { id in
            // Leave a pane that has nothing left to show, for the row the recording
            // became. Somebody reading or naming another recording is left there.
            guard selection == nil || selection == .recording else { return }
            selection = id.map { .pending($0) }
        }
        // Wherever it was started from, the button or the menu.
        .onChange(of: recorder.isRecording) { _, on in if on { selection = .recording } }
        .onReceive(model.followed) { done in
            // Only somebody who was watching this recording is taken to its
            // transcript. During a batch every finished file used to pull the
            // selection to itself, out from under whatever was being read.
            var watching = selection == nil
            if case .pending(let id) = selection, id == done.itemID { watching = true }
            guard watching else { return }
            selection = done.jobDir.map { .job($0) }
        }
    }

    var body: some View {
        window
        .safeAreaInset(edge: .top) { banners }
        .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
            accept(providers)
        }
        .focusedSceneValue(\.recordingActions, selectedActions)
        .sheet(item: $redoing) { job in
            RedoSheet(job: job, languages: languages,
                      busy: engine.isRunning && !engine.isNaming,
                      onStart: { language, speakers in
                          doAgain(job, language: language, speakers: speakers)
                      })
        }
        .overlay {
            if isTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color.accentColor, lineWidth: 3)
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .alert("Something went wrong",
               isPresented: .constant(model.alertText != nil),
               presenting: model.alertText) { _ in
            Button("Close") { engine.errorText = nil }
        } message: { Text($0) }
        .confirmationDialog("Stop the recording?", isPresented: $askingToStop,
                            titleVisibility: .visible) {
            Button("Stop and keep what was recorded", action: stopRecording)
            Button("Go on recording", role: .cancel) { }
        } message: {
            Text("No transcription is running. What was recorded up to now goes to the queue.")
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button(action: recorder.isRecording ? stopRecording : startRecording) {
                    Label(recorder.isRecording ? "Stop recording"
                          : recorder.isStarting ? "Starting…" : "Record",
                          systemImage: recorder.isRecording ? "stop.circle.fill" : "record.circle")
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .tint(recorder.isRecording ? .red : nil)
                // Nothing on screen said that the first press had worked, and a
                // second one is what anybody would try.
                .disabled(recorder.isStarting)
                .help(recorder.isRecording
                      ? "Stop and send it to be transcribed"
                      : "Record a conversation straight into scriba")
            }
            ToolbarItem(placement: .primaryAction) {
                Button(action: openPanel) {
                    Label("Add recordings", systemImage: "plus")
                }
                .keyboardShortcut("o", modifiers: .command)
                .help("Add recordings to the queue")
            }
        }
    }

    /// What has to be read before anything else, across the top of the window.
    private var banners: some View {
        // A wrong interpreter path used to look exactly like a clean install
        // with nothing in it: the state reader fails quietly and the sidebar
        // reads "Nothing yet". Say it once, at the top, before anyone presses
        // a button and waits for the failure.
        VStack(spacing: 0) {
            if !Engine.isInterpreter(python) {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("No Python interpreter at \(python)").bold()
                        Text("Open Settings and point it at the environment where "
                             + "scriba is installed. Nothing will run until then.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    SettingsLink { Text("Open Settings") }
                }
                .padding(12)
                .background(.regularMaterial)
            }
            // The recording that is going on is in trouble. Here and not in its
            // pane, which is one of the things that can be selected.
            if let alarm = recorder.alarm {
                AlarmBanner(text: alarm.text)
            }
            if let scanning = model.scanning {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(scanning).font(.callout)
                    Spacer()
                }
                .padding(12)
                .background(.regularMaterial)
            }
            // What the microphone had to say. Record that does nothing, and a
            // recording that was too short to keep, both said nothing at all.
            if let notice = model.notice {
                NoticeBanner(text: notice, onClose: { model.notice = nil })
            }
            if let offer = undo {
                NoticeBanner(text: offer.text, isWarning: false,
                             action: {
                                 undo = nil
                                 offer.undo()
                             },
                             onClose: { undo = nil })
            }
            if !model.orphans.isEmpty {
                OrphanBanner(text: model.orphanOffer,
                             onAdd: { Task { await model.takeOrphansBack() } },
                             onShow: {
                                 NSWorkspace.shared.activateFileViewerSelecting(
                                     model.orphans.map(\.url))
                             },
                             onLeave: { model.leaveOrphans() })
            }
        }
    }

    // MARK: - sidebar

    private func list(_ rows: SidebarRows) -> some View {
        List(selection: $selection) {
            if recorder.isRecording {
                Section {
                    RecordingRow(meter: recorder.meter).tag(Selection.recording)
                }
            }
            if !rows.queued.isEmpty {
                Section(queue.title) {
                    ForEach(rows.queued) { item in
                        QueueRow(item: item).tag(Selection.pending(item.id))
                            .swipeActions(edge: .trailing) {
                                // Swiping a queued recording takes it out of the
                                // list and touches nothing on disk: the file is
                                // still wherever it was.
                                Button(role: .destructive) {
                                    remove(item)
                                } label: { Label("Remove", systemImage: "xmark") }
                                .disabled(item.state == .running)
                            }
                            .contextMenu { RowMenu(actions: actions(for: item)) }
                    }
                }
            }

            if let problem = store.problem {
                Section {
                    Label(problem, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.orange)
                }
            }

            // Two groups, because they are two different things to a reader. One
            // has a document waiting; the other is a folder of intermediate files
            // and a reason it stopped. They used to sit in one list called
            // "Processed", distinguished by an icon, so the only way to find out
            // which was which was to click and see.
            group("Ready to read", jobs: rows.ready,
                  empty: readySectionEmptyText(loading: store.isLoading, problem: store.problem,
                                               filter: rows.filter, archived: rows.archived.count,
                                               elsewhere: rows.unfinished.count + rows.queued.count))
            group("Not finished", jobs: rows.unfinished, empty: nil)

            // Archived recordings are still on disk and still searchable; they
            // are out of the way rather than gone. The section only exists when
            // there is something in it, and it stays shut until asked, or until a
            // search finds something in it.
            if !rows.archived.isEmpty {
                Section {
                    if showArchived || !rows.filter.isEmpty {
                        ForEach(rows.archived) { job in
                            JobRowView(job: job).tag(Selection.job(job.jobDir))
                                .swipeActions(edge: .trailing) { jobActions(job) }
                                .contextMenu { RowMenu(actions: actions(for: job)) }
                        }
                    }
                } header: {
                    Button {
                        withAnimation { showArchived.toggle() }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: showArchived ? "chevron.down" : "chevron.right")
                                .font(.caption2)
                            Text("Archived (\(rows.archived.count))")
                            Spacer()
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Archived, \(counted(rows.archived.count, "recording", "recordings"))")
                    .accessibilityValue(showArchived ? "Open" : "Closed")
                }
            }
        }
    }

    private var sidebar: some View {
        // The rows once for each drawing. Every group used to work its own out,
        // several times over, and it asks the disk about every recording's path.
        list(SidebarRows(jobs: store.jobs, queue: queue, filter: filter))
        // The strip. What is happening, from wherever you are in the window, and
        // when nothing is happening, the one button that starts everything.
        // Both were here once and went missing in a commit about something
        // else (d7f53a7), which left the queue startable only from a menu.
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if let running = queue.running, engine.isRunning {
                RunningStrip(live: engine.live,
                             name: running.url.lastPathComponent,
                             remaining: queue.waiting.count,
                             onShow: showRunning, onStop: model.stopEverything)
            } else if let title = queue.startTitle {
                VStack(spacing: 8) {
                    Divider()
                    Button(action: model.startAll) {
                        Label(title, systemImage: "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.large)
                    .buttonStyle(.borderedProminent)
                    .disabled(engine.isRunning)
                    if !queue.estimate.isEmpty {
                        Text(queue.estimate)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                    }
                }
                .padding(12)
                .background(.bar)
            }
        }
        // Backspace and Edit > Delete, on whatever row is selected.
        .onDeleteCommand {
            selectedActions.first { $0.enabled && ($0.kind == .delete || $0.kind == .remove) }?.run()
        }
        .searchable(text: $filter, placement: .sidebar,
                    prompt: "Recording, person or folder")
        .confirmationDialog(
            deleting.map { "Delete the work Scriba did on \($0.source)?" } ?? "",
            isPresented: Binding(get: { deleting != nil },
                                 set: { if !$0 { deleting = nil } }),
            titleVisibility: .visible, presenting: deleting
        ) { job in
            let there = FileManager.default.fileExists(atPath: job.sourcePath)
            Button(there ? "Delete the transcript, keep the recording" : "Delete the transcript",
                   role: .destructive) {
                forget(job, withSource: false)
            }
            if there {
                Button("Delete the transcript, move the recording to the Trash",
                       role: .destructive) {
                    forget(job, withSource: true)
                }
            }
            Button("Cancel", role: .cancel) { }
        } message: { job in
            Text(deletionText(recordingIsThere:
                                FileManager.default.fileExists(atPath: job.sourcePath)))
        }
    }

    /// What a swipe offers on a processed recording. Archive first, because it is
    /// the one you can undo.
    @ViewBuilder
    private func jobActions(_ job: JobSummary) -> some View {
        // The first one is what a full swipe does, so it is never Delete.
        Button {
            archive(job, value: !job.archived)
        } label: {
            Label(job.archived ? "Restore" : "Archive",
                  systemImage: job.archived ? "tray.and.arrow.up" : "archivebox")
        }
        .tint(.indigo)
        .disabled(job.isRunningElsewhere)
        Button(role: .destructive) { deleting = job } label: {
            Label("Delete", systemImage: "trash")
        }
        .disabled(job.isRunningElsewhere)
    }

    /// What can be done to a row, for its context menu and for the menu bar: the swipe
    /// alone left out everybody with a plain mouse, a keyboard or VoiceOver.
    private func actions(for job: JobSummary) -> [RowAction] {
        // A terminal is writing in that folder. Taking it away would break the run.
        let free = !job.isRunningElsewhere
        var all: [RowAction] = []
        if job.isFinished {
            all.append(RowAction(kind: .open) { openDocument(of: job) })
        }
        all.append(RowAction(kind: .reveal) {
            let target = Documents.main(ofJob: job.jobDir) ?? job.jobDir
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: target)])
        })
        if job.isFinished {
            all.append(RowAction(kind: .again) { redoing = job })
        } else {
            all.append(RowAction(kind: .finish, enabled: free) { finish(job) })
        }
        all.append(RowAction(kind: job.archived ? .restore : .archive, enabled: free) {
            archive(job, value: !job.archived)
        })
        all.append(RowAction(kind: .delete, enabled: free) { deleting = job })
        return all
    }

    private func actions(for item: QueueItem) -> [RowAction] {
        [RowAction(kind: .reveal) { NSWorkspace.shared.activateFileViewerSelecting([item.url]) },
         RowAction(kind: .remove, enabled: item.state != .running) { remove(item) }]
    }

    /// The same for the selected row, whichever list it is in.
    private var selectedActions: [RowAction] {
        switch selection {
        case .job(let dir):
            guard let job = store.jobs.first(where: { $0.jobDir == dir }) else { return [] }
            return actions(for: job)
        case .pending(let id):
            guard let item = queue.item(id) else { return [] }
            return actions(for: item)
        case .recording, nil:
            return []
        }
    }

    @ViewBuilder
    private func group(_ title: String, jobs: [JobSummary], empty: String?) -> some View {
        if !jobs.isEmpty {
            Section("\(title) (\(jobs.count))") {
                ForEach(jobs) { job in
                    JobRowView(job: job).tag(Selection.job(job.jobDir))
                        .swipeActions(edge: .trailing) { jobActions(job) }
                        .contextMenu { RowMenu(actions: actions(for: job)) }
                }
            }
        } else if let empty {
            Section(title) {
                Text(empty).font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    /// A binding into one row of the queue, for the panel that edits it.
    private func binding(for id: UUID) -> Binding<QueueItem>? {
        guard queue.index(of: id) != nil else { return nil }
        return Binding(
            get: { queue.item(id) ?? QueueItem(url: URL(fileURLWithPath: "/")) },
            set: { new in if let i = model.queue.index(of: id) { model.queue.items[i] = new } })
    }

    // MARK: - detail

    @ViewBuilder
    private var detail: some View {
        if case .recording = selection, recorder.isRecording {
            RecordingPanel(recorder: recorder, language: model.language,
                           languages: languages, onStop: stopRecording)
        } else {
            transcriptionDetail
        }
    }

    @ViewBuilder
    private var transcriptionDetail: some View {
        // The running job no longer takes the pane over. It used to, which meant
        // that for the length of a transcription, which is the length of the
        // recording, there was nothing else you could look at: not the transcript
        // you made this morning, not the one before it. The strip below the
        // sidebar says what is happening from wherever you are, and selecting the
        // running recording still gives you the full panel.
        if let running = queue.running,
           case .pending(let id) = selection, id == running.id, !engine.isNaming {
            ProgressPanel(live: engine.live,
                          current: running.url.lastPathComponent,
                          remaining: queue.waiting.count,
                          continues: model.runningAll,
                          asked: model.askedNext.map { $0.url.lastPathComponent },
                          onStop: model.stopEverything)
        } else if case .pending(let id) = selection,
                  let item = queue.item(id), item.state == .finished {
            // The seconds between the run ending and the row leaving the
            // queue. The setup screen used to show here, with a live button
            // that would have run the file again.
            FinishedPanel(name: item.url.lastPathComponent)
        } else if case .pending(let id) = selection, let item = binding(for: id) {
            PendingPanel(item: item, languages: languages,
                         engineBusy: engine.isRunning && !engine.isNaming,
                         naming: engine.isNaming,
                         nextPlace: model.askedNext.firstIndex { $0.id == id },
                         continues: model.runningAll,
                         otherWaiting: queue.waiting.filter { $0.id != id }.count,
                         onlyVoicesMissing: lacksVoices(item.wrappedValue.path),
                         onKeep: { keepDocument(of: item.wrappedValue) },
                         onStart: { model.start(item.wrappedValue) },
                         onApplyToAll: useForAll)
        } else if case .job(let dir) = selection,
                  let job = store.jobs.first(where: { $0.jobDir == dir }) {
            Group {
                if !job.isFinished {
                    // A folder of intermediate files is not a transcript, and the
                    // speaker panel rendered for one is a heading with nothing
                    // under it and a button that cannot be pressed.
                    UnfinishedPanel(job: job, onFinish: { finish(job) })
                } else if let info = engine.info, info.jobDir == dir {
                    ResultPanel(engine: engine, info: info,
                                enrollOnSave: $enrollOnSave,
                                onRedo: { redoing = job },
                                onSeparate: { finish(job) },
                                beingDoneAgain: job.isRunningElsewhere
                                    || queue.running?.path == job.path)
                        .id(dir)
                } else {
                    JobPanel(job: job, loading: engine.isLoadingState)
                }
            }
            // Keyed on the job, not on the view appearing. Clicking a second
            // recording keeps the same view in the same place, so onAppear does
            // not fire again: the title changed and the contents stayed on the
            // recording before it, which is worse than showing nothing.
            //
            // On all of it and not on its folder: a run or a `scriba name` that ends
            // in a terminal changes the row and not the folder, and the panel stayed
            // on what it had read before, no voices and no document.
            .task(id: job) {
                // Only a finished one is read. An unfinished folder may have no state
                // at all, and the panel that says so got an alert over it.
                if job.isFinished {
                    engine.load(jobDir: job.jobDir, source: job.sourcePath)
                }
                // One with a document too: when that run ends the voices on screen may be
                // other people's.
                if job.isRunningElsewhere { await followRunElsewhere(job) }
            }
        } else {
            Welcome(processed: store.jobs.filter(\.isFinished).count, language: $model.language,
                    languages: languages, onRecord: startRecording,
                    starting: recorder.isStarting)
        }
    }

    /// Whether the document of this recording has the words and no voices.
    private func lacksVoices(_ path: String) -> Bool {
        store.jobs.contains { $0.isFinished && $0.voicesMissing == true && $0.path == path }
    }

    /// Reads the list again when a run started somewhere else ends, while its row is
    /// the one open. The panel used to wait for somebody to press ⌘R. It asks the
    /// folder, which costs nothing: the engine takes its note away when it is done
    /// (pipeline.py, `_release`), and the list is read only then. Ends with the view,
    /// or when the row says something else.
    private func followRunElsewhere(_ job: JobSummary) async {
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            guard !Task.isCancelled,
                  !FileManager.default.fileExists(atPath: job.jobDir + "/running.json")
            else { continue }
            await store.reloadAndWait()
        }
    }

    /// Command O, because that is what it is on every other Mac application.
    ///
    /// Folders are choosable too, and choosing one pulls in every recording
    /// underneath it. A year of voice memos in dated subfolders is one gesture
    /// rather than two hundred, and each one remembers which folder it came from.
    private func openPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio, .movie]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.message = "Recordings, or a folder of them. Nothing starts until you press Transcribe."
        if panel.runModal() == .OK { add(panel.urls) }
    }

    /// Add what was dropped or chosen, and say what was left out. The window took a
    /// drop, outlined it, and could add nothing without a word.
    private func add(_ urls: [URL]) {
        let queued = queue.paths
        let folders = urls.filter { url in
            var isDirectory: ObjCBool = false
            return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory)
                && isDirectory.boolValue
        }
        let files = urls.filter { !folders.contains($0) }
        model.add(urls)
        if let text = leftOutText(
            unreadable: files.filter { !Library.isRecording($0) }.map(\.lastPathComponent),
            queued: files.filter { queued.contains(canonicalPath($0.path)) }.map(\.lastPathComponent)) {
            model.notice = text
        }
        // A folder is looked through in the background: see `folderWasRead`.
        beforeFolder = folders.isEmpty ? nil : queue.items.count
    }

    /// The folder has been looked through and what was in it is in the queue by now.
    private func folderWasRead() {
        if let before = beforeFolder, queue.items.count <= before, model.notice == nil {
            model.notice = "Nothing was added from that folder: there are no recordings in it, "
                         + "or they are in the queue already."
        }
        beforeFolder = nil
    }

    /// Take a recording out of the everyday list, or put it back.
    private func archive(_ job: JobSummary, value: Bool) {
        Task {
            await store.archive(jobDir: job.jobDir, value: value)
            if case .job(let dir) = selection, dir == job.jobDir, value {
                selection = nil
            }
        }
    }

    private func openDocument(of job: JobSummary) {
        guard let document = Documents.main(ofJob: job.jobDir) else {
            model.notice = "\(job.source) has no document in its folder. Doing it again writes one."
            return
        }
        if let problem = Documents.open(document) { model.notice = problem }
    }

    /// Take a row out of the queue, and offer to put it back: with it go the language
    /// and the number of people chosen for it, and a memo from the inbox is not
    /// offered again by itself.
    private func remove(_ item: QueueItem) {
        guard item.state != .running else { return }
        let place = queue.index(of: item.id) ?? queue.items.count
        let madeHere = model.dismiss(item) != nil
        undo = UndoOffer(text: "\(item.url.lastPathComponent) was taken out of the queue. The "
                             + "recording itself "
                             + whatIsLeft(of: item.url.path, madeHere: madeHere)) {
            model.putBack(item, at: place)
            if model.queue.index(of: item.id) != nil { selection = .pending(item.id) }
        }
    }

    /// The settings of one recording for every one that waits, with a way back when
    /// that replaced settings somebody had chosen.
    private func useForAll(language: String, speakers: Int) {
        let before = queue.waiting
        model.applyToAllWaiting(language: language, speakers: speakers)
        let replaced = before.filter {
            ($0.language != "auto" || $0.speakers != 0)
                && ($0.language != language || $0.speakers != speakers)
        }
        guard !replaced.isEmpty else { return }
        undo = UndoOffer(text: "The settings already chosen for "
                             + "\(counted(replaced.count, "recording", "recordings")) were replaced.") {
            for old in replaced {
                guard let i = model.queue.index(of: old.id) else { continue }
                model.queue.items[i].language = old.language
                model.queue.items[i].speakers = old.speakers
            }
        }
    }

    /// Delete what Scriba made for a recording, and move the recording to the Trash if
    /// asked. The engine would unlink it, which nobody can take back.
    private func forget(_ job: JobSummary, withSource: Bool) {
        deleting = nil
        let source = URL(fileURLWithPath: job.sourcePath)
        var inTrash: NSURL?
        if withSource {
            // First, so that when it cannot be moved nothing has been deleted yet.
            do {
                try FileManager.default.trashItem(at: source, resultingItemURL: &inTrash)
            } catch {
                model.notice = "\(job.source) could not be moved to the Trash, so nothing was "
                    + "deleted: \(error.localizedDescription)"
                return
            }
        }
        // An inbox recording whose transcript goes while the file stays is
        // offered again at the next look at the inbox, as if nobody had dealt
        // with it, and lands back in the queue to be transcribed once more.
        if !withSource, Inbox.holds(job.sourcePath) { model.remember(dismissed: job.sourcePath) }
        let madeHere = !withSource && model.leaveOut(job.sourcePath)
        let trashed = inTrash as URL?
        Task {
            guard await store.forget(jobDir: job.jobDir) else {
                // Another run has taken the recording since the row was drawn. It goes back
                // where it was, and the names typed for it stay.
                let back = trashed.map {
                    (try? FileManager.default.moveItem(at: $0, to: source)) != nil
                } ?? true
                model.notice = "\(job.source) was not deleted. Another scriba may be transcribing "
                    + "it right now: try again when it is done."
                    + (back ? "" : " The recording is in the Trash: put it back from there.")
                return
            }
            NameDrafts.shared.forget(job.jobDir)
            if case .job(let dir) = selection, dir == job.jobDir { selection = nil }
            if madeHere {
                // In a hidden folder, and in no list from now on.
                model.notice = "The transcript of \(job.source) was deleted. The recording itself "
                    + whatIsLeft(of: job.sourcePath, madeHere: true)
            }
        }
    }

    /// Put an unfinished recording back in the queue, selected and ready.
    private func finish(_ job: JobSummary) {
        let url = URL(fileURLWithPath: job.sourcePath)
        guard FileManager.default.fileExists(atPath: url.path) else {
            model.notice = job.sourcePath.isEmpty
                ? "Which recording this came from was never written down. Drop it in again."
                : "The recording is no longer at \(job.sourcePath). Put it back there, or drop "
                    + "it in again."
            return
        }
        let path = canonicalPath(url.path)
        let fresh = !queue.paths.contains(path)
        model.enqueue([(url: url, collection: job.collection)], select: false)
        guard let i = model.queue.items.firstIndex(where: { $0.path == path }) else { return }
        if fresh {
            // The engine goes on with the settings the stopped run was given, so the
            // row says those and not "automatic".
            let last = RedoPlan(state: JobState.read(jobDir: job.jobDir), voices: job.speakers,
                                chosen: job.chosenSpeakers)
            if languages.contains(where: { $0.0 == last.language }) {
                model.queue.items[i].language = last.language
            }
            model.queue.items[i].speakers = min(last.speakers, 12)
        }
        selection = .pending(model.queue.items[i].id)
    }

    /// Do a finished recording again. It goes through the queue like any other, so it
    /// waits its turn, can be stopped and says why it failed.
    private func doAgain(_ job: JobSummary, language: String, speakers: Int) {
        let url = URL(fileURLWithPath: job.sourcePath)
        let path = canonicalPath(url.path)
        model.enqueue([(url: url, collection: job.collection)], language: language, select: false)
        guard let i = model.queue.items.firstIndex(where: { $0.path == path }) else { return }
        // Both, and after the row is made: what is on the sheet is the choice, also when
        // it is "automatic" over a language given by hand the last time.
        model.queue.items[i].language = language
        model.queue.items[i].speakers = speakers
        let item = model.queue.items[i]
        selection = .pending(item.id)
        model.start(item)
    }

    /// Take back a second run that has not started: its row leaves the queue, and the
    /// finished recording it was hiding is in the list again.
    private func keepDocument(of item: QueueItem) {
        let path = item.path
        model.dismiss(item)
        selection = store.jobs.first { $0.isFinished && $0.path == path }
            .map { .job($0.jobDir) }
    }

    private func showRunning() {
        if let running = queue.running {
            selection = .pending(running.id)
        }
    }

    // MARK: - actions

    /// Stop in the menu, ⌘. on the keyboard. It is about the transcription, and with
    /// none running and the microphone open it used to do nothing. It does not end a
    /// recording unasked: a batch can finish the moment before it is chosen, and
    /// the meeting would go on with nobody recording it.
    private func stopFromMenu() {
        // A save takes seconds. Stopped halfway, the names are in the list and not in
        // the document.
        guard !engine.isNaming else { return }
        if engine.isRunning {
            model.stopEverything()
            if recorder.isRecording {
                model.notice = "The transcription was stopped. The recording goes on: ⇧⌘R ends it."
            }
        } else if recorder.isRecording {
            askingToStop = true
        }
    }

    /// The pane opens when the recording does: see `isRecording` in `window`.
    private func startRecording() {
        guard model.accepts(.start) else { return }
        Task { await model.startRecording() }
    }

    /// Where the window goes next is decided in one place, `recordingEnded`, whoever
    /// pressed Stop.
    private func stopRecording() {
        guard model.accepts(.stop) else { return }
        model.closeRecording()
    }

    private func accept(_ providers: [NSItemProvider]) -> Bool {
        let files = providers.filter { $0.canLoadObject(ofClass: URL.self) }
        guard !files.isEmpty else { return false }
        // All of a drop at once, so what is said about it is said once.
        let dropped = DroppedFiles()
        let group = DispatchGroup()
        for (i, provider) in files.enumerated() {
            group.enter()
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                dropped.set(i, url)
                group.leave()
            }
        }
        group.notify(queue: .main) {
            Task { @MainActor in add(dropped.urls) }
        }
        return true
    }
}

/// The files of one drop, in order. They arrive one by one, on other threads.
private final class DroppedFiles: @unchecked Sendable {
    private let lock = NSLock()
    private var found: [Int: URL] = [:]

    func set(_ i: Int, _ url: URL?) {
        lock.lock(); defer { lock.unlock() }
        found[i] = url
    }

    var urls: [URL] {
        lock.lock(); defer { lock.unlock() }
        return found.sorted { $0.key < $1.key }.map { $0.value }
    }
}

/// Why some of the files somebody added are not in the queue, or nil when all are.
func leftOutText(unreadable: [String], queued: [String]) -> String? {
    func listed(_ names: [String]) -> String {
        names.count > 3 ? names.prefix(3).joined(separator: ", ") + " and \(names.count - 3) more"
                        : names.joined(separator: ", ")
    }
    var parts: [String] = []
    if !unreadable.isEmpty {
        parts.append("Not added, because Scriba cannot read it: \(listed(unreadable)). It reads "
            + "m4a, mp3, wav, aiff, flac, ogg, opus and most video files.")
    }
    if !queued.isEmpty { parts.append("Already in the queue: \(listed(queued)).") }
    return parts.isEmpty ? nil : parts.joined(separator: " ")
}

/// The end of "The recording itself", once its row or its transcript is gone. Said after
/// looking: it may have been thrown away in the Finder, or its disk be somewhere else.
/// The folder of one that was made here is named, because it is a hidden one.
func whatIsLeft(of path: String, madeHere: Bool) -> String {
    let folder = Recorder.shown(URL(fileURLWithPath: path).deletingLastPathComponent())
    guard FileManager.default.fileExists(atPath: path) else { return "was not found in \(folder)." }
    return madeHere ? "is still in \(folder)." : "was not touched."
}

/// What is said before a transcript is deleted. With the recording gone it can be the last
/// copy of the conversation, and it used to be called something that can be made again.
func deletionText(recordingIsThere: Bool) -> String {
    let gone = "The transcript, its documents and the names typed for it are deleted now and do "
        + "not go to the Trash. "
    guard recordingIsThere else {
        return gone + "The recording was not found where it was, and without it none of this can "
            + "be made again."
    }
    return gone + "The transcript and a document can be made again from the recording, given the "
        + "minutes of work. The names, the changes you made to a document by hand and the copies "
        + "kept from earlier versions cannot. Neither can the recording."
}

/// What the window can take back, and the words for it.
struct UndoOffer {
    let text: String
    let undo: () -> Void
}

// MARK: - what can be done to a row

/// One thing to do to a recording in the list. One list of them for the context menu
/// and the menu bar, so the two cannot come to say different things.
struct RowAction: Identifiable {
    enum Kind: String { case open, reveal, again, finish, archive, restore, delete, remove }

    let kind: Kind
    var enabled = true
    let run: () -> Void
    var id: Kind { kind }

    var title: String {
        switch kind {
        case .open:    return "Open the document"
        case .reveal:  return "Show in Finder"
        case .again:   return "Do it again…"
        case .finish:  return "Put it back in the queue"
        case .archive: return "Archive"
        case .restore: return "Restore"
        case .delete:  return "Delete…"
        case .remove:  return "Remove from the queue"
        }
    }

    var symbol: String {
        switch kind {
        case .open:    return "doc.text"
        case .reveal:  return "folder"
        case .again:   return "arrow.clockwise"
        case .finish:  return "play.fill"
        case .archive: return "archivebox"
        case .restore: return "tray.and.arrow.up"
        case .delete:  return "trash"
        case .remove:  return "xmark"
        }
    }

    /// Only in the menu bar. What Mail uses for the same thing. None for Delete:
    /// ⌘⌫ is also how a line is cleared in the name fields.
    var shortcut: KeyboardShortcut? {
        kind == .archive || kind == .restore
            ? KeyboardShortcut("a", modifiers: [.command, .control]) : nil
    }
}

struct RowMenu: View {
    let actions: [RowAction]
    var inMenuBar = false

    var body: some View {
        ForEach(actions) { action in
            if action.kind == .archive || action.kind == .restore { Divider() }
            Button(role: action.kind == .delete ? .destructive : nil, action: action.run) {
                Label(action.title, systemImage: action.symbol)
            }
            .disabled(!action.enabled)
            .keyboardShortcut(inMenuBar ? action.shortcut : nil)
        }
    }
}

private struct RecordingActionsKey: FocusedValueKey {
    typealias Value = [RowAction]
}

extension FocusedValues {
    /// What the menu bar can do to the row selected in the window.
    var recordingActions: [RowAction]? {
        get { self[RecordingActionsKey.self] }
        set { self[RecordingActionsKey.self] = newValue }
    }
}

/// The Recording menu. ScribaApp puts it in the menu bar with `RecordingCommands()`.
struct RecordingCommands: Commands {
    @FocusedValue(\.recordingActions) private var actions

    var body: some Commands {
        CommandMenu("Recording") {
            if let actions, !actions.isEmpty {
                RowMenu(actions: actions, inMenuBar: true)
            } else {
                Button("Select a recording in the list") { }.disabled(true)
            }
        }
    }
}

/// What the sidebar lists, sorted into its groups and searched.
struct SidebarRows {
    /// What was typed in the search field, without the spaces around it.
    let filter: String
    let queued: [QueueItem]
    /// The recordings with a document, newest first. Archived ones sit apart.
    let ready: [JobSummary]
    /// The ones that stopped somewhere along the way. Kept visible rather than
    /// hidden: the residue of a run that failed is exactly what somebody comes
    /// looking for, and it is also what takes up the disk.
    let unfinished: [JobSummary]
    let archived: [JobSummary]

    init(jobs: [JobSummary], queue: Queue, filter: String) {
        let needle = filter.trimmingCharacters(in: .whitespacesAndNewlines)
        self.filter = needle
        // "jose" finds José: nobody types the accent to look for somebody.
        func found(_ texts: [String]) -> Bool {
            needle.isEmpty || texts.contains { $0.localizedStandardContains(needle) }
        }
        queued = queue.shown.filter { found([$0.url.lastPathComponent, $0.collection]) }
        // One row per recording: a queued file is already listed under the queue, and
        // the folder the engine makes for it must not show up as a second row with a
        // second story.
        //
        // On the recording and on the people in it, because "the one with Ada in it"
        // is how anybody actually looks for a conversation.
        let shown = visibleJobs(jobs, hidingQueued: queue.paths, failed: queue.failedPaths)
            .filter { found([$0.source, $0.collection] + $0.names.values) }
        ready = shown.filter { $0.isFinished && !$0.archived }
        unfinished = shown.filter { !$0.isFinished && !$0.archived }
        archived = shown.filter(\.archived)
    }
}

/// The sentence under an empty "Ready to read", or nothing.
///
/// Nothing when the engine could not be asked: the orange banner above already
/// says so, and "Nothing yet, drop a recording" under it described a machine
/// with dozens of transcripts as a fresh install.
///
/// `archived` and `elsewhere` are the rows in the other groups, searched like this one.
/// The sentence used to look at its own group alone, and said "Nothing yet" over an
/// archive of forty and "Nothing matches" over the match. Doing the only recording again
/// moves its row to the queue, and "Nothing yet" then read as the transcript being gone.
func readySectionEmptyText(loading: Bool, problem: String?, filter: String,
                           archived: Int = 0, elsewhere: Int = 0) -> String? {
    if problem != nil { return nil }
    if loading { return "Reading the list…" }
    if !filter.isEmpty { return archived + elsewhere > 0 ? nil : "Nothing matches \(filter)." }
    if archived > 0 { return "Everything with a document is in the archive, below." }
    return elsewhere > 0 ? nil : "Nothing yet. Drop a recording anywhere in this window."
}

/// The sentence for a live text whose language is a guess, or nil when the
/// person chose one.
///
/// The speech model behind the live text cannot detect a language, and the
/// pipeline's detection samples the finished file, which does not exist yet. So
/// "detect automatically" means the language of this Mac (LiveTranscriber,
/// `resolve`: keep the two in step), and a Spanish conversation on an Italian
/// Mac came out as Italian words of Spanish speech with nothing to say so.
func liveLanguageNote(language: String,
                      systemCode: String? = Locale.current.language.languageCode?.identifier)
    -> String? {
    guard language == "auto" else { return nil }
    let code = systemCode ?? "en"
    let name = Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code
    return "The language is a guess: live text cannot detect it, so it is listening for "
         + "\(name), the language of this Mac. In another language it will be wrong. "
         + "The document is not affected: its language is detected afterwards from "
         + "the whole recording."
}

/// A line across the top of the window for something that has no row to sit on.
struct NoticeBanner: View {
    let text: String
    /// Something went wrong, as opposed to something was done.
    var isWarning = true
    /// Takes back what the text is about, when it can be.
    var action: (() -> Void)? = nil
    let onClose: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: isWarning ? "exclamationmark.triangle.fill" : "info.circle")
                .foregroundStyle(isWarning ? Color.orange : .secondary)
            Text(text)
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
            if let action { Button("Undo", action: action) }
            Button("Close", action: onClose).buttonStyle(.link)
                .accessibilityLabel("Close this message")
        }
        .padding(12)
        .background(.regularMaterial)
    }
}

/// Recordings found on disk that are in no list. An offer: nothing happens to them
/// until one of the three is pressed.
struct OrphanBanner: View {
    let text: String
    let onAdd: () -> Void
    let onShow: () -> Void
    let onLeave: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "waveform.badge.exclamationmark").foregroundStyle(.orange)
            Text(text)
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            Button("Add to the list", action: onAdd)
            Button("Show in Finder", action: onShow).buttonStyle(.link)
            Button("Leave it there", action: onLeave).buttonStyle(.link)
        }
        .padding(12)
        .background(.regularMaterial)
    }
}

/// Something wrong with the recording that is going on. It has no Close: it goes
/// away by itself when the recording is right again, and not before.
struct AlarmBanner: View {
    let text: String

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
            Text(text)
                .font(.callout).bold()
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .background(.regularMaterial)
    }
}

// MARK: - recording

/// The sidebar row while the microphone is open.
///
/// It observes `LiveMeter` and nothing else, on purpose. The level moves ten
/// times a second, and a view that observed the recorder as a whole would redraw
/// the sidebar, the queue and the job list at that rate.
struct RecordingRow: View {
    @ObservedObject var meter: LiveMeter

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "record.circle.fill")
                .foregroundStyle(.red)
                .symbolEffect(.pulse)
            VStack(alignment: .leading, spacing: 1) {
                Text("Recording").lineLimit(1)
                Text(elapsed).font(.caption).foregroundStyle(.secondary)
                    .monospacedDigit()
            }
            Spacer()
            LevelBar(peak: meter.peak)
        }
        .padding(.vertical, 2)
    }

    private var elapsed: String {
        let total = Int(meter.seconds)
        return String(format: "%02d:%02d", total / 60, total % 60)
    }
}

/// A level meter that exists to answer one question: is anything reaching the
/// microphone. A recording that comes out silent is otherwise invisible until
/// the transcript arrives empty half an hour later.
struct LevelBar: View {
    let peak: Float

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule()
                    .fill(peak < 0.005 ? Color.orange : Color.green)
                    .frame(width: max(2, geo.size.width * CGFloat(scaled)))
            }
        }
        .frame(width: 44, height: 5)
        .help(peak < 0.005 ? "Nothing is reaching the microphone" : "Input level")
        .accessibilityElement()
        .accessibilityLabel("Input level")
        .accessibilityValue(peak < 0.005 ? "Nothing is reaching the microphone"
                                         : "\(Int(scaled * 100)) percent")
    }

    /// Ears are logarithmic and so are meters. On a linear scale ordinary speech
    /// sits in the leftmost tenth and the bar looks broken.
    private var scaled: Double {
        let db = 20 * log10(Double(max(peak, 1e-5)))
        return min(1, max(0, (db + 50) / 50))
    }
}

/// The pane while recording: how long, how loud, and the live text if it is on.
struct RecordingPanel: View {
    @ObservedObject var recorder: Recorder
    /// Shown, not chosen: it was set on the welcome screen before recording.
    let language: String
    let languages: [(String, String)]
    let onStop: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            Divider()
            if recorder.liveTextEnabled {
                LiveTextView(live: recorder.live, languageNote: liveLanguageNote(language: language))
            } else {
                explanation
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                RecordingClock(meter: recorder.meter)
                Spacer()
                if let name = recorder.inputName {
                    Label(name, systemImage: "mic")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .help("The microphone it is recording from. It is chosen in System Settings > Sound.")
                }
                // Shown, not offered. The speech model is asked for once, when the
                // recording starts, so this cannot change mid-session; it is here
                // to say which way it was set, and the places to set it are the
                // welcome screen and Settings.
                Label(recorder.liveTextEnabled ? "Live text on" : "Live text off",
                      systemImage: recorder.liveTextEnabled ? "text.bubble" : "text.bubble.badge.xmark")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .help("Set before recording starts, on the welcome screen or in Settings.")
                Label(languageName, systemImage: "globe")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .help("The language this recording is queued with. Set before recording starts, on the welcome screen.")
                Button(role: .destructive, action: onStop) {
                    Label("Stop", systemImage: "stop.fill")
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
            }
            // What happened to it so far. This line read `warning`, which is about a
            // recording that is over and was never set while this pane was open.
            ForEach(Array(recorder.notes.enumerated()), id: \.offset) { _, note in
                Label(note, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(20)
    }

    private var languageName: String {
        languages.first { $0.0 == language }?.1 ?? language
    }

    private var explanation: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Recording to \(Recorder.shown(recorder.writingTo ?? recorder.everyFolder[0]))")
                .font(.callout)
            Text("When you stop, the recording is added to the queue. Nothing is "
                 + "transcribed until you press Transcribe, because that can take up to "
                 + "half as long as the conversation did.")
                .font(.callout)
                .foregroundStyle(.secondary)
            Text("Turn on Live text before you start recording to see the words as "
                 + "they are spoken. That preview comes from the speech model built "
                 + "into macOS and is thrown away when you stop; the document is "
                 + "always produced afterwards by whisper large-v3, which makes "
                 + "fewer mistakes.")
                .font(.callout)
                .foregroundStyle(.secondary)
            Spacer()
        }
        .padding(20)
        .frame(maxWidth: 620, alignment: .leading)
    }
}

/// Split out so the ticking clock redraws by itself and not the whole panel.
struct RecordingClock: View {
    @ObservedObject var meter: LiveMeter

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "record.circle.fill")
                .font(.title2)
                .foregroundStyle(.red)
                .symbolEffect(.pulse)
            Text(elapsed).font(.title.monospacedDigit())
            LevelBar(peak: meter.peak)
        }
    }

    private var elapsed: String {
        let total = Int(meter.seconds)
        return String(format: "%02d:%02d", total / 60, total % 60)
    }
}

/// The live preview. Committed text in the normal colour, the current hypothesis
/// greyed: the second half is still moving and the reader should be able to see
/// which half that is.
struct LiveTextView: View {
    @ObservedObject var live: LiveText
    /// Set when the language is a guess, so the pane says so above the words.
    let languageNote: String?
    /// The settled text, cut into paragraphs. It was one Text with the guess joined on,
    /// and the guess changes ten times a second: two hours of conversation were laid
    /// out again at each change. Now only the last paragraph is.
    @State private var paragraphs: [String] = []
    /// Off to go back and read. Every settled sentence used to pull the view down.
    @State private var follow = true

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        if let unavailable = live.unavailable {
                            Label(unavailable, systemImage: "info.circle")
                                .font(.callout)
                                .foregroundStyle(.secondary)
                        }
                        if let languageNote {
                            Label(languageNote, systemImage: "questionmark.circle")
                                .font(.callout)
                                .foregroundStyle(.orange)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        ForEach(Array(paragraphs.dropLast().enumerated()), id: \.offset) { p in
                            Text(p.element).textSelection(.enabled)
                        }
                        // One Text built by concatenation rather than two views, so
                        // the hypothesis flows on from the settled words instead of
                        // starting its own paragraph. The modifier goes on the whole
                        // thing: applied to the first half it stops being a Text.
                        (Text(paragraphs.last ?? "")
                         + Text(paragraphs.isEmpty ? "" : " ")
                         + Text(live.guess).foregroundColor(.secondary))
                            .textSelection(.enabled)

                        if live.preparing {
                            Text("The speech model is getting ready, and the first time it is "
                                 + "downloaded. Everything said meanwhile is being recorded.")
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        } else if live.settled.isEmpty && live.guess.isEmpty
                                    && live.unavailable == nil {
                            Text("Listening…").foregroundStyle(.secondary)
                        }
                        Color.clear.frame(height: 1).id(bottom)
                    }
                    .font(.system(size: 15))
                    .lineSpacing(4)
                    .frame(maxWidth: 720, alignment: .leading)
                    .padding(20)
                }
                .onAppear { paragraphs = liveParagraphs(live.settled) }
                .onChange(of: live.settled) { _, text in
                    paragraphs = liveParagraphs(text)
                    if follow { withAnimation { proxy.scrollTo(bottom, anchor: .bottom) } }
                }
                // The guess as well: a long sentence went on below the edge until it
                // settled. Without the animation, which would never finish.
                .onChange(of: live.guess) { _, _ in
                    if follow { proxy.scrollTo(bottom, anchor: .bottom) }
                }
                .onChange(of: follow) { _, on in
                    if on { proxy.scrollTo(bottom, anchor: .bottom) }
                }
            }
            Toggle("Follow", isOn: $follow)
                .toggleStyle(.checkbox)
                .help("Keep the words being spoken in view. Turn it off to go back and read.")
                .padding(.horizontal, 20)
                .padding(.vertical, 8)
        }
    }

    private var bottom: String { "live-bottom" }
}

/// The text cut into paragraphs of about `length` characters, at the end of a sentence
/// where there is one near and at a space where there is not.
///
/// Cut from the start, so as the text grows only the last paragraph changes and the
/// ones before it are never drawn again.
func liveParagraphs(_ text: String, length: Int = 600) -> [String] {
    var out: [String] = []
    var rest = Substring(text)
    // Cut only when all the text up to `limit`, which is how far a good place is looked
    // for, is there: before that the cut would move as more text comes.
    while let from = rest.index(rest.startIndex, offsetBy: length, limitedBy: rest.endIndex),
          let limit = rest.index(from, offsetBy: length / 2, limitedBy: rest.endIndex) {
        let ahead = rest[from..<limit]
        var cut = ahead.lastIndex(of: " ") ?? limit
        var before: Character = " "
        for i in ahead.indices {
            if ahead[i] == " ", ".?!…".contains(before) {
                cut = i
                break
            }
            before = ahead[i]
        }
        out.append(String(rest[..<cut]))
        rest = rest[cut...].drop { $0 == " " }
    }
    if !rest.isEmpty { out.append(String(rest)) }
    return out
}

// MARK: - rows

struct QueueRow: View {
    let item: QueueItem
    var body: some View {
        HStack(spacing: 8) {
            switch item.state {
            case .waiting:  Image(systemName: "clock").foregroundStyle(.secondary)
            case .running:  ProgressView().controlSize(.small)
            case .finished: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
            case .failed:   Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
            VStack(alignment: .leading, spacing: 1) {
                HStack(spacing: 4) {
                    Text(item.url.lastPathComponent).lineLimit(1)
                    // The words are in the panel; the row only says there are some.
                    if let note = item.note {
                        Image(systemName: note.isWarning ? "exclamationmark.triangle.fill"
                                                         : "info.circle")
                            .font(.caption)
                            .foregroundStyle(note.isWarning ? Color.orange : .secondary)
                            .help(note.text)
                    }
                }
                if case .failed(let why) = item.state {
                    Text(why).font(.caption).foregroundStyle(.orange)
                } else if !item.collection.isEmpty {
                    // Which folder it came from. Adding a tree of recordings puts
                    // forty rows in the list whose names are all "Recording 12",
                    // and the folder is the only thing telling them apart.
                    Label(item.collection, systemImage: "folder")
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
        }
    }
}

struct JobRowView: View {
    let job: JobSummary

    var body: some View {
        HStack(spacing: 8) {
            if job.isRunningElsewhere {
                ProgressView().controlSize(.small).frame(width: 16)
            } else {
                Image(systemName: job.isFinished ? "doc.text.fill" : "waveform")
                    .foregroundStyle(job.isFinished ? Color.accentColor : .secondary)
                    .frame(width: 16)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(job.source)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            // Without this the longest name in the list decides how wide the
            // column wants to be, and the sidebar grew until it ran off the
            // side of the screen.
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .help(job.names.isEmpty ? job.source
              : job.source + " · " + job.names.values.sorted().joined(separator: ", "))
    }

    /// One line, in the order somebody scans it: when, how long, who.
    private var subtitle: String {
        var parts: [String] = []
        if !job.recorded.isEmpty { parts.append(job.day) }
        if job.duration > 0 { parts.append(shortDuration(job.duration)) }
        if job.isFinished {
            if job.isRunningElsewhere {
                parts.append("being transcribed again now, outside this window")
            } else if job.voicesMissing == true {
                parts.append("voices not separated")
            } else if !job.names.isEmpty {
                parts.append(job.names.values.sorted().joined(separator: ", "))
            } else if job.speakers > 0 {
                parts.append(job.speakers == 1 ? "1 voice, unnamed"
                                               : "\(job.speakers) voices, unnamed")
            }
        } else {
            parts.append(job.label.lowercased())
        }
        return parts.joined(separator: "  ")
    }
}

// MARK: - panels

/// A recording that started and stopped somewhere in the middle.
///
/// Says which part exists and which does not, in the order the work happens, and
/// offers the one thing worth doing about it. The alternative, and what this
/// replaced, was the speaker panel with nothing in it: a heading called "Who is
/// speaking" over an empty space, and a save button that could not be pressed.
struct UnfinishedPanel: View {
    let job: JobSummary
    let onFinish: () -> Void

    private var sourceIsThere: Bool {
        FileManager.default.fileExists(atPath: job.sourcePath)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 6) {
                Text(job.source).font(.title2).bold().textSelection(.enabled)
                HStack(spacing: 14) {
                    if !job.recorded.isEmpty {
                        Label(job.day, systemImage: "calendar")
                    }
                    if job.duration > 0 {
                        Label(humanDuration(job.duration), systemImage: "clock")
                    }
                }
                .font(.callout).foregroundStyle(.secondary)
            }

            VStack(alignment: .leading, spacing: 10) {
                Text(job.label).font(.headline)
                Text(explanation).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !job.failed.isEmpty && !job.isRunningElsewhere {
                    // The engine's own words for why it stopped. They used to
                    // exist only in the terminal that printed them.
                    Label(job.failed, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
            }

            if job.isRunningElsewhere {
                Text("It moves to Ready to read when that run finishes.")
                    .font(.caption).foregroundStyle(.secondary)
            } else if job.sourcePath.isEmpty {
                Label("Which recording this came from was never written down",
                      systemImage: "questionmark.folder")
                    .foregroundStyle(.orange)
                Text("The folder is from a run older than this version. Drop the "
                     + "recording in again; what was computed for it is still here.")
                    .font(.caption).foregroundStyle(.secondary)
            } else if sourceIsThere {
                Button(action: onFinish) {
                    Label("Put it back in the queue", systemImage: "play.fill")
                }
                .controlSize(.large)
                .buttonStyle(.borderedProminent)
                Text("It picks up from what is already there. The stages it finished "
                     + "are not done again.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Label("The recording is no longer at \(job.sourcePath)",
                      systemImage: "questionmark.folder")
                    .foregroundStyle(.orange)
                Text("Put the file back where it was, or drop it in again as a new "
                     + "recording. What was computed for it is still here.")
                    .font(.caption).foregroundStyle(.secondary)
            }

            Button {
                NSWorkspace.shared.activateFileViewerSelecting(
                    [URL(fileURLWithPath: job.jobDir)])
            } label: {
                Label("Show what it produced", systemImage: "folder")
            }
            .buttonStyle(.link)

            }
            .padding(28)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var explanation: String {
        switch job.state {
        case "running":
            return "Another scriba is transcribing this recording right now, from a "
                 + "terminal or another window. This window cannot stop it."
        case "transcribed":
            return "The words and the voices are both here. The documents were never "
                 + "written, which is the last and quickest step."
        case "voices only":
            return "The voices were separated and the speech was never transcribed. "
                 + "Transcription is the long part: up to half the length of the "
                 + "recording."
        case "text only":
            return "The words are here and nobody was separated, so there is a "
                 + "transcript with no idea of who said what."
        default:
            return "This run stopped before it produced anything. Nothing was kept "
                 + "except the folder."
        }
    }
}

struct Welcome: View {
    let processed: Int
    /// The microphone language. It sets the live text and is the language the
    /// recording joins the queue with, so it is chosen here, before recording,
    /// next to the switch for the live text. It had no control anywhere, and
    /// stayed on automatic.
    @Binding var language: String
    let languages: [(String, String)]
    let onRecord: () -> Void
    /// Record was pressed and the microphone is not open yet.
    var starting = false
    /// The live preview has to be decided here, because once recording has started
    /// it is too late: the speech model is asked for once, at that moment. It used
    /// to live only in the recording panel, where
    /// the switch was visible and disabled and there was no way to reach it in
    /// time, which is a switch that does nothing.
    @AppStorage("liveTextEnabled") private var liveText = false

    var body: some View {
        // In a scroll view like every other panel of the detail pane: the
        // language line made this one taller than a short window. The content
        // is still centred when it fits.
        GeometryReader { geo in
            ScrollView {
                content
                    .padding()
                    .frame(maxWidth: .infinity, minHeight: geo.size.height)
            }
        }
    }

    private var liveTextToggle: some View {
        Toggle("Show the words while recording", isOn: $liveText)
            .toggleStyle(.checkbox)
    }

    private var languagePicker: some View {
        // The pop-up gets a width of its own. `fixedSize` alone was not enough:
        // in the real window, after a relaunch, the natural width it fixed was
        // 32 points, the first letter and the arrows. The widest name in the
        // list, "Detect automatically", fits in 180.
        HStack(spacing: 6) {
            Text("Language")
            Picker("Language", selection: $language) {
                ForEach(languages, id: \.0) { Text($0.1).tag($0.0) }
            }
            .labelsHidden()
            .frame(width: 180)
        }
        .fixedSize()
        .help("The language of the conversation. It sets the live text, and the "
              + "recording joins the queue with it.")
    }

    private var content: some View {
        VStack(spacing: 14) {
            Image(systemName: "waveform").font(.system(size: 44)).foregroundStyle(.secondary)
            Text("Drop recordings here").font(.title3).bold()
            Text("Voice memos, .m4a, .mp3, .wav, or a video. Nothing starts until you "
                 + "press Transcribe. The audio never leaves this Mac.")
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 400)

            Divider().frame(width: 260).padding(.vertical, 4)

            Button(action: onRecord) {
                Label(starting ? "Starting…" : "Record a conversation",
                      systemImage: "record.circle")
            }
            .controlSize(.large)
            .disabled(starting)
            // Side by side when the pane has room for both, one above the other when
            // it has not. A pop-up button offered less than its own width is not
            // cut off or wrapped, it shrinks to a few points showing the first
            // letter and an ellipsis: after a relaunch the Language picker was seen
            // 32 points wide. `fixedSize` keeps it at its natural width, and since
            // it no longer gives way the layout has to, so the row falls back to two
            // lines instead of squeezing the checkbox's words.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 18) { liveTextToggle; languagePicker }
                VStack(spacing: 10) { liveTextToggle; languagePicker }
            }
            Text(liveText
                 ? "A preview from the model built into macOS, about a second behind. "
                   + "It is not kept: the document still comes from whisper afterwards."
                 : "The recording goes into the queue when you stop it.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)
            if liveText, let guess = liveLanguageNote(language: language) {
                Text(guess)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 380)
            }

            if processed > 0 {
                Text("\(counted(processed, "recording", "recordings")) with a document, listed "
                     + "in the sidebar.")
                    .font(.caption).foregroundStyle(.secondary)
                    .padding(.top, 6)
            }
        }
    }
}

/// The pane for a recording that has not been processed yet.
///
/// The button sits in the same view as the sentence describing it. An earlier version
/// put the instruction here and the button in the sidebar, and a version after that
/// put both here inside a stack where the message claimed all the height and pushed
/// the button off the bottom of the window. Both read as a broken app.
struct PendingPanel: View {
    @Binding var item: QueueItem
    let languages: [(String, String)]
    /// Another recording is being transcribed. The button then queues this one
    /// behind it rather than doing nothing.
    let engineBusy: Bool
    /// A save of names is running. Nothing can start behind it, and the button
    /// used to look live and do nothing.
    let naming: Bool
    /// Where this one is among those asked to run after the current one, from 0, or
    /// nil when nobody asked. The button used to stay as it was after the press.
    let nextPlace: Int?
    /// Transcribe all is on: the waiting ones follow by themselves.
    let continues: Bool
    /// How many other recordings are waiting, for the shortcut that gives them
    /// all the same settings.
    let otherWaiting: Int
    /// The document it has holds the words and not who said them, so this run is for the
    /// voices.
    var onlyVoicesMissing = false
    /// Leave the document as it is, for a recording that already has one.
    let onKeep: () -> Void
    let onStart: () -> Void
    let onApplyToAll: (_ language: String, _ speakers: Int) -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(item.url.lastPathComponent).font(.title2).bold()
                    Text(item.url.deletingLastPathComponent().path)
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }

                if let note = item.note {
                    Label(note.text, systemImage: note.isWarning ? "exclamationmark.triangle.fill"
                                                                 : "info.circle")
                        .font(.callout)
                        .foregroundStyle(note.isWarning ? Color.orange : .secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }

                if case .failed(let why) = item.state {
                    // The reason stays here, on the recording it belongs to. The
                    // alert that carried it is dismissed once and gone.
                    Label(why, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }

                if item.askedAgain {
                    // Dropped again, or put here from its row. This row hides the
                    // finished one, so it has to say that the document is safe.
                    VStack(alignment: .leading, spacing: 6) {
                        Text(onlyVoicesMissing ? RedoPlan.onlyTheVoices : RedoPlan.alreadyDone)
                            .font(.callout).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Button("Keep the document I have", action: onKeep)
                            .help("Take this out of the queue and go back to the transcript")
                    }
                }

                GroupBox("Before starting") {
                    VStack(alignment: .leading, spacing: 14) {
                        Picker("Language", selection: $item.language) {
                            ForEach(choices, id: \.0) { Text($0.1).tag($0.0) }
                        }
                        Text("Pick the wrong language and Whisper does not fail. It guesses, "
                             + "and between two close languages the guess comes out as fluent, "
                             + "punctuated, invented text. When in doubt leave it automatic.")
                            .font(.caption).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)

                        Divider()

                        Stepper(item.speakers == 0
                                ? "People in the room: as many as it finds"
                                : "People in the room: \(item.speakers)",
                                value: $item.speakers, in: 0...12)
                        Text("The single setting that most affects whether the voices come "
                             + "out right. If you know the number, say it.")
                            .font(.caption).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)

                        if otherWaiting > 0 {
                            Divider()
                            HStack {
                                Text("These two settings are for this recording only.")
                                    .font(.caption).foregroundStyle(.secondary)
                                Spacer()
                                Button(otherWaiting == 1
                                       ? "Use them for the other one too"
                                       : "Use them for all \(otherWaiting + 1) waiting") {
                                    onApplyToAll(item.language, item.speakers)
                                }
                                .controlSize(.small)
                            }
                        }
                    }
                    .padding(6)
                }

                Button(action: onStart) {
                    Label(buttonTitle, systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .controlSize(.large)
                .buttonStyle(.borderedProminent)
                .disabled(!Queue.canStart(item.state, engineBusy: naming)
                          || (engineBusy && nextPlace != nil))

                Text(footer)
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(28)
            .frame(maxWidth: 620, alignment: .leading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    /// The languages offered, and the one this recording was given from a terminal
    /// if it is not among them: a picker with no entry for its value shows nothing.
    private var choices: [(String, String)] {
        let code = item.language
        if languages.contains(where: { $0.0 == code }) { return languages }
        let name = Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code
        return languages + [(code, name)]
    }

    private var buttonTitle: String {
        if engineBusy {
            return nextPlace == nil ? "Transcribe after the current one"
                                    : "Goes after the current one"
        }
        if item.state.isFailed { return "Try again" }
        return "Transcribe"
    }

    private var footer: String {
        if naming {
            return "The names are being saved. This can start when that is done."
        }
        if engineBusy { return Self.busyText(nextPlace: nextPlace, continues: continues) }
        return "Transcription and voice separation both run on the Mac's graphics "
             + "chip and take up to about half the length of the recording. The rest "
             + "of the window stays usable meanwhile; quitting the app stops the run."
    }
}

extension PendingPanel {
    /// What pressing the button does, or did, while another recording is transcribed.
    nonisolated static func busyText(nextPlace: Int?, continues: Bool) -> String {
        guard let nextPlace else {
            return continues
                ? "Another recording is being transcribed and Transcribe all is on, so this one "
                    + "gets its turn. Press the button to put it first."
                : "Another recording is being transcribed. Press the button and this one "
                    + "goes next, as soon as that one finishes. Then it stops: the others "
                    + "wait until you choose Transcribe all."
        }
        let when = nextPlace == 0
            ? "It starts as soon as the recording that is running ends."
            : "It starts after the one that is running and "
                + "\(counted(nextPlace, "other", "others")) asked for before it."
        return when + (continues ? " Transcribe all is on, so the rest follow."
                                 : " Then it stops: the others wait until you choose Transcribe all.")
    }
}

/// Doing a finished recording again: the two settings that change what comes out,
/// starting from those of last time, and what will be different, before it starts.
struct RedoSheet: View {
    let job: JobSummary
    let languages: [(String, String)]
    /// Another recording is being transcribed, so this one goes after it.
    let busy: Bool
    let onStart: (_ language: String, _ speakers: Int) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var language: String
    @State private var speakers: Int
    private let plan: RedoPlan
    private let changedByHand: Bool
    private let namesNotSaved: Bool
    private let recordingIsThere: Bool

    init(job: JobSummary, languages: [(String, String)], busy: Bool,
         onStart: @escaping (_ language: String, _ speakers: Int) -> Void) {
        let plan = RedoPlan(state: JobState.read(jobDir: job.jobDir), voices: job.speakers,
                            chosen: job.chosenSpeakers)
        self.job = job
        self.busy = busy
        self.onStart = onStart
        self.plan = plan
        // A language given in a terminal may not be one this window offers.
        self.languages = languages.contains { $0.0 == plan.language } ? languages
            : languages + [(plan.language, languageName(plan.language))]
        _language = State(initialValue: plan.language)
        _speakers = State(initialValue: min(plan.speakers, 12))
        changedByHand = Documents.changedByHand(Documents.main(ofJob: job.jobDir))
        namesNotSaved = NameDrafts.shared.all[job.jobDir] != nil
        recordingIsThere = FileManager.default.fileExists(atPath: job.sourcePath)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Do this recording again").font(.title3).bold()
                Text(job.source).font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }

            VStack(alignment: .leading, spacing: 4) {
                Picker("Language", selection: $language) {
                    ForEach(languages, id: \.0) { Text($0.1).tag($0.0) }
                }
                if let last = plan.lastLanguage { caption(last) }
            }
            VStack(alignment: .leading, spacing: 4) {
                Stepper(speakers == 0 ? "People in the room: as many as it finds"
                                      : "People in the room: \(speakers)",
                        value: $speakers, in: 0...12)
                caption(plan.lastPeople)
            }

            Divider()

            VStack(alignment: .leading, spacing: 8) {
                Text("What changes").font(.headline)
                ForEach(changes, id: \.self) { line($0) }
                Text("What is kept").font(.headline).padding(.top, 4)
                line(RedoPlan.kept)
            }

            if !recordingIsThere {
                Label("The recording is no longer at \(job.sourcePath). Put it back there first.",
                      systemImage: "questionmark.folder")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                caption(busy ? "It starts when the recording that is running ends."
                             : "It takes up to about half the length of the recording.")
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Do it again") {
                    dismiss()
                    onStart(language, speakers)
                }
                .buttonStyle(.borderedProminent)
                .disabled(!recordingIsThere)
            }
        }
        .padding(24)
        .frame(width: 500)
    }

    private var changes: [String] {
        plan.changes(language: language, speakers: speakers,
                     documentChangedByHand: changedByHand, namesNotSaved: namesNotSaved)
    }

    private func line(_ text: String) -> some View {
        Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
    }

    private func caption(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// The seconds after a run ends and before its row leaves the queue.
struct FinishedPanel: View {
    let name: String

    var body: some View {
        VStack(spacing: 12) {
            ProgressView().controlSize(.small)
            Text("Done. Opening the transcript…").font(.callout)
            Text(name).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The pane for a recording processed in an earlier session.
struct JobPanel: View {
    let job: JobSummary
    let loading: Bool

    var body: some View {
        // In a scroll view for the same reason as ProgressPanel: the sentence
        // below has its height fixed to its contents.
        ScrollView {
            content
                .padding(28)
                .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(job.source).font(.title2).bold()
            HStack(spacing: 14) {
                if !job.recorded.isEmpty { Label(job.day, systemImage: "calendar") }
                if job.duration > 0 {
                    Label("\(Int(job.duration / 60)) min", systemImage: "clock")
                }
                Label(job.label, systemImage: "waveform")
            }
            .font(.callout).foregroundStyle(.secondary)

            if loading {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Reading this job…").foregroundStyle(.secondary)
                }
            } else if !job.isFinished {
                Text("This recording has been through part of the pipeline. Add it again "
                     + "to finish it: the stages already done are reused.")
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Button {
                NSWorkspace.shared.activateFileViewerSelecting(
                    [URL(fileURLWithPath: job.jobDir + "/output")])
            } label: {
                Label("Show the files", systemImage: "folder")
            }
            .disabled(!job.hasOutput)
        }
    }
}

/// What is happening, from wherever you are in the app.
///
/// Sits under the sidebar for the whole run, so the rest of the window is free
/// to be used. It says the stage in words, because a bar on its own tells you
/// something is moving and not what it is doing.
struct RunningStrip: View {
    @ObservedObject var live: RunState
    let name: String
    let remaining: Int
    let onShow: () -> Void
    let onStop: () -> Void

    var body: some View {
        VStack(spacing: 8) {
            Divider()
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(name).font(.callout).lineLimit(1)
                    Text(remaining > 0
                         ? "\(live.phase.rawValue.lowercased()), \(remaining) waiting"
                         : live.phase.rawValue)
                        .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer(minLength: 6)
                Button(role: .destructive, action: onStop) {
                    Image(systemName: "stop.fill")
                }
                .help("Stop, and put the queue back to waiting")
                .accessibilityLabel("Stop transcribing")
            }
            if let progress = live.progress {
                ProgressView(value: progress)
            } else {
                ProgressView().progressViewStyle(.linear)
            }
        }
        .padding(12)
        .background(.bar)
        .contentShape(Rectangle())
        .onTapGesture(perform: onShow)
        .help("Show the details of this run")
    }
}

struct ProgressPanel: View {
    @ObservedObject var live: RunState
    let current: String
    let remaining: Int
    /// Whether the waiting ones follow on their own. They do after "Transcribe
    /// all"; they do not after the Transcribe button on a single recording,
    /// and the panel used to promise "N more after this one" either way.
    let continues: Bool
    /// The recordings somebody put next, by name. They run and the queue stops.
    let asked: [String]
    let onStop: () -> Void

    private let order: [Phase] = [.preparing, .detecting, .transcribing,
                                  .aligning, .diarizing, .identifying, .exporting]

    var body: some View {
        // Inside a scroll view, like every other panel in the detail pane. A
        // text whose height is fixed to its contents, outside one, answers the
        // split view's narrow probes with the height it would need there, which
        // is thousands of points. The window's content was then laid out taller
        // than the window: the sidebar slid up out of sight, the strip under it
        // went with it, and this pane was blank for the whole run. It happened
        // on the Transcribe button of a single recording with others waiting,
        // the one start that shows the long sentence about them.
        ScrollView {
            content
                .padding(28)
                .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private var content: some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 4) {
                Text(live.phase.rawValue).font(.title2).bold()
                if !current.isEmpty {
                    Text(current).font(.callout).foregroundStyle(.secondary)
                }
                if let more = Queue.remainingText(remaining, continues: continues, asked: asked) {
                    Text(more)
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack(spacing: 14) {
                if let progress = live.progress {
                    ProgressView(value: progress).progressViewStyle(.linear)
                    Text("\(Int(progress * 100))%")
                        .font(.callout.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                // The whole point of this app is that nothing starts without being
                // asked. Something that runs for an hour and cannot be called off
                // is the same problem wearing the opposite hat.
                Button(role: .destructive) { onStop() } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .controlSize(.regular)
            }

            VStack(alignment: .leading, spacing: 9) {
                ForEach(order, id: \.self) { p in
                    let idx = order.firstIndex(of: p) ?? 0
                    let cur = order.firstIndex(of: live.phase) ?? 0
                    HStack(spacing: 10) {
                        Image(systemName: idx < cur ? "checkmark.circle.fill"
                              : idx == cur ? "circle.dotted" : "circle")
                            .foregroundStyle(idx < cur ? .green : idx == cur ? .primary : .secondary)
                        Text(p.rawValue)
                            .foregroundStyle(idx <= cur ? .primary : .secondary)
                    }
                }
            }

            // The last engine line, so a long stage still looks alive. Whisper prints a
            // percentage as it goes, and that is the only proof on screen that the
            // machine is busy rather than stuck.
            if !live.lastLine.isEmpty {
                Text(live.lastLine).font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .lineLimit(2).textSelection(.enabled)
            }
        }
    }
}
