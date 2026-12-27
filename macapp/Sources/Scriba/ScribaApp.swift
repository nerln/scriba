import SwiftUI

/// The entry point picks between the window and the one command-line check.
///
/// SwiftUI's App protocol supplies its own `main`, so intercepting the arguments
/// means owning the entry point and calling it. The check has to live in this
/// binary rather than a tool of its own: it drives LiveTranscriber, and a second
/// executable target cannot depend on an executable target.
@main
struct Entry {
    static func main() {
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--live-check"), i + 1 < args.count {
            var language = "en"
            if let l = args.firstIndex(of: "--lang"), l + 1 < args.count {
                language = args[l + 1]
            }
            LiveCheck.run(path: args[i + 1], language: language)
        }
        ScribaApp.main()
    }
}

struct ScribaApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        // The delegate hears the Dock icon being clicked and has to open the window
        // then, and only the App can read the action that does it. Handed over on
        // every evaluation, so it is there before anything can ask.
        let _ = { delegate.showWindow = { openWindow(id: "main") } }()

        // One window, not a group of them. A WindowGroup made a new window on
        // demand and had no way to bring a closed one back: once it was closed,
        // nothing in the menus opened another (the command for it is removed
        // below) and neither did a click on the Dock icon, while the run it had
        // been showing carried on. A Window is the one window, which macOS can
        // reopen, and a second one cannot exist.
        Window("Scriba", id: "main") {
            ContentView(model: delegate.model)
        }
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) { }
            // Where somebody looks for a window that is not there. The system lists
            // a window that is open, not one that was closed.
            CommandGroup(after: .windowList) {
                Button("Show Scriba") { openWindow(id: "main") }
            }
            CommandGroup(after: .toolbar) {
                Button("Refresh the list") {
                    NotificationCenter.default.post(name: .scribaRefresh, object: nil)
                }
                .keyboardShortcut("r", modifiers: .command)
            }
            // The two things this app does, on the keys a Mac application puts
            // them on. Reaching for the mouse to start something that then runs
            // for an hour is the wrong shape.
            CommandMenu("Transcribe") {
                RecordMenuItem(model: delegate.model, recorder: delegate.model.recorder) {
                    openWindow(id: "main")
                }
                Divider()
                // The same words as the button at the bottom of the sidebar. It
                // was "Start the queue" here and "Transcribe" in the window, and
                // the two did different things with nothing saying which.
                Button("Transcribe all") {
                    NotificationCenter.default.post(name: .scribaStart, object: nil)
                }
                .keyboardShortcut("t", modifiers: .command)
                Button("Stop transcribing") {
                    NotificationCenter.default.post(name: .scribaStop, object: nil)
                }
                .keyboardShortcut(".", modifiers: .command)
            }
            RecordingCommands()
            if WindowShot.isEnabled {
                CommandGroup(after: .saveItem) {
                    Button("Dress the window for a picture") { WindowShot.dress() }
                    Button("Save a burst of pictures") { WindowShot.burst() }
                    Button("Save window as PNG") { WindowShot.save() }
                        .keyboardShortcut("p", modifiers: [.command, .option])
                }
            }
        }

        Settings {
            SettingsView()
        }
    }
}

/// Record, or Stop, whichever the title says. A view of its own because it has to
/// be drawn again when the recording starts and ends, and the commands are not.
///
/// It talks to the model and not to the window: with the window closed there was
/// nobody to hear it, or a recording started with nothing on screen to show it.
struct RecordMenuItem: View {
    let model: AppModel
    @ObservedObject var recorder: Recorder
    let showWindow: () -> Void

    var body: some View {
        Button(recorder.isRecording ? "Stop recording" : "Record a conversation") {
            if recorder.isRecording {
                if model.accepts(.stop) { model.closeRecording() }
            } else if model.accepts(.start) {
                showWindow()
                Task { await model.startRecording() }
            }
        }
        // Shift is not decoration: command-R is Refresh, and starting a recording by
        // accident while reaching for it would be worse than the other way round.
        .keyboardShortcut("r", modifiers: [.command, .shift])
        .disabled(recorder.isStarting)
    }
}

extension Notification.Name {
    /// Posted by the menu commands. The window listens; the menu items do not need
    /// to know anything about the queue.
    static let scribaRefresh = Notification.Name("dev.nerelli.scriba.refresh")
    static let scribaStart = Notification.Name("dev.nerelli.scriba.start")
    static let scribaStop = Notification.Name("dev.nerelli.scriba.stop")
}

/// Owns what has to outlive the window, and sees the app out.
///
/// The delegate is made once when the app starts and kept until it quits, which
/// is what the model needs: closing the window must not take the queue, the
/// engine or the recorder with it. Quitting has to take the engine with it, and
/// close a recording that is in progress.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = AppModel()

    /// Opens the window (or brings it forward). Set by the App, which is the one
    /// that can read the action from the environment.
    var showWindow: (() -> Void)?

    /// A click on the Dock icon, or `open` on a running app, with no window on
    /// screen. The window scene does not come back by itself after it was closed:
    /// the system sends this and nothing else reopens it.
    func applicationShouldHandleReopen(_ sender: NSApplication,
                                       hasVisibleWindows flag: Bool) -> Bool {
        if !flag { showWindow?() }
        return true
    }

    /// Closing the window is not quitting. An app whose only scene is a single
    /// `Window` quits when that window closes unless it says otherwise, and the
    /// first build with one stopped a transcription halfway the moment its
    /// window was closed, which is the one thing the README promises it will not.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    /// The recording is closed and queued before the answer, here and now. The quit
    /// used to answer later, because the stop waited for the live text, and after
    /// eight seconds it left whatever had happened to the file. Nothing in the stop
    /// waits any more: only a save of names is answered for later.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if model.recorder.isRecording {
            model.closeRecording()
            // The row that says where the recording is was written a moment ago,
            // and the process is about to end.
            UserDefaults.standard.synchronize()
        }
        model.engine.terminateChild()
        // Names being saved are waited for. The engine needs a few seconds only to
        // start, and a quit pressed right after Save used to kill it before it had
        // written anything: what had been typed was gone, and nothing said so.
        guard model.engine.isNaming else { return .terminateNow }
        quits += 1
        let quit = quits
        Task {
            // A save that was refused keeps the app open: the names are still in
            // their fields, under an alert with the reason.
            let saved = await model.engine.namesSaved()
            answerQuit(quit, leave: saved)
        }
        // An engine that never finishes must not keep the app from quitting.
        Task {
            try? await Task.sleep(nanoseconds: 20_000_000_000)
            answerQuit(quit, leave: true)
        }
        return .terminateLater
    }

    /// Which quit is being answered: one can be called off, and what it left
    /// waiting must not answer the next.
    private var quits = 0
    private var answered = 0

    private func answerQuit(_ quit: Int, leave: Bool) {
        guard quit == quits, answered < quit else { return }
        answered = quit
        NSApp.reply(toApplicationShouldTerminate: leave)
    }

    func applicationWillTerminate(_ notification: Notification) {
        model.engine.terminateChild()
        model.letTheMacSleep()
    }
}

struct SettingsView: View {
    @State private var python = Engine.pythonPath
    @State private var engine = Engine.enginePath
    @AppStorage("liveTextEnabled") private var liveText = false
    @AppStorage(Engine.studioVoiceKey) private var studioVoice = false
    @AppStorage(Engine.studioVoiceIntensityKey) private var studioVoiceIntensity = 0.5
    @AppStorage(Engine.layerMixKey) private var layerMix = 0.5
    @State private var oldToken: OldToken = .absent

    /// The token saved here when separating the voices took one. It is no longer read,
    /// and a secret with no use is worth offering to remove.
    enum OldToken: Equatable {
        case absent, stored, removing
        /// The Keychain would not remove it.
        case stuck(String)
    }

    private var engineFolderState: String {
        var isDir: ObjCBool = false
        let there = FileManager.default.fileExists(atPath: engine, isDirectory: &isDir)
        if !there || !isDir.boolValue {
            return "No folder there. Leave it as it is if you installed scriba with "
                 + "pip: this only matters when you are running it from a clone."
        }
        return Engine.holdsPackage(engine)
            ? "Found." : "Folder found, but no scriba package inside it."
    }

    var body: some View {
        Form {
            Section("Engine") {
                TextField("Python interpreter", text: $python)
                    // Kept once it is there, or on Return. Kept at every letter, a
                    // recording that ended while somebody was typing started the next
                    // with half a path, and the whole batch failed in a second.
                    .onChange(of: python) { _, v in
                        if Engine.isInterpreter(v) { Engine.pythonPath = v }
                    }
                    .onSubmit { Engine.pythonPath = python }
                Text(Engine.isInterpreter(python)
                     ? "Found."
                     : "Not found. It has to be the python from the conda environment where whisperx is installed.")
                    .font(.caption)
                    .foregroundStyle(Engine.isInterpreter(python) ? Color.secondary : Color.red)

                TextField("scriba package folder", text: $engine)
                    .onChange(of: engine) { _, v in
                        if Engine.holdsPackage(v) { Engine.enginePath = v }
                    }
                    .onSubmit { Engine.enginePath = engine }
                // This one is the process working directory, so a wrong value
                // fails before Python is reached and the error blames the
                // interpreter. It used to be the field without validation, which
                // is the wrong way round.
                Text(engineFolderState)
                    .font(.caption)
                    .foregroundStyle(Engine.isEngineFolderUsable ? Color.secondary : Color.red)
            }
            Section("Recording") {
                Toggle("Show the words while recording", isOn: $liveText)
                Text("A preview from the speech model built into macOS 26, about a "
                     + "second behind the speaker and with its own punctuation. It is "
                     + "not kept: the document is still produced afterwards by "
                     + "whisper, which makes fewer mistakes. Set this before you "
                     + "start; it cannot be changed mid-recording.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Section("Recordings from an iPhone") {
                Toggle("Studio Voice on Spatial Audio recordings", isOn: $studioVoice)
                Slider(value: $studioVoiceIntensity, in: 0...1) { Text("Intensity") }
                    .disabled(!studioVoice)
                Text("An iPhone that records Spatial Audio keeps the room in a track of "
                     + "its own. Studio Voice pushes it and its echo down and keeps the "
                     + "voices near the phone, as Voice Memos does when it plays them, "
                     + "and the transcript is made from that. Worth it where the room "
                     + "drowns the voices; on a clear recording it loses short replies. "
                     + "Needs macOS 26; other recordings are read as they are.")
                    .font(.caption).foregroundStyle(.secondary)
                Slider(value: $layerMix, in: 0...1) {
                    Text("Layer Mix")
                } minimumValueLabel: {
                    Text("First")
                } maximumValueLabel: {
                    Text("Second")
                }
                Text("A layered recording holds two takes, the second made over the "
                     + "first. Both are transcribed, weighed as this says.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            // Nothing at all for whoever never had one: there is nothing to set up.
            if oldToken != .absent {
                Section("Hugging Face token") {
                    Button("Remove it from the Keychain", action: removeToken)
                        .disabled(oldToken == .removing)
                    if case .stuck(let why) = oldToken {
                        Text(why).font(.caption).foregroundStyle(.red)
                    } else {
                        Text("Scriba no longer needs the token saved here: the model that "
                             + "separates the voices comes with it. Keep the token only if "
                             + "you use another model from a terminal, with "
                             + "SCRIBA_DIARIZATION_MODEL.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520, height: 640)
        .onAppear { oldToken = Keychain.hasToken() ? .stored : .absent }
    }

    /// The section goes away only when the Keychain no longer has a token, whatever the
    /// tool answered. It is waited for off the main thread: if the Keychain ever asks the
    /// person something, the window stays alive meanwhile.
    private func removeToken() {
        guard oldToken != .removing else { return }
        oldToken = .removing
        Task {
            let why = await Keychain.inBackground { Keychain.forget() }
            oldToken = why.map { .stuck($0) } ?? .absent
        }
    }
}
