import SwiftUI
import AVFoundation
import AppKit

/// The panel where you decide who is who.
///
/// The rule this panel follows: nobody writes a name without having heard the
/// voice first. That is why every row keeps the listen button right next to the
/// name field. If assigning a name costs less than checking it, people assign
/// without checking, and the wrong transcript leaves this window as if it
/// were a fact.
struct ResultPanel: View {
    @ObservedObject var engine: Engine
    let info: JobInfo
    @Binding var enrollOnSave: Bool
    /// Asks how to do this recording again. The number of people is found out to be
    /// wrong here, and the way back was to find the file and drop it in again.
    let onRedo: () -> Void
    /// Puts the recording back in the queue, for the voices it does not have.
    let onSeparate: () -> Void
    /// A run is on this recording now, from here or from a terminal.
    var beingDoneAgain = false

    @ObservedObject private var drafts = NameDrafts.shared
    /// Whether the recording is where the job says. Doing it again needs it there.
    @State private var recordingIsThere = true
    @StateObject private var sound = StretchPlayer()
    /// Why the voices cannot be played, when they cannot. The play button used to
    /// fail without a word.
    @State private var listenProblem: String?
    @State private var readingAlong = false
    /// What the last button under "The document" did, or why it did not.
    @State private var said: String?
    /// Saving would write over corrections made by hand: ask first.
    @State private var askingToOverwrite = false
    /// What the last press of Save has to say: why it sent nothing, or what the engine did
    /// not learn from it.
    @State private var aboutTheSave: [String] = []

    /// The names the transcript should show: the ones saved, and the voices the
    /// registry recognised for certain.
    private var knownNames: [String: String] {
        var out: [String: String] = [:]
        for (label, match) in info.state.matches ?? [:] {
            if let name = match.name, !name.isEmpty { out[label] = name }
        }
        for (label, name) in info.state.names ?? [:] where !name.isEmpty {
            out[label] = name
        }
        return out
    }

    /// No turn belongs to anybody. There is nothing to put a name on, whatever the reason.
    private var nobodyNamed: Bool { info.turns.allSatisfy { $0.speaker == nil } }

    /// There are words, the voices were looked for, and there was none.
    private var noneFound: Bool {
        info.state.voicesMissing == nil && nobodyNamed && !info.turns.isEmpty
            && separationFoundNobody(in: info.jobDir)
    }

    /// There are words, and the voices were not separated.
    private var voicesMissing: Bool {
        info.state.voicesMissing != nil || (nobodyNamed && !info.turns.isEmpty && !noneFound)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                header
                checkSection
                Divider()
                if beingDoneAgain && nobodyNamed {
                    beingDoneSection
                } else if noneFound {
                    noneFoundSection
                } else if voicesMissing {
                    voicesMissingSection(info.state.voicesMissing)
                } else if info.turns.isEmpty {
                    nobodySection
                } else {
                    speakerSection
                }
                // Out of the section with the fields, which a run outside this window can
                // take away at the moment of the save.
                ForEach(aboutTheSave, id: \.self) { line in
                    Label(line, systemImage: "info.circle")
                        .font(.callout)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                Divider()
                outputSection
                if !info.turns.isEmpty {
                    Divider()
                    previewSection
                }
            }
            .padding(28)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .onAppear {
            checkRecording()
            checkAudio()
        }
        // Put back in the Finder, then the window again.
        .onReceive(NotificationCenter.default.publisher(
            for: NSApplication.didBecomeActiveNotification)) { _ in
            checkRecording()
            checkAudio()
        }
        .onDisappear { sound.stop() }
        .sheet(isPresented: $readingAlong) {
            ReadAlongView(jobDir: info.jobDir, audio: info.audio, source: info.source,
                          names: knownNames)
                // Inside the smallest window (900 by 560): a sheet larger than its
                // window hangs over the edges of it.
                .frame(minWidth: 640, idealWidth: 860, minHeight: 380, idealHeight: 500)
        }
    }

    // MARK: - header

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(URL(fileURLWithPath: info.source).lastPathComponent)
                    .font(.title2).bold()
                Spacer()
                Button("Do it again…", action: onRedo)
                    .help("Transcribe this recording again, with another language or "
                          + "another number of people")
                Button {
                    // Or the two are heard one over the other.
                    sound.stop()
                    readingAlong = true
                } label: {
                    Label("Play and read", systemImage: "text.word.spacing")
                }
                .help("Listen with the transcript: the word being heard is lit up, "
                      + "and a click on any word plays from there")
            }
            HStack(spacing: 14) {
                Label(humanDuration(info.state.duration ?? 0), systemImage: "clock")
                Label(languageLabel, systemImage: "globe")
                Label(voicesMissing ? "voices not separated"
                        : counted(engine.speakers.count, "speaker", "speakers"),
                      systemImage: "person.2")
            }
            .font(.callout)
            .foregroundStyle(.secondary)
        }
    }

    private var languageLabel: String { info.state.language.map(languageName) ?? "?" }

    // MARK: - what to check

    /// What the document warns about, before anybody relies on it, each with the
    /// moments to hear. Nothing at all when there is nothing to check.
    @ViewBuilder
    private var checkSection: some View {
        let found = checks(for: info)
        if !found.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                ForEach(found) { check in
                    VStack(alignment: .leading, spacing: 6) {
                        Label(check.text, systemImage: "exclamationmark.triangle.fill")
                            .font(.callout)
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                        if !check.places.isEmpty {
                            // A grid and not a row: at the narrowest the pane gets, five
                            // of them do not fit on one line.
                            LazyVGrid(columns: [GridItem(.adaptive(minimum: 92), spacing: 8,
                                                         alignment: .leading)],
                                      alignment: .leading, spacing: 6) {
                                ForEach(check.places) { place in
                                    placeButton(check.kind, place)
                                }
                            }
                            .padding(.leading, 24)
                        }
                    }
                }
            }
        }
    }

    private func placeButton(_ kind: Check.Kind, _ place: Check.Place) -> some View {
        let id = "\(kind.rawValue)-\(place.start)"
        let isPlaying = sound.playing == id
        let clock = playerClock(place.start)
        return Button {
            // A second early, so the first word is not cut, and never past a minute.
            play(id, from: place.start - 1, to: min(place.end + 1, place.start + 60))
        } label: {
            Label(clock, systemImage: isPlaying ? "stop.fill" : "play.fill")
                .monospacedDigit()
        }
        .controlSize(.small)
        .help(listenProblem ?? (isPlaying ? "Stop" : "Listen from here"))
        .accessibilityLabel(isPlaying ? "Stop" : "Listen from \(clock)")
        .accessibilityHint(listenProblem ?? "")
    }

    // MARK: - speakers

    /// In place of the speakers when there are none to name, because they were never
    /// separated. The panel used to be a heading over an empty space and a button that
    /// could not be pressed. One button, because nothing has to be set up first.
    private func voicesMissingSection(_ why: String?) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("The voices were not separated").font(.headline)
            Text(voicesMissingText(why))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Put it back in the queue", action: onSeparate)
                .disabled(!recordingIsThere)
            if !recordingIsThere {
                Label("The recording is no longer at \(info.source). Put it back there, or "
                      + "connect its disk, to separate the voices.",
                      systemImage: "questionmark.folder")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    /// The same settings find nobody again, so what is offered is other settings.
    private var noneFoundSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("No voices to name").font(.headline)
            Text("The voices were looked for in this recording and none was found, so the document "
                 + "has the words and not who said them. If people do speak in it, do it again "
                 + "and say how many they are.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Do it again…", action: onRedo)
        }
    }

    /// The run takes the voices of the old document away before it has new ones. Without
    /// the button: the recording cannot be put in the queue while something is on it.
    private var beingDoneSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("No voices to name yet").font(.headline)
            Text("This recording is being done again now. What comes out of it is shown here when "
                 + "it ends.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// A document and nobody in it: nobody spoke, or a second run was stopped after it
    /// had taken the old voices away. The fields for the names would be an empty space.
    private var nobodySection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("No voices to name").font(.headline)
            Text("Either nobody speaks in this recording, or it was being done again and that run "
                 + "stopped before the end. Putting it back in the queue finishes it.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Put it back in the queue", action: onSeparate)
                .disabled(!recordingIsThere)
        }
    }

    private var speakerSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Who is speaking").font(.headline)

            if !recordingIsThere {
                Label(movedText, systemImage: "questionmark.folder")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            if !adrift.isEmpty {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Label(adriftText, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                    Button("Forget them") {
                        drafts.dropAdrift(in: info.jobDir, turns: info.turns)
                    }
                    .buttonStyle(.link)
                    .accessibilityLabel("Forget the names typed before this recording was done again")
                }
            }

            // Said above the voices, where the buttons that do nothing are.
            if let problem = listenProblem {
                Label(problem, systemImage: "speaker.slash")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            ForEach(engine.speakers) { s in
                SpeakerRow(
                    speaker: s,
                    name: Binding(
                        get: { typed[s.id] ?? s.name },
                        set: { drafts.keep($0, for: s, in: info.jobDir, turns: info.turns) }
                    ),
                    isPlaying: sound.playing == s.id,
                    listenProblem: listenProblem,
                    // The longest stretch of this voice.
                    onPlay: { play(s.id, from: s.previewStart, to: s.previewEnd) },
                    mayBeNobody: mayBeNobody(s, among: engine.speakers.count)
                )
            }

            Toggle("Learn these voices for the next recordings", isOn: $enrollOnSave)
                .font(.callout)
            Text("Saves a voice print tied to the name. The next time this person shows up in a "
                 + "recording, the name is filled in if the voice matches well enough.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Button {
                // Read now and not when the panel opened: the document may be open in
                // an editor beside this window.
                if Documents.changedByHand(document) { askingToOverwrite = true } else { save() }
            } label: {
                Label("Save the names and rewrite the files", systemImage: "checkmark.circle")
            }
            .controlSize(.large)
            .buttonStyle(.borderedProminent)
            .keyboardShortcut("s", modifiers: .command)
            .disabled(whyWait != nil)
            .accessibilityHint(whyWait ?? "")
            .confirmationDialog("The document was corrected by hand",
                                isPresented: $askingToOverwrite, titleVisibility: .visible) {
                Button("Save the names and write a new document", action: save)
                Button("Cancel", role: .cancel) { }
            } message: {
                Text("Saving the names writes the document again, without the corrections made "
                     + "in it. The corrected one is kept in the recording's folder, under "
                     + "\u{201C}earlier\u{201D}.")
            }
            if let whyWait {
                Text(whyWait)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - produced files

    private var outputSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("The document").font(.headline)

            if let document {
                HStack(spacing: 10) {
                    Button {
                        said = Documents.open(document)
                    } label: {
                        Label("Open the document", systemImage: "doc.text")
                    }
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: document)])
                    } label: {
                        Label("Show in Finder", systemImage: "folder")
                    }
                    Button(action: { copyText(of: document) }) {
                        Label("Copy the text", systemImage: "doc.on.clipboard")
                    }
                }
                Text(URL(fileURLWithPath: document).lastPathComponent)
                    .font(.caption).foregroundStyle(.secondary)
                if let said {
                    Text(said)
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            let others = info.outputs.filter { $0 != document }
            DisclosureGroup("Other formats (\(others.count))") {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(others, id: \.self) { p in
                        Button(URL(fileURLWithPath: p).lastPathComponent) {
                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)])
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                        .help("Show in Finder")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 4)
            }
            .font(.callout)
        }
    }

    // MARK: - preview

    private var previewSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Preview").font(.headline)
            ForEach(info.turns.prefix(12)) { t in
                let who = nameInUse(t.speaker) ?? Speaker.label(for: t.speaker ?? "?")
                (Text("\(who) ").bold().foregroundColor(.accentColor)
                 + Text("[\(timecode(t.start))] ").font(.caption).foregroundColor(.secondary)
                 + Text(t.text))
                    .font(.callout)
                    .textSelection(.enabled)
            }
            if info.turns.count > 12 {
                Text("…and \(counted(info.turns.count - 12, "more turn", "more turns"))")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - actions

    private var document: String? { Documents.main(in: info.outputs) }

    /// The clipboard is emptied only when there is something to put in it.
    private func copyText(of path: String) {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
            said = "The document could not be read, so nothing was copied."
            return
        }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        said = "Copied."
    }

    private var movedText: String {
        "The recording is no longer at \(info.source). It was moved, renamed, or its disk "
            + "is not connected. The names can be saved without it. To do it again, put it "
            + "back there."
    }

    private var adriftText: String {
        let names = adrift.joined(separator: ", ")
        return "Typed and never saved, before this recording was done again: \(names). The "
            + "voices may have changed places, so listen and type them again."
    }

    /// Typed for this recording and not in its document yet.
    private var typed: [String: String] { drafts.names(in: info.jobDir, turns: info.turns) }

    private var adrift: [String] { drafts.adrift(in: info.jobDir, turns: info.turns) }

    private var namesToSend: [String: String] {
        namesToSave(typed: typed, speakers: engine.speakers)
    }

    private var whyWait: String? {
        whyNamesWait(running: engine.isRunning, naming: engine.isNaming,
                     nothingToSave: namesToSend.isEmpty, typed: !typed.isEmpty)
    }

    /// The name on screen for a voice, typed or saved, or nil when it has none.
    private func nameInUse(_ label: String?) -> String? {
        guard let label else { return nil }
        let name = typed[label] ?? engine.speakers.first { $0.id == label }?.name ?? ""
        return name.isEmpty ? nil : name
    }

    @discardableResult
    private func checkRecording() -> Bool {
        let there = FileManager.default.fileExists(atPath: info.source)
        recordingIsThere = there
        return there
    }

    private func save() {
        guard whyWait == nil else { return }
        let jobDir = info.jobDir, source = info.source, turns = info.turns
        aboutTheSave = []
        guard let sent = engine.namesForSave(typed: typed, seen: info) else {
            aboutTheSave = [Self.changedOutside]
            // The list reads the folders again: a run that is still going on is followed
            // to its end, and the row shows the names there are now.
            NotificationCenter.default.post(name: .scribaRefresh, object: nil)
            return
        }
        // A recording that has moved is known by the folder of its job, and that is all a
        // name needs (cli.py, `_open_job`).
        let target = URL(fileURLWithPath: checkRecording() ? source : jobDir)
        engine.applyNames(file: target, mapping: sent, enroll: enrollOnSave) { outcome in
            if outcome == .finished {
                // Read at once, from the folder: the engine's own reading takes
                // seconds, and until then the fields would go back to the old names.
                // Not if another recording is open by now.
                if engine.showing == jobDir { engine.load(jobDir: jobDir, source: source) }
                drafts.saved(sent, in: jobDir, turns: turns)
                aboutTheSave = notLearned(in: engine.log, voices: Set(turns.compactMap(\.speaker)))
            }
            // The sidebar row carries the names. Without this it kept showing the
            // old ones, or none, for the rest of the session.
            NotificationCenter.default.post(name: .scribaRefresh, object: nil)
        }
    }

    static let changedOutside = "Nothing was saved. This recording was changed outside this "
        + "window, and what you see now is how it is. Listen to the voices again, then save."

    /// What the voices can be played from: the job's 16 kHz WAV, and the recording
    /// itself when `scriba jobs prune --audio` has deleted that to give the disk space
    /// back. They have the same timeline.
    private var audioFiles: [String] {
        [info.audio, info.source].filter { FileManager.default.fileExists(atPath: $0) }
    }

    private func checkAudio() {
        listenProblem = audioFiles.isEmpty ? Self.noAudio : nil
    }

    static let noAudio = "There is nothing to play here: the prepared audio was removed to save "
        + "space (scriba jobs prune --audio), and the recording is not where it was. Put it "
        + "back and listen before naming a voice."

    /// Plays a stretch, or stops it if it is the one playing.
    private func play(_ id: String, from start: Double, to end: Double) {
        checkAudio()
        guard listenProblem == nil else {
            sound.stop()
            return
        }
        if !sound.toggle(id, from: start, to: end, in: audioFiles) {
            listenProblem = "The audio of this recording could not be played, or it ends before "
                + "this moment. Listen to the original recording before naming a voice."
        }
    }
}

// MARK: - playing a stretch

/// Something that plays from a moment and stops. A file in the app; a test puts its
/// own here.
protocol StretchSound: AnyObject {
    /// False when there is nothing to hear from there.
    func play(from seconds: Double) -> Bool
    func stop()
}

final class FileSound: StretchSound {
    private let player: AVAudioPlayer

    init?(path: String) {
        guard let player = try? AVAudioPlayer(contentsOf: URL(fileURLWithPath: path)) else {
            return nil
        }
        self.player = player
    }

    func play(from seconds: Double) -> Bool {
        // Past its end a player starts from the beginning, which may be another voice.
        guard seconds < player.duration else { return false }
        player.currentTime = seconds
        return player.play()
    }

    func stop() { player.stop() }
}

/// Plays one stretch of a recording at a time, and says which one.
///
/// The end of a stretch used to be a timer nothing could cancel. Play, stop and play
/// again, and the first timer ended the second playback on screen only: the button
/// said "play" and the recording went on to its end, two hours if it was two hours.
@MainActor
final class StretchPlayer: ObservableObject {
    @Published private(set) var playing: String?

    private var sound: StretchSound?
    private var ending: Task<Void, Never>?
    private let shortest: Double
    private let open: (String) -> StretchSound?

    init(shortest: Double = 3, open: @escaping (String) -> StretchSound? = { FileSound(path: $0) }) {
        self.shortest = shortest
        self.open = open
    }

    /// Plays the stretch, or stops it if it is the one playing. The files are tried in
    /// order; false when none of them could be opened and played from there.
    func toggle(_ id: String, from start: Double, to end: Double, in files: [String]) -> Bool {
        let again = playing == id
        stop()
        if again { return true }
        for file in files {
            guard let sound = open(file), sound.play(from: max(0, start)) else { continue }
            self.sound = sound
            playing = id
            let length = max(end - start, shortest)
            ending = Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(length * 1_000_000_000))
                if !Task.isCancelled { self?.stop() }
            }
            return true
        }
        return false
    }

    func stop() {
        ending?.cancel()
        ending = nil
        sound?.stop()
        sound = nil
        if playing != nil { playing = nil }
    }
}

// MARK: - single row

struct SpeakerRow: View {
    let speaker: Speaker
    @Binding var name: String
    let isPlaying: Bool
    /// Why the button will not play, when it will not: it says so on hover and
    /// looks muted, instead of looking like every other play button.
    let listenProblem: String?
    let onPlay: () -> Void
    let mayBeNobody: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Button(action: onPlay) {
                    Image(systemName: listenProblem != nil ? "speaker.slash.circle"
                          : isPlaying ? "stop.circle.fill" : "play.circle.fill")
                        .font(.title2)
                }
                .buttonStyle(.plain)
                .help(listenProblem ?? "Listen to the longest stretch of speech from this voice")
                .accessibilityLabel(isPlaying ? "Stop \(Speaker.label(for: speaker.id))"
                                              : "Listen to \(Speaker.label(for: speaker.id))")
                .accessibilityHint(listenProblem ?? "")

                VStack(alignment: .leading, spacing: 2) {
                    Text(Speaker.label(for: speaker.id))
                        .font(.callout).bold()
                    Text("\(humanDuration(speaker.speechSeconds)) · "
                         + counted(speaker.turnCount, "turn", "turns"))
                        .font(.caption).foregroundStyle(.secondary)
                }
                .frame(width: 150, alignment: .leading)

                TextField("Name", text: $name)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 220)
                    .accessibilityLabel("Name of \(Speaker.label(for: speaker.id))")

                // Beside the name it is about, not beside one typed over it.
                if speaker.isConfirmedMatch && name == speaker.name {
                    Label("from the voice registry · \(String(format: "%.2f", speaker.score))",
                          systemImage: "sparkles")
                        .font(.caption)
                        .foregroundStyle(.purple)
                        .help(speaker.reason)
                } else if let proposta = speaker.pendingSuggestion {
                    // A suggestion, not a decision: the name lands in the field only
                    // if you click it, after you have listened.
                    Button("Maybe “\(proposta)”?") { name = proposta }
                        .buttonStyle(.link)
                        .font(.caption)
                        .help(speaker.reason)
                }
            }

            if !speaker.longestQuote.isEmpty {
                Text("“\(speaker.longestQuote.prefix(180))\(speaker.longestQuote.count > 180 ? "…" : "")”")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
                    .padding(.leading, 42)
            }
            // When diarization produces a voice with very little speech it is almost
            // always an artifact. The sounds are real, somebody in the room murmured
            // them; the extra speaker label is what has no referent. Saying so here
            // keeps that label from getting a name.
            if mayBeNobody {
                Label("Very little speech. This may be backchannel sounds from someone else rather than a person of its own. Listen again before giving it a name.",
                      systemImage: "questionmark.circle")
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .padding(.leading, 42)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.06)))
    }
}
