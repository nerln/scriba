import AVFoundation
import Combine
import Foundation
import os
import SwiftUI

/// Recording a conversation straight into scriba.
///
/// Until now the path from a conversation to a document went through the phone,
/// Voice Memos, an export to the Desktop and a drag into this window. The audio
/// this produces is an ordinary file in an ordinary folder, and once it is
/// stopped it goes through the same pipeline as anything dropped in: whisper,
/// alignment, pyannote, the voice registry. Nothing here shortcuts that.
///
/// Three objects rather than one, and the split is not cosmetic. `Recorder`
/// changes state a handful of times per session. `LiveMeter` changes about ten
/// times a second, and `LiveText` changes whenever the speech model has another
/// guess. SwiftUI redraws every view observing an object that changed, so
/// putting the level meter on the same object as everything else would redraw
/// the whole window ten times a second. Engine.swift carries a comment about
/// this exact mistake having been made once already.

// MARK: - level and elapsed time

/// The two numbers that move constantly while recording.
@MainActor final class LiveMeter: ObservableObject {
    @Published private(set) var peak: Float = 0
    @Published private(set) var seconds: Double = 0

    /// Written from the audio thread's callback, so it is coalesced: the tap
    /// fires about every 100 ms and the eye cannot read faster than that anyway.
    ///
    /// Counted from when the Mac was started and not from the clock on the wall:
    /// that one can be set back, and the meter then stood still for as long as it
    /// had been set back, over a recording that was going on.
    private var lastPublish = -Double.infinity

    func update(peak: Float, seconds: Double) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastPublish >= 0.1 else { return }
        lastPublish = now
        self.peak = peak
        self.seconds = seconds
    }

    /// Nothing is arriving. The last level stayed on screen, green if somebody had
    /// been talking, for as long as nobody pressed Stop.
    func fallSilent() { if peak != 0 { peak = 0 } }

    func reset() {
        peak = 0
        seconds = 0
        lastPublish = -Double.infinity
    }
}

/// What the live speech model thinks it has heard so far.
///
/// `settled` is what it has committed to; `guess` is the hypothesis for the
/// words being spoken right now, which it will revise. They are kept apart
/// because the interface shows them differently, and because a reader deserves
/// to know which half is still moving.
@MainActor final class LiveText: ObservableObject {
    @Published private(set) var settled: String = ""
    @Published private(set) var guess: String = ""
    @Published private(set) var unavailable: String?
    /// The speech model is still getting ready, which the first time includes
    /// downloading it. The recording does not wait for it.
    @Published private(set) var preparing = false

    private var lastGuessPublish = -Double.infinity

    func commit(_ text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        settled = settled.isEmpty ? clean : settled + " " + clean
        guess = ""
        lastGuessPublish = -Double.infinity
    }

    func hypothesise(_ text: String) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastGuessPublish >= 0.1 else { return }
        lastGuessPublish = now
        guess = text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func note(unavailable reason: String?) {
        unavailable = reason
        preparing = false
    }

    func note(preparing now: Bool) { preparing = now }

    func reset() {
        preparing = false
        settled = ""
        guess = ""
        unavailable = nil
        lastGuessPublish = -Double.infinity
    }
}

// MARK: - the engine, and what the tap does

/// The audio engine, as far as the recorder needs it.
///
/// A seam, and only a seam: the real one is `SystemEngine` and the recorder uses
/// nothing else in production. It exists so that a change of input (AirPods
/// connecting, a USB microphone pulled out) can be played to the recorder in a
/// test, where nobody is there to plug anything in.
protocol RecordingEngine: AnyObject {
    /// What the input produces right now, or nil when there is no usable input:
    /// a sample rate or a channel count of zero is how the system says nothing is
    /// connected.
    var inputFormat: AVAudioFormat? { get }
    /// `format` is what the input produces, as read just before.
    func installTap(format: AVAudioFormat, block: @escaping AVAudioNodeTapBlock)
    func removeTap()
    func start() throws
    func stop()
    /// Called, on the main thread, when the system changes the input under a
    /// running engine. The engine has stopped by then and stays stopped until it
    /// is started again.
    var onConfigurationChange: (() -> Void)? { get set }
    /// What the microphone in use is called, for the person to read. Asked away
    /// from the main thread: the first time it can take a moment.
    var inputName: String? { get }
}

final class SystemEngine: RecordingEngine, @unchecked Sendable {
    let engine = AVAudioEngine()
    private var observer: NSObjectProtocol?
    var onConfigurationChange: (() -> Void)?

    init() {
        // On the main thread, so the handler is read and written from one place, and
        // without making the thread that says it wait: that is one of the engine's
        // own, and the main thread may be waiting for the engine to stop.
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in
            DispatchQueue.main.async { self?.onConfigurationChange?() }
        }
    }

    deinit {
        if let observer { NotificationCenter.default.removeObserver(observer) }
    }

    /// The engine records from the input the system is set to, so the system is who
    /// knows its name.
    var inputName: String? { AVCaptureDevice.default(for: .audio)?.localizedName }

    var inputFormat: AVAudioFormat? {
        let format = engine.inputNode.outputFormat(forBus: 0)
        return format.sampleRate > 0 && format.channelCount > 0 ? format : nil
    }

    func installTap(format: AVAudioFormat, block: @escaping AVAudioNodeTapBlock) {
        engine.inputNode.installTap(onBus: 0, bufferSize: 4800, format: format, block: block)
    }

    func removeTap() { engine.inputNode.removeTap(onBus: 0) }
    func start() throws { try engine.start() }
    func stop() { engine.stop() }
}

/// What happens to each buffer the microphone hands over, and the one thing that
/// has to change when the microphone does.
///
/// The tap used to capture the converter, the file and the live transcriber, so
/// there was nothing to change: when an input appeared or went away the engine
/// stopped, the tap stopped being called, and the recording went on, clock and
/// all, with nothing written. A new input means a new converter and a new tap on
/// the new format. It does not mean a new file: the file keeps the format it was
/// opened with, so one recording is one file whatever the microphone did.
///
/// The one thing that makes a second file is a disk that stops taking the first.
/// The rest of the buffer in hand goes to the new one, so nothing is lost in
/// between, and it happens here and not on the main thread for the same reason.
final class RecordingTap: @unchecked Sendable {
    /// Something happened to the file.
    enum Trouble {
        /// The recording goes on in another folder.
        case moved(to: URL, why: Error)
        /// There was nowhere to go on. What was recorded is closed.
        case stopped
    }

    /// What a session left behind.
    struct End {
        /// The file it ended in, closed.
        let last: WavFile
        /// The ones it had to leave before that, closed, oldest first.
        let earlier: [WavFile]
        let loudest: Float
        /// Seconds of silence it ended with.
        let quiet: Double
        /// Why it could not go on, if that is how it ended.
        let failure: Error?

        var frames: Int64 { earlier.reduce(last.frames) { $0 + $1.frames } }
    }

    /// How many times one recording may move. Two folders that both refuse would
    /// otherwise send it back and forth for ever.
    static let mostMoves = 3

    let fileFormat: AVAudioFormat
    private let elsewhere: (_ left: URL, _ part: Int) -> WavFile?
    private let onTrouble: (Trouble) -> Void
    private let onLevel: (Float, Double) -> Void

    /// What the audio thread reads for every buffer and the main thread changes
    /// when the input does. Behind a lock held for the length of a copy, never
    /// across the conversion or the write: the audio thread must not wait for the
    /// main actor, and `removeTap` does not promise that no buffer is still on its
    /// way when it returns.
    private struct Parts {
        var file: WavFile
        var earlier: [WavFile] = []
        /// False once the recording is over, stopped or failed: from then on
        /// nothing is written, and a file that refuses is one that was closed.
        var open = true
        /// Set when the file has to be left although it still takes sound.
        var leave: Error?
        var failure: Error?
        var converter: AVAudioConverter
        var inputFormat: AVAudioFormat
        var live: LiveTranscribing?
        /// The loudest thing heard so far. Kept here and not on the main actor: it
        /// went there one task for each buffer, and a stop can be over before the
        /// last of them arrives and call a good recording silent.
        var loudest: Float = 0
        /// Seconds of silence since the last sound.
        var quiet: Double = 0
    }
    private let parts: OSAllocatedUnfairLock<Parts>

    init(file: WavFile, fileFormat: AVAudioFormat, converter: AVAudioConverter,
         inputFormat: AVAudioFormat, live: LiveTranscribing?,
         elsewhere: @escaping (_ left: URL, _ part: Int) -> WavFile? = { _, _ in nil },
         onTrouble: @escaping (Trouble) -> Void = { _ in },
         onLevel: @escaping (Float, Double) -> Void) {
        self.fileFormat = fileFormat
        self.elsewhere = elsewhere
        self.onTrouble = onTrouble
        self.onLevel = onLevel
        parts = OSAllocatedUnfairLock(uncheckedState: Parts(
            file: file, converter: converter, inputFormat: inputFormat, live: live))
    }

    var live: LiveTranscribing? {
        get { parts.withLockUnchecked { $0.live } }
        set { parts.withLockUnchecked { $0.live = newValue } }
    }

    /// What the microphone gives right now.
    var inputFormat: AVAudioFormat { parts.withLockUnchecked { $0.inputFormat } }

    /// Frames written so far, in every file of this recording.
    var length: Int64 {
        let now = parts.withLockUnchecked { $0 }
        return now.earlier.reduce(now.file.frames) { $0 + $1.frames }
    }

    /// The loudest thing so far, and how long it has been silent.
    var heard: (loudest: Float, quiet: Double) {
        let now = parts.withLockUnchecked { $0 }
        return (now.loudest, now.quiet)
    }

    /// The files it has had to leave, closed.
    var earlier: [WavFile] { parts.withLockUnchecked { $0.earlier } }

    /// Where it is writing now.
    var folder: URL { parts.withLockUnchecked { $0.file.url }.deletingLastPathComponent() }

    /// Leave `folder` from the next buffer: go on somewhere else, or stop there
    /// with the file closed if there is nowhere. For a disk that is about to be
    /// full: waiting for the write that fails leaves no room to finish anything.
    func leave(_ folder: URL, because why: Error) {
        parts.withLockUnchecked {
            // It may have moved since somebody looked at that disk.
            if $0.file.url.deletingLastPathComponent().path == folder.path { $0.leave = why }
        }
    }

    /// Runs on the audio thread. Nothing here may wait for the main actor or
    /// allocate unpredictably; the one lock is held on both sides only for a copy.
    func handle(_ buffer: AVAudioPCMBuffer) {
        let now = parts.withLockUnchecked { $0 }
        guard now.open else { return }
        // A converter is built for one input format, and a buffer of another does
        // not raise: it traps in the audio layer and takes the app down with the
        // recording still open. After a change of input a buffer can only arrive
        // in the old format by a race, and one dropped buffer is the better end.
        guard buffer.format.sampleRate == now.inputFormat.sampleRate,
              buffer.format.channelCount == now.inputFormat.channelCount else { return }
        // From here on there is one channel with everybody in it. The level is read
        // from that and not from the microphone, so the meter shows what the file
        // gets.
        guard let mono = Recorder.mixdown(buffer) else { return }
        let loudest = Recorder.peak(mono)
        if let converted = Recorder.convert(mono, with: now.converter, to: fileFormat) {
            write(converted, to: now.file, leaving: now.leave)
        }
        let seconds = Double(buffer.frameLength) / buffer.format.sampleRate
        parts.withLockUnchecked {
            $0.loudest = max($0.loudest, loudest)
            $0.quiet = loudest < Recorder.silence ? $0.quiet + seconds : 0
        }
        now.live?.feed(mono)
        onLevel(loudest, Double(length) / fileFormat.sampleRate)
    }

    /// Every sample of `audio`, into `file` or into the ones that follow it. A
    /// write that failed used to be dropped here without a word, for as long as
    /// the disk stayed full.
    private func write(_ audio: AVAudioPCMBuffer, to file: WavFile, leaving: Error?) {
        guard let samples = audio.int16ChannelData else { return }
        var rest = UnsafeRawBufferPointer(start: samples[0],
                                          count: Int(audio.frameLength) * WavFile.bytesPerFrame)
        var file = file
        if let leaving {
            guard let next = move(from: file, because: leaving) else { return }
            file = next
        }
        while let refusal = file.append(rest) {
            guard let next = move(from: file, because: RecorderError.disk(refusal.code))
            else { return }
            rest = UnsafeRawBufferPointer(rebasing: rest.dropFirst(refusal.taken))
            file = next
        }
    }

    /// Close `old` and go on in a new file. Nil when there is none to go on in, or
    /// when the recording was stopped in the meantime.
    private func move(from old: WavFile, because why: Error) -> WavFile? {
        let moves = parts.withLockUnchecked { $0.open && $0.file === old ? $0.earlier.count : -1 }
        guard moves >= 0 else { return nil }
        // Opening a file can take a moment, so not under the lock.
        let next = moves < Self.mostMoves ? elsewhere(old.url, moves + 2) : nil
        old.close()
        let wanted = parts.withLockUnchecked { now -> Bool in
            guard now.open, now.file === old else { return false }
            now.leave = nil
            if let next {
                now.earlier.append(old)
                now.file = next
            } else {
                now.open = false
                now.failure = why
            }
            return true
        }
        guard wanted else {
            next?.closeAndDropIfEmpty()
            return nil
        }
        if let next {
            onTrouble(.moved(to: next.url, why: why))
        } else {
            onTrouble(.stopped)
        }
        return next
    }

    /// Convert from `format` from now on. False if the new input cannot be
    /// converted to what the file holds.
    func retarget(to format: AVAudioFormat) -> Bool {
        guard let mono = Recorder.mono(format),
              let next = Recorder.makeConverter(from: mono, to: fileFormat) else { return false }
        parts.withLockUnchecked {
            $0.converter = next
            $0.inputFormat = format
        }
        return true
    }

    /// Take nothing more and close the file, which waits for a write that is under
    /// way and for nothing else. Says what was recorded and where.
    func close() -> End {
        let last = parts.withLockUnchecked { now -> Parts in
            now.open = false
            now.live = nil
            return now
        }
        last.file.close()
        return End(last: last.file, earlier: last.earlier, loudest: last.loudest,
                   quiet: last.quiet, failure: last.failure)
    }
}

// MARK: - the recorder

@MainActor final class Recorder: ObservableObject {
    enum State: Equatable { case idle, recording, failed(String) }

    @Published private(set) var state: State = .idle
    /// Record was pressed and the microphone is not open yet: macOS may be asking
    /// for the permission, or the device waking up.
    @Published private(set) var isStarting = false
    /// Where the finished recording ended up, for the caller to hand to the engine.
    @Published private(set) var finished: URL?
    /// What there is to know about the recording that just ended: that it came out
    /// silent, that it stopped by itself. It goes with its row in the queue.
    @Published var warning: String?
    /// Something wrong while the recording is still going on, and nil again when
    /// it is right again.
    @Published private(set) var alarm: Alarm?
    /// What happened to this recording so far, in sentences, oldest first.
    @Published private(set) var notes: [String] = []
    /// The microphone it is recording from.
    @Published private(set) var inputName: String?
    /// The folder the file is in, which is not always the usual one. Nil before the first
    /// recording.
    @Published private(set) var writingTo: URL?

    /// Said while there is still time to do something about it.
    enum Alarm: Equatable {
        /// There is no microphone to open.
        case microphoneGone
        /// The microphone is open and nothing comes out of it.
        case nothingArriving
        case lowSpace(minutes: Int)
        /// Sound arrives and there is nothing in it.
        case onlySilence

        /// For the window.
        var text: String {
            switch self {
            case .microphoneGone:
                return "The microphone is gone, so nothing is being recorded. Plug it back in, "
                     + "or choose another in System Settings > Sound: the recording goes on by "
                     + "itself. If none comes back within a minute it stops, and what there is "
                     + "is kept."
            case .nothingArriving:
                return "Nothing is coming from the microphone, so nothing is being recorded. "
                     + "Scriba is opening it again. Check that it is connected."
            case .onlySilence:
                return "Scriba hears only silence. Check that the microphone is not muted, and "
                     + "that it is the one chosen in System Settings > Sound."
            case .lowSpace(let minutes):
                return "The disk is almost full: there is room for about \(minutes) min more of "
                     + "recording. Free some space now, and the recording goes on."
            }
        }

        /// For a notification, which is drawn on the lock screen: fixed words, and
        /// nothing from the recording or the Mac in them.
        var notice: String {
            switch self {
            case .microphoneGone: return "The microphone is gone: nothing is being recorded."
            case .nothingArriving: return "Nothing is coming from the microphone."
            case .lowSpace: return "The recording is running out of disk space."
            case .onlySilence: return "The recording hears only silence. Is the microphone muted?"
            }
        }
    }

    let meter = LiveMeter()
    let live = LiveText()

    /// Whether to show live text while recording. Off by default: it is a preview,
    /// it costs a language decision up front, and the document does not come from it.
    @AppStorage("liveTextEnabled") var liveTextEnabled = false

    /// It used to be under the home folder whatever `SCRIBA_HOME` said: somebody
    /// who had moved scriba to a large disk had the recordings on the small one.
    nonisolated static let folder = ScribaHome.folder.appendingPathComponent("recordings")

    /// The recording ended by itself: the microphone it was using went away and
    /// could not be started again on another. Carries the file, closed, or nil
    /// when there was too little to keep. `warning` says why. The model queues
    /// the file as it would after a Stop; nobody pressed anything, so nobody else
    /// is going to.
    let stoppedItself = PassthroughSubject<URL?, Never>()

    /// A file this recording had to leave while it goes on in another, closed.
    /// The model queues it straight away: whatever happens to the rest, this part
    /// is safe and in the list.
    let partClosed = PassthroughSubject<URL, Never>()

    /// The recording goes on, from another microphone.
    let microphoneChanged = PassthroughSubject<Void, Never>()

    private var engine: RecordingEngine?
    private var tap: RecordingTap?
    private var watcher: Task<Void, Never>?
    /// The parts `partClosed` has already been sent for.
    private var told: Set<URL> = []
    private var transcriber: LiveTranscribing?
    private var joining: Task<Void, Never>?
    /// Whether the live text is hearing the microphone.
    var hasLiveText: Bool { transcriber != nil }
    private var followingInput = false
    /// How long the recording was when it was last looked at, and how many looks
    /// in a row have found it no longer than that.
    private var lastLength: Int64 = 0
    private var stalls = 0
    /// A clock that goes on while the Mac sleeps, which is time that goes missing
    /// from a recording without anybody noticing.
    private var startedAt = ContinuousClock.now

    /// How often the engine is started again after the input changed, and how
    /// long to wait between tries. A minute in all: the time it takes to put back
    /// a cable that was knocked out. It was three tries in less than a second,
    /// and the recording was over before anybody had looked up. These are not
    /// settings.
    var restartAttempts = 120
    var restartPause: Double = 0.5
    /// How often a running recording is looked at, in seconds. Not a setting.
    var watchPause: Double = 2
    /// Seconds that can be missing from a recording before it is said: opening the
    /// microphone and a change of input always cost a few. Not a setting.
    var gapAllowed: Double = 10

    /// Recordings that were still open when the app was last alive: it crashed, or
    /// was killed, while they were being made.
    let leftOpen: [URL]
    /// Every folder a recording can be in.
    var everyFolder: [URL] { [folders.usual] + folders.spares }

    /// Where the recording goes, where the live text switch is kept, the engine
    /// that records it, whether the microphone may be used, and how live text is
    /// made. The defaults are the real ones; a test puts others in so that a
    /// change of input can be played without a microphone, a permission dialog
    /// or a speech model.
    private let defaults: UserDefaults
    private let folders: RecordingFolders
    private let makeEngine: () -> RecordingEngine
    private let microphoneAllowed: () async -> Bool
    private let makeLive: (String, AVAudioFormat) async throws -> LiveTranscribing

    init(directory: URL = Recorder.folder,
         defaults: UserDefaults = .standard,
         makeEngine: @escaping () -> RecordingEngine = { SystemEngine() },
         microphoneAllowed: @escaping () async -> Bool = { await Recorder.microphoneGranted() },
         makeLive: @escaping (String, AVAudioFormat) async throws -> LiveTranscribing
             = Recorder.systemLive,
         spares: [URL] = RecordingFolders.usualSpares,
         freeSpace: @escaping @Sendable (URL) -> Int64? = { RecordingFolders.freeOnDisk($0) },
         openFile: @escaping @Sendable (URL) throws -> WavFile
             = { try WavFile(url: $0, sampleRate: Recorder.sampleRate) }) {
        _liveTextEnabled = AppStorage(wrappedValue: false, "liveTextEnabled", store: defaults)
        self.defaults = defaults
        leftOpen = (defaults.stringArray(forKey: Orphans.openKey) ?? [])
            .map { URL(fileURLWithPath: $0) }
        folders = RecordingFolders(usual: directory, spares: spares,
                                   free: freeSpace, open: openFile)
        self.makeEngine = makeEngine
        self.microphoneAllowed = microphoneAllowed
        self.makeLive = makeLive
    }

    /// The speech model built into macOS 26, or the reason there is none.
    nonisolated static func systemLive(language: String,
                                       format: AVAudioFormat) async throws -> LiveTranscribing {
        guard #available(macOS 26, *) else { throw RecorderError.liveNeedsNewerSystem }
        return try await LiveTranscriber(language: language, from: format)
    }

    var isRecording: Bool { state == .recording }

    // MARK: starting

    /// Ask for the microphone, then start. `language` is only used by the live
    /// preview: the document's language is still decided by the pipeline, which
    /// samples the whole recording rather than guessing from the first seconds.
    func start(language: String) async {
        // One at a time. A second press during the first one's wait opened a
        // second session over it: two engines, two files, and the first file with
        // nobody left who knew where it was.
        guard state != .recording, !isStarting else { return }
        isStarting = true
        defer { isStarting = false }
        finished = nil
        warning = nil
        alarm = nil
        notes = []
        inputName = nil
        told = []
        meter.reset()
        live.reset()

        // Ask before arming anything. Starting the engine without the permission
        // does not fail: it records frames of digital silence, and the first sign
        // of trouble is a transcript of nothing half an hour later.
        guard await microphoneAllowed() else {
            state = .failed("Scriba cannot use the microphone. Give it permission in "
                            + "System Settings > Privacy & Security > Microphone, then try again.")
            return
        }

        do {
            try beginSession()
        } catch {
            state = .failed(Self.readable(error))
            return
        }
        state = .recording
        lastLength = 0
        stalls = 0
        startedAt = ContinuousClock.now
        watch()
        // The microphone is open and writing before the speech model is even asked
        // for. It used to be the other way round: loading the model can include a
        // download, and whatever was said until it was over was not recorded, with
        // nothing on screen to say so.
        if liveTextEnabled, let tap {
            live.note(preparing: true)
            joining = Task { [weak self] in await self?.joinLiveText(language: language, tap: tap) }
        }
    }

    static func microphoneGranted() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
    }

    /// From here to a running microphone with no `await`: nothing is waited for
    /// between the press and the first sound on disk.
    private func beginSession() throws {
        let engine = makeEngine()
        guard let tapFormat = engine.inputFormat else {
            throw RecorderError.noInput
        }

        // 48 kHz mono 16-bit on disk. The pipeline resamples to 16 kHz itself and
        // applies loudnorm and a high-pass on the way, so writing anything fancier
        // here would only be thrown away; writing anything smaller would throw away
        // information before that filter got to see it.
        guard let fileFormat = AVAudioFormat(commonFormat: .pcmFormatInt16,
                                             sampleRate: Double(Self.sampleRate), channels: 1,
                                             interleaved: true),
              let mono = Self.mono(tapFormat),
              let fileConverter = Self.makeConverter(from: mono, to: fileFormat) else {
            throw RecorderError.noConverter
        }

        let folders = self.folders
        let stamp = Self.stampFormatter.string(from: Date())
        let file = try folders.first(stamp: stamp)
        // The name is taken from here on, so it is given back if the session
        // never begins.
        var begun = false
        defer { if !begun { file.closeAndDropIfEmpty() } }

        let meter = self.meter
        let tap = RecordingTap(
            file: file, fileFormat: fileFormat, converter: fileConverter,
            inputFormat: tapFormat, live: nil,
            elsewhere: { left, part in folders.next(after: left, stamp: "\(stamp) part \(part)") },
            onTrouble: { [weak self] what in
                Task { @MainActor in self?.fileTrouble(what) }
            },
            onLevel: { loudest, seconds in
                Task { @MainActor in meter.update(peak: loudest, seconds: seconds) }
            })
        engine.installTap(format: tapFormat) { [tap] buffer, _ in tap.handle(buffer) }
        listen(to: engine)

        try engine.start()
        begun = true
        self.engine = engine
        self.tap = tap
        // Until the Stop nothing else on disk says that a recording is going on.
        defaults.set([file.url.path], forKey: Orphans.openKey)
        let folder = file.url.deletingLastPathComponent()
        writingTo = folder
        if folder.path != folders.usual.path {
            notes.append("The usual folder for recordings cannot be written to, so this one "
                         + "is in \(Self.shown(folder)).")
        }
    }

    /// Give the running recording its live text, when the speech model is ready.
    ///
    /// The live preview is a second, independent consumer of the same tap. It has
    /// its own converter: the analyzer wants its own format, and feeding one
    /// converter's output into a file expecting another format is a trap door, not
    /// an error (it traps in the audio layer and takes the app down).
    private func joinLiveText(language: String, tap: RecordingTap) async {
        let heard = tap.inputFormat
        guard let mono = Self.mono(heard) else { return }
        do {
            let t = try await makeLive(language, mono)
            // Stopped in the meantime, and perhaps started again.
            guard state == .recording, self.tap === tap else {
                await t.finish()
                return
            }
            // Or the microphone changed, with nobody here yet to follow it.
            let now = tap.inputFormat
            if now != heard {
                guard let next = Self.mono(now), t.follow(next) else {
                    live.note(unavailable: "Live text could not follow a change of microphone. "
                                         + "The recording goes on.")
                    await t.finish()
                    return
                }
            }
            // Only while this is the session on screen. The live text finishes
            // after the recording has stopped, and its last words must not land in
            // the pane of the next conversation.
            t.onFinal = { [weak self, weak t] text in
                Task { @MainActor in
                    guard let self, let t, self.transcriber === t else { return }
                    self.live.commit(text)
                }
            }
            t.onGuess = { [weak self, weak t] text in
                Task { @MainActor in
                    guard let self, let t, self.transcriber === t else { return }
                    self.live.hypothesise(text)
                }
            }
            t.onFailure = { [weak self, weak t] error in
                Task { @MainActor in
                    guard let self, let t, self.transcriber === t else { return }
                    self.transcriber = nil
                    self.tap?.live = nil
                    self.live.note(unavailable: "Live text stopped by itself: "
                                   + "\(Self.readable(error)) The recording goes on.")
                }
            }
            transcriber = t
            tap.live = t
            live.note(preparing: false)
        } catch {
            // A missing speech model must not cost the recording. Say what happened
            // in the pane and leave the microphone alone.
            guard state == .recording, self.tap === tap else { return }
            live.note(unavailable: Self.readable(error))
        }
    }

    // MARK: the disk

    /// The file could not take any more. The tap has already dealt with it, on
    /// its own thread; what is left is to say so.
    private func fileTrouble(_ what: RecordingTap.Trouble) {
        // Over by now: whoever stopped it has read what happened from the tap.
        guard state == .recording, let tap else { return }
        switch what {
        case .moved(let url, let why):
            let folder = url.deletingLastPathComponent()
            writingTo = folder
            notes.append("\(Self.diskSentence(why)) The recording goes on in "
                         + "\(Self.shown(folder)). What came before is in the list on its own.")
            tellParts(tap.earlier)
            defaults.set([url.path], forKey: Orphans.openKey)
        case .stopped:
            let url = finishRecording()
            stoppedItself.send(url)
        }
    }

    /// Hand over the parts that are closed, once each.
    private func tellParts(_ parts: [WavFile]) {
        for part in parts where part.frames > 0 && told.insert(part.url).inserted {
            partClosed.send(part.url)
        }
    }

    /// Look at the recording every couple of seconds for as long as it runs.
    private func watch() {
        watcher?.cancel()
        let pause = UInt64(watchPause * 1_000_000_000)
        watcher = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: pause)
                guard !Task.isCancelled, let self else { return }
                await self.lookAtRecording()
            }
        }
    }

    /// One look: is there room on the disk for what is still to come, has anything
    /// arrived since the last look, and is there any sound in it.
    ///
    /// A recording that had stopped receiving looked alive to the end. The clock
    /// stood still and nothing else gave it away, and the only cure was a notice
    /// that the system sends for some of the ways this can happen and not for
    /// others, waking up among them.
    private func lookAtRecording() async {
        // While the input is being taken back there is nothing to look at.
        guard state == .recording, !followingInput, let tap else { return }
        let folder = tap.folder, free = folders.free, engine = self.engine
        // Not on the main thread: a disk or an audio system that is slow to answer
        // must not freeze the window.
        let (room, name) = await Task.detached(priority: .userInitiated) {
            (free(folder), engine?.inputName)
        }.value
        guard state == .recording, !followingInput, self.tap === tap else { return }

        noteMicrophone(name)
        if let room, room < RecordingFolders.floor {
            tap.leave(folder, because: RecorderError.diskFull)
        }
        let length = tap.length
        stalls = length == lastLength ? stalls + 1 : 0
        lastLength = length

        var next: Alarm?
        if stalls >= 2 {
            next = .nothingArriving
            meter.fallSilent()
        } else if let room, room < RecordingFolders.comfortable, room >= RecordingFolders.floor {
            next = .lowSpace(minutes: Self.minutesLeft(room))
        } else if Self.isTooQuiet(tap.heard) {
            next = .onlySilence
        }
        if alarm != next { alarm = next }

        // At once, and then every ten seconds or so.
        if stalls == 2 || (stalls > 2 && stalls % 5 == 0) { await takeInputAgain() }
    }

    /// Say when it is another one. macOS changes the input by itself when somebody
    /// in the room puts their AirPods in, and from there on the microphone is in
    /// that person's ear and the others are far from it. The file is whole and the
    /// meter moves, so it was found out from the transcript.
    private func noteMicrophone(_ name: String?) {
        guard let name, name != inputName else { return }
        if inputName != nil {
            notes.append("The microphone changed to \(name) at \(timecode(meter.seconds)). The "
                         + "recording goes on: check that it hears everybody. To go back, choose "
                         + "the other one in System Settings > Sound.")
            microphoneChanged.send()
        }
        inputName = name
    }

    /// Below this there is nothing in a sound: a real microphone in an empty room
    /// is louder, and a muted one gives zero.
    nonisolated static let silence: Float = 0.001

    /// Ten seconds without a single sound since the start is a wrong or a muted
    /// microphone. After that a minute, because people do pause.
    nonisolated static func isTooQuiet(_ heard: (loudest: Float, quiet: Double)) -> Bool {
        heard.quiet >= (heard.loudest < silence ? 10 : 60)
    }

    private func listen(to engine: RecordingEngine) {
        engine.onConfigurationChange = { [weak self] in
            Task { @MainActor in await self?.inputChanged() }
        }
    }

    /// Open the microphone from scratch, into the same file. With a new engine: the
    /// old one believes that it is running, and starting it again does nothing.
    private func takeInputAgain() async {
        guard state == .recording, !followingInput, tap != nil, let old = engine else { return }
        letGo(of: old)
        let fresh = makeEngine()
        listen(to: fresh)
        engine = fresh
        await inputChanged()
    }

    private func letGo(of engine: RecordingEngine) {
        engine.onConfigurationChange = nil
        engine.removeTap()
        engine.stop()
    }

    /// In steps of five, so the number on screen does not change at every look.
    nonisolated static func minutesLeft(_ room: Int64) -> Int {
        let minutes = Int(max(0, room - RecordingFolders.floor) / RecordingFolders.bytesPerMinute)
        return minutes < 10 ? max(1, minutes) : minutes / 5 * 5
    }

    /// A folder as the person would write it.
    nonisolated static func shown(_ folder: URL) -> String {
        (folder.path as NSString).abbreviatingWithTildeInPath
    }

    /// Why the file was left, as a sentence.
    nonisolated static func diskSentence(_ why: Error) -> String {
        if isFull(why) { return "The disk is full." }
        guard let why = why as? RecorderError, case .disk(let code) = why else {
            return "The file could not be written any more."
        }
        if [EIO, ENXIO, ENODEV, EBADF, ENOENT].contains(code) {
            return "The disk with the recordings stopped answering, or was taken out."
        }
        return "The file could not be written any more (\(String(cString: strerror(code))))."
    }

    nonisolated private static func isFull(_ why: Error) -> Bool {
        guard let why = why as? RecorderError else { return false }
        switch why {
        case .diskFull: return true
        case .disk(let code): return code == ENOSPC || code == EDQUOT
        default: return false
        }
    }

    // MARK: the input changing

    /// The input changed under a running recording: AirPods connected, a USB
    /// microphone was plugged in or pulled out. The system stopped the engine
    /// before saying so, and it stays stopped until it is started again. Nothing
    /// restarted it, so the clock went on, the level meter went flat, and the file
    /// stopped growing with nothing on screen to say so: the person found out when
    /// the transcript came back empty.
    ///
    /// The tap goes back in on whatever the input is now, converting to the format
    /// the file already has, and the engine starts again. If it cannot, the
    /// recording stops cleanly, as a Stop would have stopped it, and `warning`
    /// says why.
    func inputChanged() async {
        // One at a time. A second notice that arrives while the first is waiting
        // between tries is answered by the next try, which reads the input afresh.
        guard state == .recording, !followingInput,
              var engine = self.engine, let tap else { return }
        followingInput = true
        defer { followingInput = false }
        let began = ContinuousClock.now

        var failure: Error = RecorderError.noInput
        for attempt in 1...max(restartAttempts, 1) {
            if attempt > 1 {
                try? await Task.sleep(nanoseconds: UInt64(restartPause * 1_000_000_000))
                // Stopped by hand while waiting.
                guard self.engine === engine, state == .recording else { return }
            }
            // Now and then with an engine that has never seen the lost device.
            if attempt % 4 == 0 {
                letGo(of: engine)
                engine = makeEngine()
                listen(to: engine)
                self.engine = engine
            }
            do {
                try followInput(engine: engine, tap: tap)
                // `stalls` stays as it is: a microphone can open and give nothing. Set
                // back here, the alarm went away and came back every two seconds.
                if alarm == .microphoneGone {
                    alarm = nil
                    let away: Double = began.duration(to: ContinuousClock.now) / Duration.seconds(1)
                    notes.append("The microphone was gone for \(shortDuration(max(1, away))) and is "
                                 + "back. The recording goes on.")
                }
                return
            } catch {
                failure = error
                // The first tries fail for a moment with a headset that is still
                // connecting. After that the person has to hear of it, now and not
                // when it is over.
                if attempt == min(3, restartAttempts) {
                    alarm = .microphoneGone
                    meter.fallSilent()
                }
            }
        }
        await stopAfterLosingInput(failure)
    }

    private func followInput(engine: RecordingEngine, tap: RecordingTap) throws {
        engine.removeTap()
        // A Mac with no microphone left, or one that has not yet switched to the
        // next: no format, and the tries that follow give it time.
        guard let format = engine.inputFormat else { throw RecorderError.noInput }
        guard tap.retarget(to: format) else { throw RecorderError.noConverter }
        followLiveText(to: format, tap: tap)
        engine.installTap(format: format) { [tap] buffer, _ in tap.handle(buffer) }
        try engine.start()
    }

    /// The live text goes on if it can take the new format. If it cannot, only the
    /// live text stops, and the pane says so: the recording is what matters, and
    /// the live text is a preview.
    private func followLiveText(to format: AVAudioFormat, tap: RecordingTap) {
        guard let transcriber else { return }
        if let mono = Self.mono(format), transcriber.follow(mono) { return }
        self.transcriber = nil
        tap.live = nil
        live.note(unavailable: "Live text stopped when the microphone changed, and could "
                             + "not follow the new one. The recording goes on.")
        Task { await transcriber.finish() }
    }

    private func stopAfterLosingInput(_ failure: Error) async {
        let url = await stop()
        // `stop` may have said something of its own (too short, silent).
        warning = Self.inputLostMessage(failure, kept: url != nil, alsoSaid: warning)
        stoppedItself.send(url)
    }

    /// What the person is told when the recording had to end because of the input.
    nonisolated static func inputLostMessage(_ error: Error, kept: Bool,
                                             alsoSaid: String?) -> String {
        var text: String
        if let e = error as? RecorderError, case .noInput = e {
            text = "The microphone was disconnected and there is no other input to switch to."
        } else {
            let why = readable(error).trimmingCharacters(in: CharacterSet(charactersIn: ". "))
            text = "The microphone changed and could not be started again (\(why))."
        }
        if kept { text += " The recording was stopped there, and what was recorded is kept." }
        if let alsoSaid { text += " " + alsoSaid }
        return text
    }

    // MARK: stopping

    /// Stop, close the file, and hand back where it is. A second call finds
    /// nothing to stop and gets nil.
    @discardableResult
    func stop() async -> URL? { finishRecording() }

    /// The recording comes first. There is no `await` in here, and that is the
    /// point: from the moment somebody presses Stop until the file is closed
    /// nothing else can run in between, so no second Stop finds it half done, and
    /// Quit can call this and leave.
    ///
    /// It used to wait for the live text to finish before it closed the file. The
    /// live text is thrown away, the speech model has no time limit, and a quit
    /// that gave up on it after eight seconds left the file open and out of the
    /// queue.
    @discardableResult
    func finishRecording() -> URL? {
        guard state == .recording || engine != nil else { return nil }
        if let engine { letGo(of: engine) }
        engine = nil

        let end = tap?.close()
        tap = nil
        defaults.removeObject(forKey: Orphans.openKey)
        watcher?.cancel()
        watcher = nil

        // One that is still loading is not needed any more.
        joining?.cancel()
        joining = nil
        // On its own, with nobody waiting for it.
        if let preview = transcriber { Task { await preview.finish() } }
        transcriber = nil

        state = .idle
        alarm = nil
        guard let end else { return nil }
        tellParts(end.earlier)

        var said: [String] = []
        if let failure = end.failure {
            said.append(Self.stoppedByDiskMessage(failure, minutes: Self.length(end.frames)))
        }
        let passed: Double = startedAt.duration(to: ContinuousClock.now) / Duration.seconds(1)
        if let gap = Self.gapMessage(passed: passed,
                                     recorded: Double(end.frames) / Double(Self.sampleRate),
                                     allowed: gapAllowed) {
            said.append(gap)
        }
        let seconds = Double(end.last.frames) / Double(Self.sampleRate)
        guard seconds >= 1.0 else {
            WavFile.dropIfEmpty(end.last.url)
            if !end.earlier.isEmpty {
                // The recording is in the list, in the part before this one.
                said.append("It ended just after it moved to another folder.")
            } else if end.last.frames > 0 {
                said.append("That recording was under a second, so it is not in the list. "
                            + "The file is in \(Self.shown(end.last.url.deletingLastPathComponent())).")
            } else {
                said.append("Nothing was recorded: no sound had come from the microphone.")
            }
            warning = said.joined(separator: " ")
            return nil
        }

        if end.loudest < Self.silence {
            // Permission can be granted and the input still be the wrong device,
            // muted, or unplugged. The file exists and contains nothing.
            said.append("The recording came out silent: nothing reached the microphone. "
                        + "Check the input device in System Settings > Sound.")
        } else if end.quiet >= 300 {
            said.append("The last \(shortDuration(end.quiet)) are silent: the microphone may "
                        + "have been muted.")
        }
        if !end.earlier.isEmpty {
            said.append("This is the last part of a recording. What came before is in the "
                        + "list on its own.")
        }

        warning = said.isEmpty ? nil : said.joined(separator: " ")
        finished = end.last.url
        return end.last.url
    }

    /// What to say when less was recorded than time went by, or nil.
    nonisolated static func gapMessage(passed: Double, recorded: Double,
                                       allowed: Double = 10) -> String? {
        let missing = passed - recorded
        guard missing > allowed else { return nil }
        return "About \(shortDuration(missing)) of this session are not in the recording: the "
             + "Mac slept, or nothing was coming from the microphone."
    }

    /// What the person is told when the disk ended the recording.
    nonisolated static func stoppedByDiskMessage(_ why: Error, minutes: String) -> String {
        var text = diskSentence(why) + " The recording stopped there. "
        text += "What was recorded up to then, \(minutes), is kept."
        if isFull(why) { text += " Free some space before you record again." }
        return text
    }

    /// The length of a recording in words.
    nonisolated private static func length(_ frames: Int64) -> String {
        shortDuration(Double(frames) / Double(sampleRate))
    }

    // MARK: helpers

    /// What the file holds: 48 kHz, 16 bit, one channel. `WavFile` writes the
    /// header for it.
    nonisolated static let sampleRate = 48_000

    private static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        // Sortable, and legible in a Finder window a month later. Colons are not
        // allowed in a file name on this filesystem, so there are dashes. Down to the
        // second: the minute alone named a recording started a few seconds after
        // the last one the same, and the new file replaced the old.
        // A fixed calendar and fixed digits: on a Mac set to another calendar the
        // year in the name would be another one, and the names would not sort.
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH-mm-ss"
        return f
    }()

    /// A file name nobody has used, taken in the same step that checks it.
    ///
    /// The second in the stamp is not enough: a recording stopped and started
    /// again inside one second, or a clock that was set back, would still give
    /// the same name, and `AVAudioFile(forWriting:)` replaces what it finds. The
    /// name is claimed by creating the file with O_EXCL, which fails if anything
    /// is there, and the next free " 2", " 3" is tried. An existing recording is
    /// never opened for writing.
    nonisolated static func reserve(in folder: URL, stamp: String) throws -> URL {
        for n in 1...10_000 {
            let name = n == 1 ? "Recording \(stamp).wav" : "Recording \(stamp) \(n).wav"
            let url = folder.appendingPathComponent(name)
            let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL, 0o644)
            if fd >= 0 {
                close(fd)
                return url
            }
            guard errno == EEXIST else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
        }
        throw POSIXError(.EEXIST)
    }

    /// What the microphone's sound is once it is on one channel: same rate, 32-bit
    /// float. Nil for an input that is not float, which the audio engine never
    /// gives; saying so at the start is better than recording nothing.
    nonisolated static func mono(_ input: AVAudioFormat) -> AVAudioFormat? {
        guard input.sampleRate > 0, input.channelCount > 0,
              input.commonFormat == .pcmFormatFloat32 else { return nil }
        return AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: input.sampleRate,
                             channels: 1, interleaved: false)
    }

    /// Every channel of the input on one, in equal parts.
    ///
    /// The converter was left to go from two channels to one by itself, and what it
    /// does is keep the first and drop the rest (`kAudioConverterChannelMap`). Two
    /// lapel microphones on one receiver put one person on each channel, and the
    /// second person was not in the file. Equal parts and not a sum: the same voice
    /// on both channels would come out twice as loud and be cut off.
    nonisolated static func mixdown(_ input: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        let channels = Int(input.format.channelCount)
        if channels == 1, input.format.commonFormat == .pcmFormatFloat32,
           !input.format.isInterleaved { return input }
        guard let from = input.floatChannelData, let format = mono(input.format),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: input.frameLength),
              let to = output.floatChannelData?[0] else { return nil }
        let frames = Int(input.frameLength), step = input.stride
        let share = 1 / Float(channels)
        output.frameLength = input.frameLength
        for i in 0..<frames { to[i] = 0 }
        for c in 0..<channels {
            let channel = from[c]
            for i in 0..<frames { to[i] += channel[i * step] * share }
        }
        return output
    }

    nonisolated static func peak(_ buffer: AVAudioPCMBuffer) -> Float {
        guard let channel = buffer.floatChannelData else { return 0 }
        var loudest: Float = 0
        for i in 0..<Int(buffer.frameLength) {
            loudest = max(loudest, abs(channel[0][i]))
        }
        return loudest
    }

    /// The converter from what the microphone gives to what the file holds, or
    /// nil if there is no such conversion (or no microphone to convert from).
    nonisolated static func makeConverter(from input: AVAudioFormat,
                                          to output: AVAudioFormat) -> AVAudioConverter? {
        guard input.sampleRate > 0, input.channelCount > 0,
              let converter = AVAudioConverter(from: input, to: output) else { return nil }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        return converter
    }

    /// One converter for the whole session, never one per buffer: a fresh
    /// converter resets the resampler's filter state and the seam is audible.
    ///
    /// nonisolated because it is called from the audio thread. Hopping to the main
    /// actor to resample audio would be a glitch you could hear.
    nonisolated static func convert(_ input: AVAudioPCMBuffer, with converter: AVAudioConverter,
                        to format: AVAudioFormat) -> AVAudioPCMBuffer? {
        let ratio = format.sampleRate / input.format.sampleRate
        let capacity = AVAudioFrameCount(Double(input.frameLength) * ratio) + 1024
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            return nil
        }
        var handedOver = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, status in
            if handedOver { status.pointee = .noDataNow; return nil }
            handedOver = true
            status.pointee = .haveData
            return input
        }
        guard status != .error, output.frameLength > 0 else { return nil }
        return output
    }

    nonisolated private static func readable(_ error: Error) -> String {
        if let e = error as? RecorderError { return e.message }
        return (error as NSError).localizedDescription
    }
}

enum RecorderError: Error {
    case noInput
    case noConverter
    case liveNeedsNewerSystem
    /// Less room than `RecordingFolders.floor`.
    case diskFull
    /// The system would not open or write the file, with its `errno`.
    case disk(Int32)

    var message: String {
        switch self {
        case .noInput:
            return "No audio input. Check the microphone in System Settings > Sound."
        case .noConverter:
            return "This machine's microphone format could not be converted to a "
                 + "recordable one. Please report the input device."
        case .liveNeedsNewerSystem:
            return "Live text needs macOS 26. Recording still works."
        case .diskFull:
            return "There is no room to record: the disk is full. Free some space, then "
                 + "press Record again."
        case .disk(let code):
            return "The recording could not be written to the disk: \(String(cString: strerror(code)))."
        }
    }
}

/// What the recorder needs from a live transcriber, so the recorder does not have
/// to be annotated for macOS 26 from top to bottom.
protocol LiveTranscribing: AnyObject {
    /// A finished utterance: the model will not revise this.
    var onFinal: ((String) -> Void)? { get set }
    /// The current hypothesis, which it will revise.
    var onGuess: ((String) -> Void)? { get set }
    /// It stopped by itself. Not called after a `finish`.
    var onFailure: ((Error) -> Void)? { get set }
    /// Called from the audio thread with the tap's own buffer.
    func feed(_ buffer: AVAudioPCMBuffer)
    /// The input changed to `format`. Called with the tap removed, before the new
    /// one goes in. False if the transcriber cannot take it.
    func follow(_ format: AVAudioFormat) -> Bool
    func finish() async
}
