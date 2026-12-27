import Foundation

/// A conversation turn already attributed to a speaker.
struct Turn: Codable, Identifiable, Hashable {
    var id: String { "\(start)-\(speaker ?? "?")" }
    let speaker: String?
    let start: Double
    let end: Double
    let text: String
    /// How sure the engine is of who said it, 0 to 1. Missing in an old job.
    var confidence: Double? = nil
}

/// The outcome of matching a voice print against the registry.
struct VoiceMatch: Codable, Hashable {
    let name: String?        // certain: applied on its own
    let candidate: String?   // borderline: proposed, waiting for confirmation
    let score: Double
    let reason: String
}

/// The state of a job, exactly as `scriba info` writes it.
struct JobInfo: Codable, Equatable {
    let jobDir: String
    let source: String
    let turns: [Turn]
    let outputs: [String]
    let dossier: String
    let audio: String
    let state: JobState

    enum CodingKeys: String, CodingKey {
        case jobDir = "job_dir", source, turns, outputs, dossier, audio, state
    }
}

struct JobState: Codable, Equatable {
    var duration: Double?
    var language: String?
    var languageNote: String?
    var languageConfidence: Double?
    var names: [String: String]?
    var matches: [String: VoiceMatch]?
    var wordLevel: Bool?
    /// Why nobody was separated, when the document has the words alone: the voices took a
    /// Hugging Face token, and there was none or it was refused (`tokenRefused`).
    var voicesMissing: String?
    /// How sure the windows that won the language vote were. Missing in an old job,
    /// whose confidence is only the share of windows that agreed.
    var languageStrength: Double?
    var languageSamples: [LanguageSample]?
    /// Speech with no words over it: how long, and where, as `[start, end]`.
    var untranscribedSeconds: Double?
    var untranscribedGaps: [[Double]]?
    /// The number of people the last run was given.
    var speakerCounts: SpeakerCounts?

    enum CodingKeys: String, CodingKey {
        case duration, language, names, matches
        case languageNote = "language_note"
        case languageConfidence = "language_confidence"
        case wordLevel = "word_level"
        case voicesMissing = "voices_missing"
        case languageStrength = "language_strength"
        case languageSamples = "language_samples"
        case untranscribedSeconds = "untranscribed_seconds"
        case untranscribedGaps = "untranscribed_gaps"
        case speakerCounts = "speaker_counts"
    }
}

extension JobState {
    /// Mirrors TOKEN_REFUSED in scriba/export.py.
    static let tokenRefused = "token refused"

    /// Written out so that what only feeds a warning cannot take the recording away:
    /// one of these in a shape this version does not know reads as missing, and the
    /// job still opens.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        duration = try c.decodeIfPresent(Double.self, forKey: .duration)
        language = try c.decodeIfPresent(String.self, forKey: .language)
        languageNote = try c.decodeIfPresent(String.self, forKey: .languageNote)
        languageConfidence = try c.decodeIfPresent(Double.self, forKey: .languageConfidence)
        names = try c.decodeIfPresent([String: String].self, forKey: .names)
        matches = try c.decodeIfPresent([String: VoiceMatch].self, forKey: .matches)
        wordLevel = try c.decodeIfPresent(Bool.self, forKey: .wordLevel)
        voicesMissing = try? c.decodeIfPresent(String.self, forKey: .voicesMissing)
        languageStrength = try? c.decodeIfPresent(Double.self, forKey: .languageStrength)
        languageSamples = try? c.decodeIfPresent([LanguageSample].self, forKey: .languageSamples)
        untranscribedSeconds = try? c.decodeIfPresent(Double.self, forKey: .untranscribedSeconds)
        untranscribedGaps = try? c.decodeIfPresent([[Double]].self, forKey: .untranscribedGaps)
        speakerCounts = try? c.decodeIfPresent(SpeakerCounts.self, forKey: .speakerCounts)
    }
}

struct SpeakerCounts: Codable, Equatable {
    var min: Int?
    var max: Int?
}

/// One stretch the language was guessed from, `[seconds, "it", 0.91]` in the state.
struct LanguageSample: Codable, Equatable {
    let at: Double
    let language: String
    let sure: Double

    init(at: Double, language: String, sure: Double) {
        self.at = at
        self.language = language
        self.sure = sure
    }

    init(from decoder: Decoder) throws {
        var row = try decoder.unkeyedContainer()
        at = try row.decode(Double.self)
        language = try row.decode(String.self)
        sure = try row.decode(Double.self)
    }

    func encode(to encoder: Encoder) throws {
        var row = encoder.unkeyedContainer()
        try row.encode(at)
        try row.encode(language)
        try row.encode(sure)
    }
}

/// A speaker found in the recording, the way the app shows it.
struct Speaker: Identifiable, Hashable {
    let id: String            // SPEAKER_00
    var name: String          // whatever the user types
    var suggested: String?    // proposed by the voice registry
    var score: Double
    var reason: String
    var speechSeconds: Double
    var turnCount: Int
    var previewStart: Double
    var previewEnd: Double
    var longestQuote: String

    var displayName: String {
        name.isEmpty ? Speaker.label(for: id) : name
    }

    /// SPEAKER_00 -> "Voice 1". pyannote labels start at zero and carry a leading
    /// zero; nobody reading the transcript needs to know that.
    static func label(for id: String) -> String {
        guard id.hasPrefix("SPEAKER_"),
              let n = Int(id.dropFirst("SPEAKER_".count)) else { return id }
        return "Voice \(n + 1)"
    }

    /// The registry picked out the voice and the name is already applied.
    var isConfirmedMatch: Bool {
        !(suggested ?? "").isEmpty && name == suggested
    }

    /// The registry proposes a name that nobody has confirmed yet.
    var pendingSuggestion: String? {
        guard let s = suggested, !s.isEmpty, name.isEmpty else { return nil }
        return s
    }
}

enum Phase: String {
    case idle          = "Waiting"
    case preparing     = "Preparing the audio"
    case detecting     = "Detecting the language"
    case transcribing  = "Transcribing"
    case aligning      = "Aligning the words"
    case diarizing     = "Separating the voices"
    case identifying   = "Matching against the voice registry"
    case exporting     = "Writing the files"
    case done          = "Done"
    case failed        = "Error"

    /// Phases are read off the lines the CLI prints. Those lines come out on stdout,
    /// not on stderr. Engine reads both streams for that reason: watching stderr
    /// alone is exactly how this stopped working the first time.
    static func from(logLine line: String) -> Phase? {
        let l = line.lowercased()
        if l.contains("audio:") { return .preparing }
        if l.contains("language:") { return .detecting }
        if l.contains("transcription:") { return .transcribing }
        // "alignment:" with the colon, not bare "alignment": the failure message
        // reads "alignment failed (…)", and matching that would light this phase up
        // precisely when alignment did not happen.
        if l.contains("alignment:") { return .aligning }
        if l.contains("diarization:") { return .diarizing }
        // "registry:" is printed on every run, matched or not. The arrow lines
        // are printed only when somebody was recognised, so on a first run with
        // an empty registry this stage used to be skipped over on screen.
        if l.contains("registry:") { return .identifying }
        if l.contains("voice ") && l.contains("→") { return .identifying }
        if l.contains("wrote") { return .exporting }
        return nil
    }
}

func timecode(_ seconds: Double) -> String {
    let s = max(0, Int(seconds.rounded()))
    return String(format: "%02d:%02d", s / 60, s % 60)
}

func humanDuration(_ seconds: Double) -> String {
    let s = max(0, Int(seconds.rounded()))
    if s < 60 { return "\(s) s" }
    return "\(s / 60) min \(s % 60) s"
}

/// For a list row: one number and one unit. A 45-second memo used to read
/// "0 min", which is a length nothing has.
func shortDuration(_ seconds: Double) -> String {
    let s = max(0, Int(seconds.rounded()))
    if s < 60 { return "\(s) s" }
    return "\(s / 60) min"
}

// MARK: - names typed and not saved yet

/// What somebody typed in a name field and has not saved, for every recording.
///
/// It used to live in the panel, so a click on another recording, Record or Stop
/// threw it away, and in a batch, when Save cannot be pressed, that was every name
/// typed. One of these for the life of the app, written down as it changes, so a
/// quit does not lose it either.
///
/// It holds only what differs from the document. A field with nothing here shows
/// the name the document has, so a field can never go on showing an old one.
@MainActor
final class NameDrafts: ObservableObject {
    static let shared = NameDrafts()
    static let key = "typedNames"

    struct Typed: Codable, Equatable {
        var name: String
        /// Where the stretch on the play button started when this was typed. Labels
        /// are numbers and change hands when the voices are separated again: the
        /// moment that was listened to is what says whose name this is.
        var heardAt: Double
    }

    /// Job folder, then voice label. A name moved aside by `keep` is under a longer one,
    /// with a "#" in it, which no voice has.
    @Published private(set) var all: [String: [String: Typed]] {
        didSet { defaults.set(try? JSONEncoder().encode(all), forKey: Self.key) }
    }
    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        all = defaults.data(forKey: Self.key)
            .flatMap { try? JSONDecoder().decode([String: [String: Typed]].self, from: $0) } ?? [:]
    }

    /// A name typed before the recording was done again may be waiting under this label. It
    /// is moved aside and not written over: the panel tells the person to type those names
    /// again, and the first letter used to erase the one that was there.
    func keep(_ name: String, for voice: Speaker, in jobDir: String, turns: [Turn]) {
        var job = all[jobDir] ?? [:]
        if let old = job[voice.id], !old.name.isEmpty, !Self.holds(voice.id, old, turns) {
            job["\(voice.id)#\(old.heardAt)#\(old.name)"] = old
        }
        job[voice.id] = name == voice.name ? nil : Typed(name: name, heardAt: voice.previewStart)
        guard job != all[jobDir] ?? [:] else { return }
        all[jobDir] = job.isEmpty ? nil : job
    }

    /// The names waiting to be saved, by label, for the voices that are still the
    /// ones they were typed for.
    func names(in jobDir: String, turns: [Turn]) -> [String: String] {
        (all[jobDir] ?? [:]).filter { Self.holds($0.key, $0.value, turns) }.mapValues { $0.name }
    }

    /// The names whose voice is not that voice any more: the recording was done
    /// again after they were typed. They are shown, and not put on anybody.
    func adrift(in jobDir: String, turns: [Turn]) -> [String] {
        (all[jobDir] ?? [:]).filter { !Self.holds($0.key, $0.value, turns) }
            .sorted { $0.key < $1.key }
            .map { $0.value.name }
            .filter { !$0.isEmpty }
    }

    func dropAdrift(in jobDir: String, turns: [Turn]) {
        let kept = (all[jobDir] ?? [:]).filter { Self.holds($0.key, $0.value, turns) }
        all[jobDir] = kept.isEmpty ? nil : kept
    }

    /// These are in the document now. What was typed while the save was running is
    /// not, and stays. A name from before a second run has found its voice when it was sent
    /// for any of them: it is not one that was never saved any more.
    func saved(_ sent: [String: String], in jobDir: String, turns: [Turn]) {
        let left = (all[jobDir] ?? [:]).filter { label, typed in
            let name = typed.name.trimmingCharacters(in: .whitespacesAndNewlines)
            return Self.holds(label, typed, turns) ? name != sent[label] ?? ""
                                                   : !name.isEmpty && !sent.values.contains(name)
        }
        all[jobDir] = left.isEmpty ? nil : left
    }

    /// The recording was deleted.
    func forget(_ jobDir: String) {
        if all[jobDir] != nil { all[jobDir] = nil }
    }

    nonisolated static func holds(_ label: String, _ typed: Typed, _ turns: [Turn]) -> Bool {
        !label.contains("#") && turns.isEmpty || turns.contains {
            $0.speaker == label && $0.start - 0.5 <= typed.heardAt && typed.heardAt < $0.end
        }
    }
}

/// What Save sends. With something typed, that and nothing else: sending every field
/// taught the registry the voices nobody had looked at, a wrong guess included. With
/// nothing typed, pressing Save says the names on screen are right, and sends them.
func namesToSave(typed: [String: String], speakers: [Speaker]) -> [String: String] {
    let shown = Dictionary(speakers.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
    return Engine.namesToSend(drafts: typed.isEmpty ? shown : typed, stored: shown)
}

/// What a save did not learn, in the engine's words out of its log (pipeline.py,
/// `_file_prints`), with the voices called what this window calls them. The names are in
/// the document either way. Without this, pressing Save to put a voice right looked done
/// and the next recording got the wrong name again.
func notLearned(in log: [String], voices: Set<String>) -> [String] {
    let mark = "voice registry: "
    return log.compactMap { line -> String? in
        guard line.hasPrefix(mark) else { return nil }
        var text = String(line.dropFirst(mark.count))
        guard text.hasPrefix("nothing learned") || text.contains("will not be recognised next time")
        else { return nil }
        for voice in voices {
            text = text.replacingOccurrences(of: voice, with: Speaker.label(for: voice))
        }
        let sentence = text.prefix(1).uppercased() + String(text.dropFirst())
        return sentence.hasSuffix(".") ? sentence : sentence + "."
    }
}

/// Why Save cannot be pressed, for the line under it, or nil when it can.
func whyNamesWait(running: Bool, naming: Bool, nothingToSave: Bool, typed: Bool) -> String? {
    if naming { return "The names are being saved." }
    if running {
        return "The names can be saved when the transcription that is running ends."
            + (typed ? " What you typed is kept, whatever you open meanwhile." : "")
    }
    return nothingToSave ? "Type a name to save it." : nil
}

// MARK: - what is worth checking

/// Something the document warns about, said in the window too, with the moments to
/// listen to. It was only in the document, which is read after the names are given
/// and the text is copied somewhere else.
struct Check: Identifiable, Equatable {
    enum Kind: String { case language, missing, voices }

    struct Place: Identifiable, Equatable {
        let start: Double
        let end: Double
        var id: Double { start }
    }

    let kind: Kind
    let text: String
    let places: [Place]
    var id: Kind { kind }

    /// Moments offered for each. A longer row is a list nobody works through.
    static let shown = 5
    /// The same figures as the document: export.py for the first two, and 0.6 for the
    /// language, which is where the header of this panel has always drawn it.
    static let missingFrom = 5.0
    static let uncertainBelow = 0.8
    static let doubtBelow = 0.6
    /// The engine listens to this much at a time to guess the language (lang.py).
    static let languageWindow = 30.0
}

/// What to say above the voices. Empty when all is well.
func checks(for info: JobInfo) -> [Check] {
    [languageCheck(info.state), missingCheck(info), voicesCheck(info.turns)].compactMap { $0 }
}

private func languageCheck(_ state: JobState) -> Check? {
    // Chosen by a person, there is nothing left to doubt, whatever an earlier guess
    // left in the state.
    guard state.languageNote != "set by hand", let language = state.language,
          var confidence = state.languageConfidence else { return nil }
    let samples = state.languageSamples ?? []
    if state.languageStrength == nil {
        let won = samples.filter { $0.language == language }.map(\.sure)
        if !won.isEmpty { confidence *= won.reduce(0, +) / Double(won.count) }
    }
    guard confidence < Check.doubtBelow else { return nil }

    let others = samples.filter { $0.language != language }
    var heard: [String] = []
    for name in others.map({ languageName($0.language) }) where !heard.contains(name) {
        heard.append(name)
    }
    let places = (others.isEmpty ? Array(samples.sorted { $0.sure < $1.sure }.prefix(1)) : others)
        .prefix(Check.shown)
        .map { Check.Place(start: $0.at, end: $0.at + Check.languageWindow) }
    let doubt = heard.isEmpty ? ", and that was not certain"
                              : ", and parts of it sound like \(heard.joined(separator: " or "))"
    return Check(kind: .language,
                 text: "The language may be wrong. It was taken for \(languageName(language))"
                    + doubt + ". If the text makes no sense, do the recording again and choose "
                    + "the language." + (places.isEmpty ? "" : " Listen:"),
                 places: places)
}

private func missingCheck(_ info: JobInfo) -> Check? {
    let missing = info.state.untranscribedSeconds ?? 0
    guard missing >= Check.missingFrom else { return nil }
    let places = missingPlaces(info.state.untranscribedGaps ?? [], turns: info.turns)
    let longest = places.sorted { $0.end - $0.start > $1.end - $1.start }.prefix(Check.shown)
        .sorted { $0.start < $1.start }
    var text = "\(humanDuration(missing)) of speech was not transcribed"
    if places.count > Check.shown {
        text += ", in \(places.count) places. Listen to the \(Check.shown) longest:"
    } else {
        text += places.isEmpty ? "." : ". Listen:"
    }
    return Check(kind: .missing, text: text, places: longest)
}

/// The gaps as places to go and listen to. The engine cuts at every breath, so a
/// minute nobody transcribed is a handful of gaps: with no words between them and no
/// more than ten seconds of pause, they are one.
func missingPlaces(_ gaps: [[Double]], turns: [Turn]) -> [Check.Place] {
    var places: [Check.Place] = []
    let sorted = gaps.filter { $0.count == 2 }.sorted { $0[0] < $1[0] }
    for gap in sorted {
        if let last = places.last, gap[0] - last.end <= 10,
           !turns.contains(where: { $0.start < gap[0] && $0.end > last.end }) {
            places[places.count - 1] = Check.Place(start: last.start, end: max(last.end, gap[1]))
        } else {
            places.append(Check.Place(start: gap[0], end: gap[1]))
        }
    }
    return places
}

private func voicesCheck(_ turns: [Turn]) -> Check? {
    let shaky = turns.filter { ($0.confidence ?? 1) < Check.uncertainBelow }
    guard !shaky.isEmpty else { return nil }
    let worst = shaky.sorted { ($0.confidence ?? 1, $0.start) < ($1.confidence ?? 1, $1.start) }
        .prefix(Check.shown)
        .sorted { $0.start < $1.start }
    // Past a quarter of the turns the mark picks nothing out. The same figures as the
    // document, which does not say that the separation went wrong either: pauses and
    // people talking over each other lower the figure too.
    let crowded = shaky.count > 10 && shaky.count * 4 > turns.count
    var text = "\(shaky.count) of \(counted(turns.count, "turn", "turns")) may be under the wrong voice"
    text += crowded ? ", too many for the mark to mean much. Before quoting anybody, listen to who "
                        + "says it. If you know how many people were in the room and it is not "
                        + "the number found, do the recording again with it."
                    : ", usually where two people talk at once."
    text += shaky.count > Check.shown ? " The \(Check.shown) least certain:" : " Listen:"
    return Check(kind: .voices, text: text,
                 places: worst.map { Check.Place(start: $0.start, end: $0.end) })
}

/// "it" is Italian, in the language of the rest of the window.
func languageName(_ code: String) -> String {
    Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code
}

/// "1 turn", "2 turns".
func counted(_ n: Int, _ one: String, _ many: String) -> String {
    n == 1 ? "1 \(one)" : "\(n) \(many)"
}

// MARK: - doing a recording again

extension JobState {
    /// The state of a job, from its folder. For what has to be said about a recording
    /// that is not the one on screen.
    static func read(jobDir: String) -> JobState? {
        FileManager.default.contents(atPath: jobDir + "/state.json")
            .flatMap { try? JSONDecoder().decode(JobState.self, from: $0) }
    }
}

/// What a recording was done with last time, and what doing it again changes. Said
/// before it starts: it writes over a document somebody may have corrected.
struct RedoPlan {
    /// "auto" unless a person chose it. A detected language is not a choice.
    let language: String
    /// 0 for "as many as it finds".
    let speakers: Int
    let lastLanguage: String?
    let lastPeople: String
    /// What the words were transcribed as, chosen or detected.
    private let used: String
    /// It has its words and not its voices. Another run is for the voices, and the engine
    /// keeps the words, whenever they were made (pipeline.py, `_older_words_will_do`).
    private let lacksVoices: Bool

    /// `chosen` is the number of people the list has for it. A job from before the number
    /// was written in its state has it only there: the engine works it out.
    init(state: JobState?, voices: Int, chosen: Int? = nil) {
        let code = state?.language ?? ""
        let byHand = state?.languageNote == "set by hand" && !code.isEmpty
        language = byHand ? code : "auto"
        used = code
        lacksVoices = state?.voicesMissing != nil
        // Only a terminal can give a range, and this window has one number to choose. The
        // highest of the two used to be taken, and as many voices were made whoever spoke.
        let counts = state?.speakerCounts
        let least = counts?.min ?? 0, most = counts?.max ?? 0
        speakers = least != most ? 0 : least > 0 ? least : max(chosen ?? 0, 0)
        lastLanguage = code.isEmpty ? nil
            : "Last time: \(languageName(code)), \(byHand ? "chosen by you" : "detected")."
        let found = "\(counted(voices, "voice", "voices")) found."
        if speakers > 0 {
            lastPeople = "Last time: \(counted(speakers, "person", "people")), " + found
        } else if least != most {
            let range = least == 0 ? "at most \(most)"
                : most == 0 ? "at least \(least)" : "between \(least) and \(most)"
            lastPeople = "Last time, from a terminal: \(range) people, " + found
        } else {
            lastPeople = "Last time the number was left open: " + found
        }
    }

    /// What will be different, one line each.
    func changes(language newLanguage: String, speakers newSpeakers: Int,
                 documentChangedByHand: Bool, namesNotSaved: Bool) -> [String] {
        var lines: [String] = []
        if newLanguage != language && newLanguage != used {
            lines.append(newLanguage == "auto"
                ? "The language is detected again. If it is another one, the words are "
                    + "transcribed again."
                : "The words are transcribed again, in \(languageName(newLanguage)).")
        }
        if newSpeakers != speakers {
            lines.append("The voices are separated again and may change places. A saved name goes "
                + "with its voice, and one that cannot be placed is listed at the top of the "
                + "document. Listen to each voice before you trust its name.")
        }
        if lacksVoices {
            if lines.isEmpty {
                lines.append("The voices are separated, and the words are not transcribed again.")
            }
        } else if lines.isEmpty {
            lines.append("Language and number of people are the ones of last time. A recording "
                + "transcribed before \(Self.newWay) is transcribed again, in the way that leaves "
                + "less out. For a later one the result will be the same or very close.")
        } else if newLanguage == "auto" && newSpeakers == speakers {
            // Another number of people is the one change that leaves the older words alone
            // (pipeline.py, `_older_words_will_do`).
            lines.append("A recording transcribed before \(Self.newWay) is transcribed again "
                + "whatever its language, in the way that leaves less out.")
        }
        lines.append("If the file changed since, or the iPhone settings that apply to it, "
            + "everything is done again.")
        lines.append(documentChangedByHand
            ? "The document was corrected by hand after Scriba wrote it. A new one is written "
                + "without the corrections, and the corrected one is kept in the recording's "
                + "folder, under \u{201C}earlier\u{201D}."
            : "A new document is written in the place of the one you have now.")
        if namesNotSaved {
            lines.append("Names you typed and did not save are not in the document. Save them "
                + "first, so that they go with their voices.")
        }
        return lines
    }

    static let kept = "The recording is not touched. The document you have now stays until the "
        + "new one is written, also if you stop halfway. When the words are transcribed again, "
        + "the transcript and document from before are kept under \u{201C}earlier\u{201D}."

    /// The day the engine changed how it transcribes (recipes.py, `replaced`).
    static let newWay = "24 December 2026"

    /// For a recording in the queue that is finished already.
    static let alreadyDone = "This recording already has a document. If it was transcribed before "
        + "\(newWay), it is transcribed again from the start, unless this run is only for the "
        + "voices: to separate them for the first time, or for another number of people. The "
        + "transcript and document it replaces are kept in its folder, and so is a document you "
        + "corrected by hand."

    /// The same for one that went back in the queue to get the voices it does not have.
    static let onlyTheVoices = "This recording already has a document, with the words and not who "
        + "said them. This run separates the voices, and the words are not transcribed again unless "
        + "you choose another language. A document you corrected by hand is kept in its folder."
}

/// Whether a voice says so little that it may be the murmurs of somebody else. Alone in a
/// recording it cannot be: a message of ten seconds is one person who was brief.
func mayBeNobody(_ speaker: Speaker, among voices: Int) -> Bool {
    voices > 1 && speaker.speechSeconds < 25
}

/// Whether the voices of this job were separated and there was nobody. The engine writes
/// what it heard in diarization.json, and an empty list is an answer too.
func separationFoundNobody(in jobDir: String) -> Bool {
    let file = URL(fileURLWithPath: jobDir).appendingPathComponent("diarization.json")
    guard let data = try? Data(contentsOf: file),
          let heard = try? JSONSerialization.jsonObject(with: data) as? [Any] else { return false }
    return heard.isEmpty
}

/// What the panel says in place of the voices, for a recording that has none. Nil when the
/// job does not say why: a try that failed, or a run from a terminal without them.
///
/// The two reasons a job gives are from when the voices took a Hugging Face token. They are
/// still told, since the recording was made that way, and so is that it is over.
func voicesMissingText(_ why: String?) -> String {
    let reason: String
    if why == nil {
        reason = "The document has the words and not who said them. The voices were never "
            + "separated, or the last try did not go through. "
    } else {
        reason = "When this recording was transcribed, separating the voices took a Hugging Face "
            + "token, and "
            + (why == JobState.tokenRefused ? "Hugging Face refused it" : "there was none")
            + ", so the document has the words and not who said them. Scriba no longer needs one. "
    }
    return reason + "Put the recording back in the queue: the voices are separated, there is "
        + "nothing to set up, and the words are not transcribed again."
}
