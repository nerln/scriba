"""Paths, secrets and default settings for scriba."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path

APP_NAME = "scriba"

HOME = Path.home()
DATA_DIR = Path(os.environ.get("SCRIBA_HOME", HOME / ".scriba"))
VOICES_DIR = DATA_DIR / "voices"
JOBS_DIR = DATA_DIR / "jobs"
# Where the models are. Set as HF_HOME in scriba/__init__.py, before any library
# that reads it is imported; this name is for code that wants to look.
MODELS_DIR = Path(os.environ.get("HF_HOME", DATA_DIR / "models"))
SETTINGS_PATH = DATA_DIR / "settings.json"

KEYCHAIN_SERVICE = "scriba-hf-token"


def write_atomic(path: Path, data: str | bytes) -> None:
    """Write through a scratch file and rename.

    A process killed between opening a file and finishing it leaves a truncated
    file that the next run fails to parse, or worse, parses into something
    plausible. The rename is atomic, so a reader sees the old file or the new
    one and never half of either.
    """
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        if isinstance(data, bytes):
            tmp.write_bytes(data)
        else:
            tmp.write_text(data)
        tmp.replace(path)
    except BaseException:
        # Leave nothing behind. A half-written scratch file that nobody reads is
        # harmless right up to the moment somebody goes looking for why a job
        # folder is bigger than it should be.
        tmp.unlink(missing_ok=True)
        raise


# The output formats export.write_all knows how to write. Anything else in
# output_formats is a typo that would silently produce one file fewer.
KNOWN_FORMATS = {"source", "md", "txt", "srt", "vtt", "json"}


# --------------------------------------------------------------------------- #
# Hugging Face token: Keychain > env > legacy file
# --------------------------------------------------------------------------- #

def keychain_get(service: str = KEYCHAIN_SERVICE) -> str | None:
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", service, "-w"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except subprocess.CalledProcessError:
        return None
    except FileNotFoundError:  # non-macOS
        return None


def keychain_set(token: str, service: str = KEYCHAIN_SERVICE) -> None:
    subprocess.run(
        ["security", "add-generic-password", "-U", "-a", os.getlogin(),
         "-s", service, "-w", token],
        check=True, capture_output=True,
    )


def model_cache_problem() -> str | None:
    """Why the model cache cannot be used, or None if it can.

    The cache is where every model this tool downloads lives, and on a Mac with a
    small disk it is often a link to an external one. When that one is not
    plugged in the link points at nothing, and the first model to load fails.
    How it fails depends on which library gets there first: faster-whisper says
    "No such file or directory" about a folder nobody asked for, and pyannote,
    while its model came from there, said to log in to Hugging Face, which was
    not the problem. This runs before any of them and says the one true thing.
    """
    root = Path(os.environ.get("HF_HOME") or (HOME / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE") or (root / "hub"))
    if hub.is_dir():
        return None
    real = os.path.realpath(root)
    if Path(real).is_dir():
        return None                      # the hub folder is just not made yet
    if not root.is_symlink() and not root.exists():
        return None                      # a fresh machine: the first download makes it
    if real.startswith("/Volumes/"):
        volume = "/".join(real.split("/")[:3])
        return (f"The model cache is on {volume}, and that disk is not connected. "
                "The models that write the words live there, so nothing can run until it "
                "is: plug it in and try again. If the models should live on this "
                "Mac instead, set HF_HOME to a folder here and they will be "
                "downloaded once, about 6 GB.")
    return (f"The model cache at {root} does not exist and is not a folder that "
            "can be created. Set HF_HOME to a folder that is, or remove the link "
            "and let scriba make one.")


def hf_token() -> str | None:
    """The Hugging Face token, for a diarization model other than the one scriba comes with.

    Never hardcoded: Keychain first, then environment variables.
    """
    return (
        keychain_get()
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or None
    )


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

# The Audio Mix styles spatial.py can render; kept here so validate() needs no
# import of it.
AUDIO_MIX_STYLES = ("standard", "studio", "cinematic", "in-frame", "voices")

@dataclass
class Settings:
    # ASR
    # "whisperx" or "apple".
    #
    # whisperx is faster-whisper under ctranslate2, which on the CPU transcribes for
    # about as long as the recording lasts (see asr_device for Metal). "apple"
    # uses the on-device model macOS 26 ships, which runs on the Neural Engine and
    # took 3 seconds against 443 on the same 6m45s recording. Either way the word
    # boundaries come from the same forced aligner afterwards, because Apple's own
    # word ranges run one word into the next with no silence between them.
    backend: str = "whisperx"
    # "auto", "cpu" or "mps". Where the whisper decoder runs.
    #
    # For most of this project's life there was nothing to decide: ctranslate2, the
    # engine under faster-whisper, had no Metal backend, so a seven-minute recording
    # cost seven minutes of CPU on a machine with an idle GPU. Release 4.9.0 has one
    # (OpenNMT/CTranslate2#2077). With a build of that branch, before the release,
    # the reference recording went from 443 s to 80 s, 724 words against 725 and
    # the same text. ctranslate2's own "auto" stays on the CPU, so scriba asks the
    # library whether it has the backend and uses it if so: an install older than
    # 4.9.0 keeps doing exactly what it did before.
    asr_device: str = "auto"
    # "auto", "on" or "off". FlashAttention for whisper on Metal.
    #
    # It comes with OpenNMT/CTranslate2#2163, which is not in a release yet, so it
    # takes a build of that branch. "auto" asks for it when the installed
    # ctranslate2 shows it has it and the run is float16 on Metal, which is where
    # it was measured: about a third less time in the transcription stage, and a
    # few words per recording that come out differently (see asr._asr_flash).
    # "on" asks whatever the build shows. On "auto" it stays out of a transcript's
    # fingerprint, so a build that has it does not redo every recording; "on" and
    # "off" are in it, so the two can be compared without `--force asr`.
    asr_flash: str = "auto"
    # Whether whisper writes the times of each phrase while it decodes. On is what
    # keeps it from leaving sentences out (see asr.build_asr_options); off is what
    # scriba did until 24 December 2026, prompt included, kept so the two can be
    # measured against each other (tools/speech-coverage.py, tools/known-conversation.py).
    asr_timestamps: bool = True
    model: str = "large-v3"
    # "auto" and not "it": a language pinned by default is the most expensive defect
    # this pipeline can have. Whisper does not fail on the wrong language, it
    # translates by ear and produces invented text that looks correct.
    language: str = "auto"
    compute_type: str = "int8"
    batch_size: int = 8
    threads: int = 0                   # 0 = auto (the fast cores)
    align: bool = True                 # forced alignment for per-word timestamps

    # anti-hallucination (see notes in asr.py)
    beam_size: int = 5
    temperature_fallback: bool = True
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float | None = 2.4
    log_prob_threshold: float = -1.0
    # How sure the detector has to be that somebody is speaking before whisper gets to
    # hear it, and how unsure before it stops. What it turns away is never transcribed
    # and nothing says so. Until 25 December 2026 these were whisperX's 0.500 and 0.363,
    # which left out people across the table.
    #
    # Measured against what scriba did before, together with asr_timestamps. On 996 known
    # Spanish words with 513 s of real noise between them, missing words went from 31 to 5
    # and added ones from 3 to 5; asr_timestamps alone left 8 missing and added 5. On three
    # recordings never used for tuning, speech with no words over it went from 16.9% to
    # 11.3%, and none came out worse.
    vad_onset: float = 0.25
    vad_offset: float = 0.15
    initial_prompt: str | None = None
    hotwords: list[str] = field(default_factory=list)

    # diarization
    diarize: bool = True
    min_speakers: int | None = None
    max_speakers: int | None = None
    # "auto", "mps" or "cpu". "auto" picks Metal when the machine has it.
    #
    # Metal was off by default here for a while, on the strength of
    # pyannote-audio#1337, which reports wrong timestamps under MPS and was closed
    # with no fix. Measured instead of assumed, on pyannote 4.0.7 with
    # community-1 on an M4: 36s against 226s, and the two outputs are identical.
    # Same 165 turns, same labels, and every start and end matching to the
    # millisecond. The report does not reproduce on this combination.
    #
    # One file on one machine is not proof for every machine, so `cpu` stays
    # reachable, and the engine says which device it used on every run. If a
    # transcript ever comes out with one speaker owning the whole recording, that
    # is the shape #1337 describes: set this to "cpu" and compare.
    diarize_device: str = "auto"

    # Recordings from an iPhone. One made with Spatial Audio (Voice Memos .qta,
    # Camera .mov) can be heard through Apple's Audio Mix, as Voice Memos does with
    # Studio Voice: "studio" pushes the room and its echo down and keeps the
    # voices near the phone. "off" reads the stereo track the phone wrote beside
    # the spatial one, as before. The intensity is Studio Voice's slider, 0 to 1;
    # None takes the value the phone stored. See spatial.py.
    audio_mix: str = "off"
    audio_mix_intensity: float | None = None
    # A layered Voice Memos recording holds two takes, the second recorded over
    # the first. They are mixed as the Layer Mix slider does: 0 is the first
    # layer alone, 1 the second alone, 0.5 both evenly.
    layer_mix: float = 0.5

    # Voice matching. These thresholds are not gospel, they are a starting point to
    # calibrate on YOUR recordings. The honest way to do it: annotate three or four
    # conversations by hand, look at where the same-person and different-person
    # similarity distributions cross, and put the threshold at that crossing.
    # Twenty minutes of annotated audio tells you more than any published number,
    # and for diarization in Italian there is no published number to argue with.
    voice_match_threshold: float = 0.75      # at or above this, the name assigns itself
    voice_suggest_threshold: float = 0.55    # between the two: it suggests, it does not decide
    voice_match_margin: float = 0.05         # minimum gap from the runner-up candidate
    voice_min_speech_sec: float = 8.0        # minimum speech before trusting the voice print

    # output
    output_formats: list[str] = field(
        default_factory=lambda: ["source", "md", "json", "srt", "vtt", "txt"]
    )
    timestamp_every: int = 0                 # 0 = timestamp on every turn

    def validate(self) -> None:
        """Reject values that would break something later, quietly and permanently.

        Every check here stands for a way the tool used to accept nonsense and then
        misbehave a long way from the cause. A threshold of 5 is silently stored, and
        from then on the voice registry never matches anyone again, with no error to
        connect the two. `output_formats` given as a string makes write_all iterate
        over its characters and produce no files at all, after the eight minutes of
        transcription have already been spent. A non-numeric speaker count crashes
        inside pyannote, again after the transcription.
        """
        problems: list[str] = []

        def numeric(name: str) -> bool:
            v = getattr(self, name)
            return isinstance(v, (int, float)) and not isinstance(v, bool)

        for field_name in ("voice_match_threshold", "voice_suggest_threshold",
                           "voice_match_margin"):
            v = getattr(self, field_name)
            if not numeric(field_name) or not -1.0 <= float(v) <= 1.0:
                problems.append(f"{field_name}={v!r}: cosine similarity lives in [-1, 1]")
        # Only compare once both sides are known to be numbers. Comparing them
        # anyway raised TypeError from inside a method whose whole job is to
        # raise a readable ValueError, and since nearly every command starts with
        # Settings.load(), one null hand-edited into settings.json took the tool
        # down with a traceback instead of naming the field.
        if (numeric("voice_suggest_threshold") and numeric("voice_match_threshold")
                and self.voice_suggest_threshold > self.voice_match_threshold):
            problems.append(
                f"voice_suggest_threshold ({self.voice_suggest_threshold}) is above "
                f"voice_match_threshold ({self.voice_match_threshold}), so the zone "
                "that suggests a name sits above the zone that applies one")

        for field_name in ("min_speakers", "max_speakers"):
            v = getattr(self, field_name)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                problems.append(f"{field_name}={v!r}: a speaker count is a whole number, 1 or more")
        if (isinstance(self.min_speakers, int) and isinstance(self.max_speakers, int)
                and not isinstance(self.min_speakers, bool)
                and self.min_speakers > self.max_speakers):
            problems.append(f"min_speakers ({self.min_speakers}) is above "
                            f"max_speakers ({self.max_speakers})")

        if not isinstance(self.output_formats, list) or not self.output_formats:
            problems.append(f"output_formats={self.output_formats!r}: expected a list of names")
        else:
            unknown = [f for f in self.output_formats if f not in KNOWN_FORMATS]
            if unknown:
                problems.append(f"output_formats: {', '.join(unknown)} "
                                f"(known: {', '.join(sorted(KNOWN_FORMATS))})")

        if not isinstance(self.hotwords, list):
            problems.append(f"hotwords={self.hotwords!r}: expected a list of words")
        if self.backend not in ("whisperx", "apple"):
            problems.append(f"backend={self.backend!r}: expected whisperx or apple")
        if self.asr_device not in ("auto", "cpu", "mps"):
            problems.append(f"asr_device={self.asr_device!r}: expected auto, cpu or mps")
        if not isinstance(self.asr_timestamps, bool):
            problems.append(f"asr_timestamps={self.asr_timestamps!r}: expected true or false")
        # Read in the middle of the decoding since `asr.is_loop`: text in its place would
        # come out as a TypeError after the model is loaded and the first batch is done.
        if self.compression_ratio_threshold is not None and (
                not numeric("compression_ratio_threshold") or self.compression_ratio_threshold < 1.5):
            problems.append(f"compression_ratio_threshold={self.compression_ratio_threshold!r}: "
                            "expected 1.5 or more (ordinary speech reaches 1.9), or null "
                            "to never decode twice")
        if self.asr_flash not in ("auto", "on", "off"):
            problems.append(f"asr_flash={self.asr_flash!r}: expected auto, on or off")
        if self.diarize_device not in ("auto", "cpu", "mps"):
            problems.append(f"diarize_device={self.diarize_device!r}: expected auto, cpu or mps")
        if self.audio_mix not in ("off", *AUDIO_MIX_STYLES):
            problems.append(f"audio_mix={self.audio_mix!r}: expected off or one of "
                            f"{', '.join(AUDIO_MIX_STYLES)}")
        for field_name in ("audio_mix_intensity", "layer_mix"):
            v = getattr(self, field_name)
            if v is not None and (not numeric(field_name) or not 0.0 <= float(v) <= 1.0):
                problems.append(f"{field_name}={v!r}: a slider position, from 0 to 1")
        if self.voice_min_speech_sec < 0:
            problems.append(f"voice_min_speech_sec={self.voice_min_speech_sec}: cannot be negative")

        if problems:
            raise ValueError("settings out of range:\n  " + "\n  ".join(problems))

    @classmethod
    def load(cls) -> "Settings":
        if SETTINGS_PATH.exists():
            try:
                raw = json.loads(SETTINGS_PATH.read_text())
                if not isinstance(raw, dict):
                    raise ValueError("it does not hold settings")
            except ValueError as exc:
                # "Expecting value: line 1 column 1 (char 0)" was all anybody was told.
                raise ValueError(
                    f"The settings file {SETTINGS_PATH} is damaged and cannot be read "
                    f"({exc}). Move it somewhere else and try again: scriba then uses its "
                    "default settings.") from exc
            known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            # The main output format was once named after the tool it was written
            # for. Renaming it would turn every stored settings file into a hard
            # error about an unknown format, so translate it instead.
            formats = known.get("output_formats")
            if isinstance(formats, list):
                known["output_formats"] = ["source" if f == "notebooklm" else f
                                           for f in formats]
            s = cls(**known)
            s.validate()
            return s
        return cls()

    def save(self) -> None:
        self.validate()
        ensure_dirs()
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))


def ensure_dirs() -> None:
    for d in (DATA_DIR, VOICES_DIR, JOBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    # Only when it is ours. An HF_HOME somebody else set may point at a disk
    # that is not here, and making a folder in its place would hide that.
    if MODELS_DIR == DATA_DIR / "models":
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
