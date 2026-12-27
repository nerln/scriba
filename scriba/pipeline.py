"""The orchestrator: from an audio file to a readable source document.

A job is a folder under ~/.scriba/jobs/<slug>/ holding all intermediate state.
That is deliberate: the phases cost minutes of CPU, and redoing only the name
attribution without re-transcribing is the normal case, not the exception.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import zipfile
import re
import shutil
import signal
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import (audio, awake, conversations, diarize, earlier, export, lang, naming, recipes,
               relabel, spatial, stage)
from .config import JOBS_DIR, Settings, ensure_dirs, hf_token, model_cache_problem, write_atomic
from .jobs import (RUNNING_NOTE, counts_behind, diar_fingerprint, has_documents, process_start,
                   running_pid, save_state)
from .voices import VoiceRegistry, cosine, name_key, print_origin

Reporter = Callable[[str], None]



# Machine-readable error markers.
#
# The macOS app has to tell "this model needs a token" apart from any other
# failure, so it can say something useful instead of dumping a stack trace. It used
# to do that by matching a phrase from the human message. That broke silently the
# moment the sentence was reworded, on an error path no test exercises. A marker is
# ugly in a terminal and impossible to break by accident; prose is the opposite.
ERR_NO_TOKEN = "[scriba:error:hf-token]"
# The general one: printed once per failed file, on its own line, when the
# environment says an application is reading the output (SCRIBA_MARKERS=1). In a
# terminal it is not printed at all. The app used to have nothing to quote but
# the exit code, because the readable message above it was six lines up in a log
# it only kept the tail of.
ERR_MARK = "[scriba:error]"

# The transcription stage, as the module:function stage.call runs in a child
# process (stage.py says why it is not run here).
ASR_STAGE = "scriba.asr:transcribe_to_file"

# What the state keeps about speech that has no words over it (Job._measure_coverage).
COVERAGE = ("untranscribed_seconds", "speech_seconds", "untranscribed_gaps")

# Names waiting for the voices to be separated again, with where each voice spoke.
HELD_NAMES = "names-held.json"
# What the state says about voices by label. A label means something only inside one
# separation, so all of it goes together when there is another one.
BY_LABEL = ("typed", "names", "refused", "names_unplaced", "matches", "separation")


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s-]", "", text).strip()
    text = re.sub(r"[\s_-]+", "-", text)
    return text.lower() or "recording"


def _path_key(path: Path | str) -> str:
    """A path as the Mac compares it: neither case nor the spelling of an accent counts."""
    return unicodedata.normalize("NFC", str(path)).casefold()


def _folder_slug(source: Path) -> str:
    """The name every job folder had at first: the file name, and the folder it is in.

    `slugify` drops the punctuation and the extension was never in it, so `Memo 1.m4a`,
    `Memo (1).m4a` and `Memo 1.mov` in one folder were one job. Only looked up now.
    """
    digest = hashlib.sha1(str(source.parent).encode()).hexdigest()[:6]
    return f"{slugify(source.stem)}-{digest}"


def source_fingerprint(source: Path) -> str | None:
    """Identifies the source audio well enough to notice it was replaced. None when it is gone.

    Size and modification time, not a content hash: hashing a 200 MB file on
    every run to catch a rare mistake is the wrong trade. This misses an edit
    that preserves both, which no recording app does.
    """
    try:
        st = source.stat()
    except OSError:
        return None
    return f"{st.st_size}:{st.st_mtime_ns}"


def _is_job_of(folder: Path, source: Path) -> bool:
    """Whether an existing job folder is this recording's."""
    if not folder.is_dir():
        return False
    try:
        state = json.loads((folder / "state.json").read_text())
        owner = state.get("source")
    except (OSError, ValueError, AttributeError):
        state, owner = {}, None
    if not owner:
        return True  # from before the source was written down, and nothing says otherwise
    if _path_key(owner) == _path_key(source):
        # Two files, on a disk where case counts.
        return owner == str(source) or not (source.exists() and Path(owner).exists()) \
            or os.path.samefile(owner, source)
    # The folder was shared, or the file was renamed to a name with the same slug. What
    # is in it was made from one file, and the state says which.
    made_from = state.get("source_fingerprint")
    return bool(made_from) and made_from == source_fingerprint(source) \
        and made_from != source_fingerprint(Path(owner))


def job_slug(source: Path) -> str:
    """Working folder name: readable, and one for each recording.

    The suffix fingerprints the whole path. With the file name alone, a `Recording 38.m4a`
    on the Desktop and another under ~/Library/CloudStorage would land in the same job
    folder, and the second would silently reuse the transcript of the first.

    A recording that has a folder from before (`_folder_slug`) keeps it, as long as the
    folder is its own: the state in it names the file.

    Move the source file to another folder and the slug changes with it: the old
    job is orphaned and the work is redone. That is the honest trade for having
    the folder in the name at all.
    """
    old = _folder_slug(source)
    if _is_job_of(JOBS_DIR / old, source):
        return old
    digest = hashlib.sha1(_path_key(source).encode()).hexdigest()[:6]
    slug = name = f"{slugify(source.stem)}-{digest}"
    n = 1
    while (JOBS_DIR / name).exists() and not _is_job_of(JOBS_DIR / name, source):
        n += 1
        name = f"{slug}-{n}"
    return name

def as_on_disk(source: Path) -> Path:
    """The same recording, in the capitals the disk has for it.

    A Mac opens `~/downloads/x.m4a` and `~/Downloads/x.m4a` as one file, and they gave
    two job folders: the app and a terminal could transcribe one recording at the same
    time without either being told. Only the capitals and the spelling of an accent are
    taken from the disk. A recording that has a folder with the old kind of name, which
    did depend on the capitals, under the spelling given, keeps it with all that is in it.
    """
    if _is_job_of(JOBS_DIR / _folder_slug(source), source):
        return source
    try:
        # O_EVTONLY asks about a file without asking for its contents, which for one
        # held by a cloud service would mean downloading it.
        fd = os.open(source, os.O_EVTONLY)
        try:
            raw = fcntl.fcntl(fd, fcntl.F_GETPATH, b"\0" * 1024)
        finally:
            os.close(fd)
        real = os.fsdecode(raw.split(b"\0", 1)[0])
    except (OSError, AttributeError):
        return source       # not there, or not a Mac
    return Path(real) if _path_key(real) == _path_key(source) else source


@dataclass
class JobResult:
    job_dir: Path
    outputs: list[Path]
    language: str
    speakers: list[str]
    names: dict[str, str]
    unresolved: list[str]
    dossier_path: Path
    duration: float


def _diar_fingerprint_of(min_speakers: int | None, max_speakers: int | None,
                         device: str) -> str:
    """What decides the diarization: a function of its inputs, so they can be guessed back."""
    return diar_fingerprint(diarize.DIARIZATION_MODEL, min_speakers, max_speakers, device)


def _bare(letter: str) -> set[str]:
    """A letter as it is typed in a hurry: without its accent, its capital, or both."""
    plain = "".join(c for c in unicodedata.normalize("NFD", letter)
                    if not unicodedata.combining(c))
    return {letter, plain, letter.lower(), plain.lower()}


def _richer(new: str, old: str) -> bool:
    """Whether `new` is `old` with accents or capitals it did not have, and without losing
    any. All in capitals is the caps lock and says nothing about the name."""
    return (new != old and len(new) == len(old) and not (new.isupper() and not old.isupper())
            and all(b in _bare(a) for a, b in zip(new, old)))


def _as_turns(dia: diarize.Diarization) -> list[relabel.Turn]:
    return [(t.start, t.end, t.speaker) for t in dia.turns]


def _savez_atomic(path: Path, **arrays) -> None:
    """np.savez through the same rename as everything else.

    An interrupted run left a truncated archive, and the next `scriba name` died
    inside np.load with a BadZipFile instead of saying the job has no speakers
    yet. The sibling turns.json two lines away was already atomic.
    """
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    write_atomic(path, buf.getvalue())


class Job:
    def __init__(self, source: Path, settings: Settings | None = None,
                 *, report: Reporter | None = None, folder: Path | None = None,
                 as_given: bool = False):
        """`folder` opens a job by its folder, for what needs no audio.

        Naming the voices and writing the documents again work from the cache, and most
        recordings are moved once they are transcribed. `source` is then where the
        recording was, and it may not be there.

        `as_given` says that the caller's choices are all there is, and that an automatic
        language or no head count is one of them. The app says this: its row shows
        "Detect automatically" and has to mean it. A command that leaves an option out
        says nothing about it, and what the recording was told before still holds.
        """
        ensure_dirs()
        self.as_given = as_given
        self.source = as_on_disk(Path(source).expanduser().resolve())
        if folder is None and not self.source.exists():
            # Worded, because the bare path is what reached the screen: a queued
            # recording moved or unmounted before its turn failed with nothing
            # but its old location as the explanation.
            raise FileNotFoundError(
                f"{self.source.name} is no longer at {self.source.parent}. "
                "It was moved, renamed or its disk is not connected.")
        # Refuse before creating anything. The folder used to be made first, so
        # pointing this at a README left a job directory named after it, listed
        # for ever as state "nothing" until somebody ran prune.
        if folder is None and (self.source.is_dir() or not audio.is_audio(self.source)):
            raise ValueError(
                f"{self.source.name} is not an audio or video file. "
                f"Extensions it knows: {', '.join(sorted(audio.AUDIO_EXTS))}")
        self.s = settings or Settings.load()
        self.report: Reporter = report or (lambda m: print(f"[scriba] {m}"))
        self.dir = folder or JOBS_DIR / job_slug(self.source)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.wav = self.dir / "audio16k.wav"
        self._recipe: str | None = None
        # This run goes on without the voices, for want of a token.
        self._no_token = False
        self.state_path = self.dir / "state.json"
        self.state: dict[str, Any] = self._read_state()
        # Say which file this is before anything can fail. The source used to be
        # written only after the audio was converted, so a run that stopped
        # before that, on a video with no audio track or a missing ffmpeg, left
        # a folder the list could only name by its slug.
        if folder is None and self.state.get("source") != str(self.source):
            self.state["source"] = str(self.source)
            self._save_state()
        if not as_given:
            self.s = self._with_remembered_speaker_counts(self.s)

    # ------------------------------------------------------------------ util
    def _read_state(self) -> dict[str, Any]:
        """The state of this job, or a sentence naming the file that cannot be read.

        Not an empty state in its place: the next save would write it over the names
        and the choices that may still be in the damaged file.
        """
        if not self.state_path.exists():
            return {}
        try:
            state = json.loads(self.state_path.read_text())
            if not isinstance(state, dict):
                raise ValueError("it does not hold the state of a recording")
        except ValueError as exc:
            raise ValueError(
                f"What scriba keeps about {self.source.name} is damaged: {self.state_path} "
                f"cannot be read ({exc}). Move that file out of its folder and run the "
                "recording again.") from exc
        return state

    def _save_state(self) -> None:
        save_state(self.dir, self.state)

    def _with_remembered_speaker_counts(self, s: Settings) -> Settings:
        """The speaker counts an earlier run was given, when this caller gives none.

        "People in the room: 2" is the one thing the app asks for before a run, and
        it was kept only inside the diarization fingerprint, where nothing can read
        it back. `scriba name` (the app's Save) and "Put it back in the queue" both
        build a Job with no count, so the fingerprint no longer matched and a
        finished recording was diarized again from scratch, minutes of work, with a
        different number of voices possible and the typed names then applied to
        whoever got the labels.

        A caller that gives either bound is heard as it is, and the bounds are never
        mixed with the remembered ones. The Settings is copied, not changed: one is
        shared by every file of a batch.

        A folder made before the count was stored has none to read. The fingerprint
        still holds it, as a hash of the count with the model and the device, so the
        counts a person could have given can be tried against it
        (`counts_behind`), and the one that matches is kept like any
        other.
        """
        counts = self.state.get("speaker_counts")
        if s.min_speakers is not None or s.max_speakers is not None:
            return s
        if not counts and not self.state.get("diar_fingerprint"):
            return s
        recorded = self.state.get("source_fingerprint")
        if recorded is not None and recorded != self._source_fingerprint():
            return s  # different audio at the same path: the count was about the old one
        if not counts:
            counts = counts_behind(self.state["diar_fingerprint"], diarize.DIARIZATION_MODEL)
            if not counts:
                return s
            self.state["speaker_counts"] = counts
            self._save_state()
        return replace(s, min_speakers=counts.get("min"), max_speakers=counts.get("max"))

    # A run in progress leaves a note in its folder saying so, with its process
    # id. Without it a job being transcribed from a terminal was listed by the
    # app as "started and produced nothing", which is the description of a
    # failure, for as long as the run lasted. The note is removed when the run
    # ends, by success, failure or a Stop (`_release_on_sigterm`); one left behind
    # by a crash names a process that no longer exists, and `jobs.running_pid`
    # treats that as no note at all.
    #
    # It also says when the process started. A note that outlives its run (a
    # SIGKILL, a power cut) names a pid that macOS will give to some other process
    # in time, and that process, alive, made every later run of the job refuse.
    # The start time tells the two apart. None when `ps` could not say, which
    # reads the same as a note from before this field.
    def _claim(self) -> None:
        note = json.dumps(
            {"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds"),
             "process_started": process_start(os.getpid())})
        # Looked at again with the folder locked: two runs started together both found
        # no note and both went on. The lock is held for the look and the write alone,
        # and a file system that has no locks is as it was.
        folder = os.open(self.dir, os.O_RDONLY)
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(folder, fcntl.LOCK_EX)
            self._refuse_if_running()
            write_atomic(self.dir / RUNNING_NOTE, note)
        finally:
            os.close(folder)

    def _names_as_saved(self) -> None:
        """What the folder says about the voices now that nobody else may change it.

        The state was read when the job was opened. A name saved between that moment and
        the claim was written over by the first thing the run saved.
        """
        on_disk = self._read_state()
        # `written` too: the documents that save wrote were taken for edited by hand.
        for key in (*BY_LABEL, "written", "take_back"):
            if key in on_disk:
                self.state[key] = on_disk[key]
            else:
                self.state.pop(key, None)

    def _release(self) -> None:
        try:
            (self.dir / RUNNING_NOTE).unlink()
        except FileNotFoundError:
            pass

    def _release_on_sigterm(self) -> Callable[[], None]:
        """Take the note away when the app's Stop arrives; return the function that undoes it.

        A Stop sends SIGTERM, and Python's answer to that is to die on the spot,
        past the `finally` that removes the note. Every Stop left one behind. In
        a stage the handler in stage.py runs first, stops the child, and hands the
        signal on to this one by restoring it and sending it again.

        Then the process dies as the signal would have killed it, so the app still
        tells a Stop from a failure by how the process ended. No `failed` is
        written: nothing failed.
        """
        if signal.getsignal(signal.SIGTERM) is signal.SIG_IGN:
            return lambda: None  # somebody chose to ignore it, and so does the run

        def on_term(signum: int, frame: Any) -> None:
            self._stop_converters()
            self._release()
            signal.signal(signum, previous if previous is not None else signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        try:
            previous = signal.signal(signal.SIGTERM, on_term)
        except ValueError:
            return lambda: None  # not the main thread, where signals cannot be set
        return lambda: signal.signal(signal.SIGTERM,
                                     previous if previous is not None else signal.SIG_DFL)

    def _stop_converters(self) -> None:
        """Stop what this process is running for the audio, and drop what it had written.

        A Stop reaches this process alone. ffmpeg went on to the end of the recording
        with nobody waiting for it, holding the app's pipe open, and left a copy of 2 MB
        a minute behind. Only the scratch names: a finished `audio16k.wav` is a stage
        that is done. The transcription has its own process and stage.py stops it.
        """
        try:
            subprocess.run(["/usr/bin/pkill", "-TERM", "-P", str(os.getpid())],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError):
            pass
        for scratch in ("audio16k.wav.part", "audio-mix.wav.part", "audio-mix.wav"):
            (self.dir / scratch).unlink(missing_ok=True)

    # ------------------------------------------------------- cache validity
    #
    # Every stage here caches to disk, and until now nothing checked that the cache
    # still described the file in front of it. Three ways that went wrong, all of
    # them producing a finished document that looked right:
    #
    #   Record over a memo, keep the name. The job folder is keyed on the path, so
    #   the second run said "reusing the cache" and wrote out the first recording's
    #   words under the second recording's date.
    #
    #   Change the model, the language, the hotwords. Nothing re-ran, because the
    #   cached transcript carried no record of what produced it.
    #
    #   Ask the app to redo a job in a different language. The state flipped, the
    #   text did not, and the header then announced a language the words were not in.
    #
    # Both fingerprints below are cheap and are checked on every run.

    def _source_fingerprint(self) -> str:
        # A recording that is not there any more has not changed either. Only a job
        # opened by its folder gets here without one.
        return source_fingerprint(self.source) or str(self.state.get("source_fingerprint") or "")

    def _asr_fingerprint(self) -> str:
        """The settings that decide what the transcript says, and the recipe in use."""
        return recipes.fingerprint(self.s, self.state.get("language"))

    def _older_recipe(self) -> bool:
        """Whether the words on disk were made the way scriba made them before today's.

        That is what leaves sentences out, and running the recording again would hear
        more. Another model or one more hotword is not an older way (`recipes.made_by`
        says neither), and a document is often written again by a command that was not
        given the options of the run.
        """
        try:
            transcript = json.loads((self.dir / "transcript.json").read_text())
        except (OSError, ValueError):
            return False
        made = recipes.made_by(transcript, self.state.get("asr_fingerprint"), self.s,
                               self.state.get("language"))
        return made is not None and made is not recipes.in_use(self.s)

    def _diar_fingerprint(self) -> str:
        return _diar_fingerprint_of(self.s.min_speakers, self.s.max_speakers,
                                    self.s.diarize_device)

    def _drop_stale_cache(self) -> None:
        """If the source changed, everything derived from it is wrong. Say so, then go."""
        current = self._source_fingerprint()
        recorded = self.state.get("source_fingerprint")
        if recorded is None or recorded == current:
            self.state["source_fingerprint"] = current
            return

        self.report("the source file changed since this job was last run, "
                    "so the cached transcript belongs to different audio. Redoing it.")
        # A copy or a restore gives a file another date and leaves its size as it was, and
        # then it is most likely the same conversation. The names are set aside, and go
        # back only on voices that sound the same: two WAVs of one length weigh the same.
        same_size = recorded.split(":")[0] == current.split(":")[0]
        if same_size:
            self._hold_names(same_audio=False)
        elif typed := self._typed():
            self.report("names: " + ", ".join(sorted(set(typed.values()))) + " were given "
                        "to the voices of the earlier audio and are not put on this one")
        # The pages of `scriba conversations` are not written again by a run, so they
        # would stay beside the new document as if they were about it. Before the rest is
        # forgotten, which takes the index out of a folder that stays.
        earlier.put_away(self.dir, self.dir / "output" / "conversations", self.report)
        self._forget_derived()
        if not same_size:
            (self.dir / HELD_NAMES).unlink(missing_ok=True)
        self.state["source_fingerprint"] = current
        self._save_state()

    def _refuse_other_audio(self) -> None:
        """Say no to writing about words and voices that came from another file.

        `run` notices and starts over. `name` and `export` never looked: the words of one
        recording came out under the title of another, and the name typed there was
        filed on a voice that was not in it.
        """
        made_from = self.state.get("source_fingerprint")
        if made_from is not None and made_from != self._source_fingerprint():
            raise ValueError(
                f"What is cached here was not made from {self.source.name} as it is now: "
                "the file has changed since, or another recording used this folder. "
                "Transcribe it first with `scriba run`.")

    def _forget_derived(self) -> None:
        """Drop the audio and everything heard in it, keeping who the job is for.

        The words and the document are copied first. When the recording was replaced
        they are all that is left of the one before.
        """
        earlier.keep_version(self.dir, self.report)
        for name in ("audio16k.wav", "transcript.json", "diarization.json",
                     "embeddings.npz", "turns.json", "words.json", "verification.json",
                     *(p.name for p in self.dir.glob("second-opinion-*.json"))):
            (self.dir / name).unlink(missing_ok=True)
        # The clips `scriba conversations` cut, and what was heard in them.
        shutil.rmtree(self.dir / "conversations", ignore_errors=True)
        # The index alone: it is what the document reads to say which stretches are in
        # another language, and those stretches were of the old audio.
        (self.dir / "output" / "conversations" / "conversations.json").unlink(missing_ok=True)
        for stale in ("language", "language_note", "language_confidence",
                      "language_agreement", "language_strength",
                      "language_samples", "word_level", "duration",
                      "asr_fingerprint", "diar_fingerprint", "speaker_counts",
                      *COVERAGE,
                      # Speaker labels are positional. Keeping the old mapping
                      # over new audio meant run() reapplied the previous
                      # conversation's names to whoever happens to be SPEAKER_00
                      # this time, and produced a finished document saying so.
                      *BY_LABEL):
            self.state.pop(stale, None)

    def _audio_recipe(self) -> str:
        """How the audio is made from the source, as one string a cache can compare.

        "plain" for what ffmpeg converts as it is; "studio@1.00" for Apple's Audio
        Mix rendered from a Spatial Audio track; "layers@0.50" for a layered Voice
        Memos recording mixed down. A different recipe is different audio, and
        every word heard in it has to be heard again.
        """
        if self._recipe is not None:
            return self._recipe
        recipe = "plain"
        suffix = self.source.suffix.lower()
        if self.s.audio_mix != "off" and suffix in spatial.SUFFIXES:
            found = spatial.info(self.source)
            if found.get("spatial") and found.get("supported"):
                intensity = self.s.audio_mix_intensity
                if intensity is None:
                    intensity = float(found.get("default_intensity", 0.5))
                recipe = f"{self.s.audio_mix}@{intensity:.2f}"
            elif found.get("spatial"):
                self.report("audio: this Mac cannot render Audio Mix, so the stereo "
                            "track is read as it is")
            elif found.get("why"):
                self.report(f"audio: Audio Mix cannot run here, {found['why']}")
            else:
                self.report("audio: no Spatial Audio in this recording, so there is "
                            "no Audio Mix to render")
        if recipe == "plain" and suffix == ".qta" and len(audio.layers(self.source)) > 1:
            recipe = f"layers@{self.s.layer_mix:.2f}"
        self._recipe = recipe
        return recipe

    def _recipe_changed(self) -> bool:
        return self.wav.exists() \
            and self.state.get("audio_recipe", "plain") != self._audio_recipe()

    def _drop_changed_recipe(self) -> None:
        if not self._recipe_changed():
            return
        self.report(f"audio: made as {self.state.get('audio_recipe', 'plain')} last time and "
                    f"as {self._audio_recipe()} now, so the audio and everything heard in it "
                    "is done again.")
        # The same conversation, only mixed another way: whoever was named is still there.
        self._hold_names()
        self._forget_derived()
        self._save_state()

    def _cache(self, key: str, path: Path, produce: Callable[[], Any],
               load: Callable[[Path], Any], dump: Callable[[Any, Path], None],
               *, force: bool) -> Any:
        if path.exists() and not force:
            self.report(f"{key}: reusing the cached result")
            return load(path)
        value = produce()
        dump(value, path)
        return value

    # ---------------------------------------------------------------- phases
    def prepare_audio(self, *, force: bool = False) -> Path:
        info = audio.probe(self.source)

        # A video with no audio track is a plausible mistake, and ffmpeg reports it as
        # "Error opening output files: Invalid argument", which says nothing about the
        # actual problem.
        if info.sample_rate == 0 and info.channels == 0:
            if audio._ffprobe() is None:
                # Nobody looked: with no ffprobe, `probe` answers zeros, and a file that
                # plays fine was said to have no audio.
                raise audio.FFmpegMissing(
                    "ffmpeg is not installed, or is not where scriba looks for it, so no "
                    "recording can be read. Install it with `brew install ffmpeg` and try "
                    "again.")
            raise RuntimeError(f"{self.source.name} has no audio track.")
        if info.duration <= 0:
            raise RuntimeError(f"{self.source.name} contains no audio.")

        if self.wav.exists() and not force:
            # A WAV from a run that was interrupted opens and decodes like any other,
            # it is simply shorter. Comparing it against the source is the only way to
            # tell, and everything downstream believes whatever this file says.
            cached = audio.probe(self.wav).duration
            if info.duration > 0 and abs(cached - info.duration) > info.duration * 0.01:
                self.report(f"audio: the prepared copy is {cached:.0f}s against "
                            f"{info.duration:.0f}s of source, so it is a leftover from "
                            "an interrupted run. Converting again.")
                force = True
            else:
                self.report("audio: already prepared")
                self._refuse_digital_silence()
                return self.wav

        recipe = self._audio_recipe()
        if recipe.startswith(spatial.STYLES):
            style, intensity = recipe.split("@")
            self.report(f"audio: rendering Apple's Audio Mix ({style}, intensity "
                        f"{intensity}) from the Spatial Audio track")
            mixed = spatial.render(self.source, self.dir / "audio-mix.wav",
                                   style, float(intensity))
            try:
                audio.prepare(mixed, self.wav)
            finally:
                mixed.unlink(missing_ok=True)
        else:
            self.report("audio: converting to 16 kHz mono WAV, normalizing the level"
                        + (", both layers mixed" if recipe.startswith("layers") else ""))
            audio.prepare(self.source, self.wav, layer_mix=self.s.layer_mix)
        self.state["audio_recipe"] = recipe

        when, when_source = audio.recorded_at(info)
        self.state["duration"] = info.duration
        self.state["source"] = str(self.source)
        self.state["codec"] = info.codec
        self.state["recorded"] = when.isoformat() if when else None
        self.state["recorded_source"] = when_source
        if info.memo_uuid:
            self.state["memo_uuid"] = info.memo_uuid
        if info.device:
            self.state["device"] = info.device
        self._save_state()
        self._refuse_digital_silence()
        return self.wav

    def _refuse_digital_silence(self) -> None:
        # Here, before the language guess: on nothing at all it still answers, with
        # the warning an unsure but real recording gets, and every stage after it
        # writes documents with nothing in them. On the cached copy too, or the
        # second run of a silent file would go through where the first stopped.
        if audio.is_digital_silence(self.wav):
            raise RuntimeError(
                f"{self.source.name} is digital silence: every sample is zero, so "
                "nothing reached the recorder and there is nothing to transcribe. A "
                "recording made in Scriba comes out like this when the app was built "
                "without the audio-input entitlement: the microphone permission is "
                "granted and it hands over silence.")

    def detect_language(self, *, force: bool = False) -> str:
        if self.s.language and self.s.language != "auto":
            self.state["language"] = self.s.language
            self.state["language_note"] = lang.BY_HAND
            # An earlier guess was about the question a person has now answered.
            for stale in ("language_confidence", "language_agreement",
                          "language_strength", "language_samples"):
                self.state.pop(stale, None)
            self._save_state()
            return self.s.language
        if self.state.get("language") and not force:
            return self.state["language"]

        self.report("language: sampling the file at 5 points")
        guess = lang.detect(self.wav)
        self.state["language"] = guess.language
        self.state["language_confidence"] = guess.confidence
        self.state["language_agreement"] = guess.agreement
        self.state["language_strength"] = guess.strength
        self.state["language_note"] = guess.note
        self.state["language_samples"] = guess.samples
        self._save_state()
        flag = "" if guess.reliable else "  ⚠️  "
        # The note can itself contain commas, so it goes in brackets. A second colon
        # would read badly against the "language:" prefix the app matches on.
        # Both halves, because one number cannot say which of them is low. A file
        # every window agreed on, weakly, and a file the windows split on read the
        # same when the two are multiplied together first.
        self.report(f"language:{flag} {guess.language} "
                    f"({guess.agreement:.0%} of the windows, "
                    f"model {guess.strength:.0%} sure) [{guess.note}]")
        return guess.language

    def _older_words_will_do(self, force: str | None) -> bool:
        """Whether this run is for something other than hearing the recording again.

        For another stage, by name or because the head count was corrected, or to
        finish a job that stopped before its document. The words an older version of
        scriba wrote are good for that, and making them again is the long part.
        """
        if force in ("lang", "diar") or not has_documents(self.dir):
            return True
        if self._no_token:
            return False  # no token, so there is nothing else this run could be for
        voices = all((self.dir / n).exists() for n in ("diarization.json", "embeddings.npz"))
        return self.s.diarize and not (
            voices and self.state.get("diar_fingerprint") == self._diar_fingerprint())

    def transcribe(self, *, force: bool = False,
                   older_will_do: bool = False) -> list[dict]:
        path = self.dir / "transcript.json"
        if path.exists() and not force:
            data = json.loads(path.read_text())
            made = recipes.made_by(data, self.state.get("asr_fingerprint"), self.s,
                                   self.state.get("language"))
            today = made is recipes.in_use(self.s)
            if made and (today or older_will_do):
                self.report("transcription: reusing the cache" if today else
                            f"transcription: reusing the words made before {made.replaced} "
                            "by an older version of scriba, which left more out. To hear "
                            "the recording again, run it once more when it is done, or "
                            f'scriba run "{self.source.name}" --force asr')
                self.state["word_level"] = data.get("word_level", False)
                self.state["asr_fingerprint"] = (recipes.signature(data)
                                                 or self.state.get("asr_fingerprint"))
                return data["segments"]
            self.report(f"transcription: made before {made.replaced}, transcribing again"
                        if made else "transcription: the settings changed since the "
                                     "cached run, transcribing again")

        s = Settings(**{**asdict(self.s), "language": self.state.get("language", self.s.language)})
        # In a process of its own, which writes transcript.json and exits. Whisper
        # and the aligner leave gigabytes of Metal memory that only the end of the
        # process gives back, and diarization, next, is the stage that ran out of it
        # on a long recording. A cached transcript never gets here, so it never
        # starts one. The line saying where it runs is printed by the stage.
        stage.call(ASR_STAGE,
                   {"wav": str(self.wav), "settings": asdict(s), "out": str(path)},
                   report=self.report, what="transcription")
        data = json.loads(path.read_text())
        self.state["word_level"] = data.get("word_level", False)
        # From the child, which knows what it did. This process may be older than it
        # (recipes.sign).
        self.state["asr_fingerprint"] = recipes.signature(data) or self._asr_fingerprint()
        self._save_state()
        return data["segments"]

    def diarize(self, *, force: bool = False) -> diarize.Diarization:
        turns_path = self.dir / "diarization.json"
        emb_path = self.dir / "embeddings.npz"
        want = self._diar_fingerprint()
        if (turns_path.exists() and emb_path.exists() and not force
                and self.state.get("diar_fingerprint") != want):
            self.report("diarization: the model or the speaker count changed, "
                        "diarizing again")
            force = True
        if turns_path.exists() and emb_path.exists() and not force:
            self.report("diarization: reusing the cache")
            raw = json.loads(turns_path.read_text())
            emb = dict(np.load(emb_path))
            dia = diarize.Diarization(
                turns=[diarize.SpeakerTurn(**t) for t in raw],
                embeddings={k: np.asarray(v) for k, v in emb.items()},
            )
            self._follow_voices(dia)
            return dia

        # Read only for a model that may want it. The one scriba comes with does not, and
        # reading the Keychain is a process and sometimes a dialog.
        token = hf_token() if diarize.needs_token() else None
        if diarize.needs_token() and not token:
            raise RuntimeError(
                f"{ERR_NO_TOKEN} The model in SCRIBA_DIARIZATION_MODEL is on Hugging Face, "
                "and the token for it is missing.\n"
                "  scriba token hf_xxxxxxxx   # stores it in the Keychain\n"
                f"and accept the terms at hf.co/{diarize.DIARIZATION_MODEL}\n"
                "Or unset it: the model scriba comes with needs no token."
            )
        # Naming the model and the device on every run is deliberate. Which of the two
        # models is in use depends on the installed pyannote, and Metal is picked
        # automatically. Both belong in the log rather than in someone's memory.
        dev = diarize._pick_device(self.s.diarize_device)
        self.report(f"diarization: {diarize.DIARIZATION_MODEL.split('/')[-1]} "
                    f"on {dev}, with voice print extraction")
        dia = diarize.run(
            self.wav, hf_token=token,
            min_speakers=self.s.min_speakers, max_speakers=self.s.max_speakers,
            device=self.s.diarize_device,
        )
        # The document's turns and the old prints go before the new voices arrive, so that
        # a run stopped anywhere from here on leaves nothing to mistake for theirs:
        # without turns no name can be saved, without prints the voices are done again.
        self._hold_names()
        for old in ("turns.json", "words.json", "embeddings.npz"):
            (self.dir / old).unlink(missing_ok=True)
        write_atomic(turns_path, json.dumps([asdict(t) for t in dia.turns], ensure_ascii=False))
        _savez_atomic(emb_path, **dia.embeddings)
        self.state["diar_fingerprint"] = want
        self._save_state()
        self._place_names(dia)
        self.report(f"diarization: {len(dia.speakers())} distinct voices, "
                    f"{len(dia.embeddings)} usable voice prints")
        return dia

    # ------------------------------------------------------ whose name is whose
    #
    # A name belongs to a voice and the state files it under a label, which is only a
    # position in one separation of the voices. Whenever there is a new separation the
    # names are set aside with the moments each voice spoke at (`_hold_names`), and then
    # put on whoever speaks at those moments now (`_place_names`). Set aside means on
    # disk: a run stopped in between finds them there and goes on.
    #
    # In the state: `typed` is what a person said, `refused` the names a person said a
    # voice does not have, `names` what the document shows, which is `typed` over what
    # the registry recognised, and `names_unplaced` the typed names whose voice is not
    # clearly any of the present ones. `separation` says which voices the document has.

    def _separation(self) -> str:
        """Which separation of the voices is on disk, or nothing."""
        try:
            return hashlib.sha1((self.dir / "diarization.json").read_bytes()).hexdigest()[:12]
        except OSError:
            return ""

    def _voices_on_disk(self) -> diarize.Diarization | None:
        """The cached voices and prints, whatever settings they were made with."""
        try:
            raw = json.loads((self.dir / "diarization.json").read_text())
            turns = [diarize.SpeakerTurn(**t) for t in raw]
        except (OSError, ValueError, TypeError):
            return None
        prints: dict[str, np.ndarray] = {}
        try:
            with np.load(self.dir / "embeddings.npz") as data:
                prints = {label: np.asarray(data[label]) for label in data.files}
        except (zipfile.BadZipFile, ValueError, OSError):
            pass
        return diarize.Diarization(turns=turns, embeddings=prints)

    def finished_voices(self) -> diarize.Diarization | None:
        """The voices of a recording that has its document, as they are.

        For `whoami`, which only wants to listen. Separating them again because a
        setting has changed since put new prints beside the old document.
        """
        if not (self.dir / "turns.json").exists():
            return None
        dia = self._voices_on_disk()
        return dia if dia and dia.embeddings else None

    def name_given(self, label: str) -> str:
        """The name a person gave to this voice, or nothing."""
        dia = self._voices_on_disk()
        return self._typed().get(label, "") if dia and self._same_voices(dia) else ""

    def origin_of(self, label: str) -> dict[str, str]:
        """This voice of this recording, as the registry writes it beside a print."""
        return print_origin(self.dir.name, label, self._separation(), self.source.name)

    def _document_turns(self) -> list[relabel.Turn]:
        try:
            return [(float(t["start"]), float(t["end"]), t["speaker"])
                    for t in json.loads((self.dir / "turns.json").read_text())
                    if t.get("speaker") and "start" in t and "end" in t]
        except (OSError, ValueError, TypeError, AttributeError):
            return []

    def _same_voices(self, dia: diarize.Diarization) -> bool:
        """Whether the labels of the document mean the voices on disk.

        A job from before `separation` was written has nothing to compare, and it is the
        one that needs asking: `whoami` separated the voices of finished recordings again
        and left their documents as they were. There the times have to answer.
        """
        noted = self.state.get("separation")
        if noted:
            return noted == self._separation()
        return relabel.agree(self._document_turns(), _as_turns(dia))

    def _typed(self) -> dict[str, str]:
        """The names a person gave, by label.

        They used to be stored together with the recognised ones, and a wrong recognition
        was then as good as typed from the next run on. In a job from that time, a name
        the registry says too counts as typed when the print it knows that person by came
        from this recording, because only somebody naming the voice puts one there.
        """
        if "typed" not in self.state:
            matches, typed = self.state.get("matches") or {}, {}
            for label, name in (self.state.get("names") or {}).items():
                said = (matches.get(label) or {}).get("name")
                if said and name_key(said) == name_key(name):
                    person = VoiceRegistry().by_name(name)
                    if person is None or self.source.name not in person.sources:
                        continue
                typed[label] = name
            self.state["typed"] = typed
        return dict(self.state["typed"])

    def _hold_names(self, *, same_audio: bool = True) -> None:
        """Set the names aside, with where each voice spoke. Before anything replaces the voices.

        When the audio may be another one, speaking at the same moments says nothing by
        itself, and the prints have to agree.
        """
        held = self.dir / HELD_NAMES
        # One that is already there is from a run that stopped before placing its names.
        # What it holds is older than anything on disk and still has no place.
        if not held.exists():
            dia = self._voices_on_disk()
            own = dia is not None and self._same_voices(dia)
            turns = _as_turns(dia) if own else self._document_turns()
            names = {"typed": self._typed(), "refused": self.state.get("refused") or {},
                     "unplaced": self.state.get("names_unplaced") or []}
            if turns or any(names.values()):
                write_atomic(held, json.dumps({
                    **names, "separation": self._separation() if own else "",
                    "same_audio": same_audio,
                    "turns": turns,
                    "prints": {label: np.asarray(v, dtype=float).tolist()
                               for label, v in dia.embeddings.items()} if own else {},
                }, ensure_ascii=False))
        elif not same_audio:
            write_atomic(held, json.dumps({**json.loads(held.read_text()), "same_audio": False},
                                          ensure_ascii=False))
        for key in BY_LABEL:
            self.state.pop(key, None)
        self._save_state()

    def _follow_voices(self, dia: diarize.Diarization) -> None:
        """Make the names those of the voices on disk, when they are of older ones."""
        if not (self.dir / HELD_NAMES).exists():
            if self._same_voices(dia):
                return
            self.report("names: the voices were separated again after the document was "
                        "written, so its labels may be other people now")
            self._hold_names()
            for old in ("turns.json", "words.json"):
                (self.dir / old).unlink(missing_ok=True)
        self._place_names(dia)

    def _place_names(self, dia: diarize.Diarization) -> None:
        """Put the names that were set aside on the voices that are theirs now."""
        path = self.dir / HELD_NAMES
        if not path.exists():
            return
        held = json.loads(path.read_text())
        old, new = [tuple(t) for t in held["turns"]], _as_turns(dia)
        moved = relabel.follow(
            old, new, new_prints=dia.embeddings,
            names={label: name_key(name) for label, name in held["typed"].items()},
            old_prints={label: np.array(v) for label, v in held["prints"].items()})
        same_audio, sure = held.get("same_audio", True), self.s.voice_match_threshold
        changed = not same_audio
        if changed:
            heard = {label: to for label, to in moved.items()
                     if relabel.alike(held["prints"].get(label), dia.embeddings.get(to), sure)}
            # Two people who speak when they spoke, each with the voice they had: a copy.
            # One alone can be somebody who talks all the time in two recordings. Even so
            # nobody gets a name his print denies: a programme with fixed slots, recorded
            # every week onto one path, has the same two and another guest.
            same_audio = len(set(heard.values())) > 1
            moved = {label: to for label, to in moved.items() if not relabel.unlike(
                held["prints"].get(label), dia.embeddings.get(to))} if same_audio else heard

        def fits(was: dict[str, Any], to: str, at_least: float) -> bool:
            return "print" not in was or relabel.alike(
                was["print"], dia.embeddings.get(to), at_least)

        names: dict[str, str] = {}
        left: list[dict[str, Any]] = []
        prints: list[tuple[str, dict[str, str]]] = [(held["separation"], moved)]
        for label, name in held["typed"].items():
            if label in moved:
                names[moved[label]] = name
                if moved[label] != label:
                    self.report(f"names: {name} was {label} and is {moved[label]} now")
            else:
                left.append({"name": name, "voice": label, "separation": held["separation"],
                             "turns": [[a, b] for a, b, who in old if who == label]})
                if changed and (label in held["prints"] or not same_audio):
                    # Kept with the name for as long as it has no voice: when it spoke may
                    # be true of another file, and by the next run nothing says any more
                    # that the file had changed.
                    left[-1]["print"] = held["prints"].get(label)
        for was in held["unplaced"]:
            if not same_audio:
                was.setdefault("print", None)
            # Not placed last time, and these are other voices: with the number of people
            # put back as it was, the name finds its voice again.
            own = [(a, b, was["voice"]) for a, b in was.get("spoke") or was["turns"]]
            to = relabel.follow(own, new).get(was["voice"])
            if to and fits(was, to, sure) and name_key(names.get(to, was["name"])) == name_key(was["name"]):
                names[to] = was["name"]
                prints.append((was["separation"], {was["voice"]: to}))
                self.report(f"names: {was['name']} is {to} now")
            else:
                left.append(was)
        for was in left:
            own = [(a, b, was["voice"]) for a, b in was.get("spoke") or was["turns"]]
            if "print" in was:
                # Not in `turns`, because a version of scriba that does not know about the
                # print goes by that alone.
                was["spoke"], was["turns"] = [[a, b] for a, b, _ in own], []
            was["maybe"] = [to for to in relabel.perhaps(was["voice"], own, new)
                            if fits(was, to, relabel.ALIKE)]
            self.report(f"names: {was['name']} could not be carried over. The voice it was "
                        "given to is not clearly any of the present ones. The name is kept"
                        + (f"; it may be {' or '.join(was['maybe'])}" if was["maybe"] else ""))

        refused: dict[str, list[str]] = {}
        for label, who in held["refused"].items():
            # A name that was refused is refused on whatever that voice may have become:
            # not knowing is better than the wrong name coming back.
            for to in ([moved[label]] if label in moved else
                       relabel.perhaps(label, old, new) if same_audio else []):
                refused[to] = list(dict.fromkeys([*refused.get(to, []), *who]))

        after = self._separation()
        for mark in self.state.get("take_back") or []:
            for before, pairs in prints:
                if mark["separation"] == before and mark["voice"] in pairs:
                    mark.update(voice=pairs[mark["voice"]], separation=after)
                    break
        if any(separation and pairs for separation, pairs in prints):
            reg = VoiceRegistry()
            if any([reg.follow(self.dir.name, before, pairs, after)
                    for before, pairs in prints if before]):
                reg.save()

        self.state["typed"] = {**names, **self.state.get("typed", {})}
        self.state["names"] = dict(self.state["typed"])
        self.state["refused"] = {**refused, **self.state.get("refused", {})}
        self.state["names_unplaced"] = left
        self._save_state()
        path.unlink()

    def _note_names(self, mapping: dict[str, str]) -> list[dict[str, Any]]:
        """Write down what a person said about the voices. Returns the unplaced names this settles.

        Whatever a voice was called before and is not any more has been refused, and that
        holds for this recording from now on. An emptied field used to give the voice back
        to the registry, which put the same wrong name on it: nobody could say "not Ada"
        without knowing who it was.
        """
        typed, shown = self._typed(), self.state.get("names") or {}
        refused = {k: list(v) for k, v in (self.state.get("refused") or {}).items()}
        matches = self.state.get("matches") or {}
        # Whose print this has to be taken from. Written with the refusal and struck out
        # when the registry is saved: one stopped in between is finished by the next save.
        take_back = list(self.state.get("take_back") or [])
        of = self.state.get("separation") or ""
        for label, name in mapping.items():
            was = shown.get(label) or (matches.get(label) or {}).get("name")
            no = [n for n in refused.get(label, []) if name_key(n) != name_key(name)]
            if was and name_key(was) != name_key(name):
                no.append(was)
                take_back.append({"voice": label, "separation": of, "name": was})
            refused[label] = list(dict.fromkeys(no))
            typed.pop(label, None)
            if name:
                typed[label] = name
            said = matches.get(label) or {}
            for key in ("name", "candidate"):
                if said.get(key) and name_key(said[key]) in {name_key(n) for n in no}:
                    # The app and `scriba conversations` read the match when there is no
                    # name, so the refusal has to be there too.
                    matches[label] = said = {
                        **said, "name": None, "candidate": None,
                        "reason": f"you said this voice is not {said[key]}"}
        settled, left = [], []
        given = {name_key(n) for n in typed.values()}
        everybody = bool(matches) and set(matches) <= set(typed)
        for was in self.state.get("names_unplaced") or []:
            done = name_key(was["name"]) in given or (
                was.get("maybe") and all(label in typed for label in was["maybe"])) or (
                # Of a file that may be another recording, and there is nobody left here.
                "print" in was and everybody)
            (settled if done else left).append(was)
            for label in was["maybe"] if done else ():
                said = matches.get(label) or {}
                if said.get("candidate") == was["name"] and said["reason"].startswith("you named"):
                    said.update(candidate=None, reason="")
        self.state.update(typed=typed, matches=matches, names_unplaced=left,
                          refused={k: v for k, v in refused.items() if v})
        self.state["names"] = {**{k: v for k, v in shown.items() if k not in mapping}, **typed}
        self.state["take_back"] = take_back
        self._save_state()
        return settled

    def _file_prints(self, mapping: dict[str, str], dia: diarize.Diarization, *,
                     enroll: bool, settled: list[dict[str, Any]],
                     before: dict[str, str], typed: dict[str, str]) -> None:
        """Make the registry agree with the names just given: one print to one person.

        `before` is what each voice was called when this was asked, and `typed` which of
        those a person had typed. The app sends every field, the ones nobody touched
        included.
        """
        reg = VoiceRegistry()
        matches = self.state.get("matches") or {}
        speech = dia.speech_time()
        learned, changed = 0, False
        for was in settled:
            # Filed for a voice that is not there any more, under a name that has found
            # its place. It may be the average of two people. From a file that may be
            # another recording it is that person's, and stays.
            if was.get("separation") and "print" not in was:
                changed |= bool(reg.withdraw(print_origin(
                    self.dir.name, was["voice"], was["separation"])))
        for label, name in mapping.items():
            vec, said = dia.embeddings.get(label), speech.get(label, 0.0)
            learn = bool(enroll and name and vec is not None
                         and said >= self.s.voice_min_speech_sec)
            origin = self.origin_of(label)
            heard = (matches.get(label) or {}).get("name")
            if learn and before.get(label) == name and heard \
                    and name_key(heard) != name_key(name):
                # Nobody said it now, and the registry says somebody else. Three voices of
                # a real recording had their names swapped, and saving it with nothing
                # changed would have taught all three wrong.
                self.report(f"voice registry: nothing learned from {label}. It is {name} "
                            f"in this document and sounds like {heard}. If {name} is "
                            "right, clear the name, save, and type it again")
                continue
            for wrong in reg.withdraw(origin, vec, source=self.source.name,
                                      keep=name if learn or not enroll else ""):
                changed = True
                if name_key(wrong) != name_key(name):
                    self.report(f"voice registry: took back the print filed under {wrong} "
                                f"for {label} of this recording")
            if learn:
                person = reg.enroll(name, vec, source=self.source.name, origin=origin)
                learned += 1
                # The same name with its accent or its capital put right. In a hurry it is
                # typed with neither, and that is no reason to respell somebody on file: a
                # spelling that takes something away counts only when it corrects the one
                # typed here, and nobody else's recordings carry it.
                here_only = reg.knows_only(person, origin)
                if name_key(person.name) == name_key(name) and (
                        _richer(name, person.name)
                        and (here_only or before.get(label) == person.name)
                        or here_only and typed.get(label) == person.name):
                    person.name = name
            elif enroll and name:
                why = ("no voice print could be made of it" if vec is None else
                       f"it speaks for {said:.0f}s, and under "
                       f"{self.s.voice_min_speech_sec:.0f}s one voice cannot be told "
                       "from another")
                self.report(f"voice registry: {label} is {name} in this document and will "
                            f"not be recognised next time: {why}")
        here = self._separation()
        for mark in self.state.get("take_back") or []:
            # Left by a save that was stopped halfway. Those of this one are done above.
            # Not from who has the voice now: the name may have been given back since.
            ours = mark["separation"] == here
            if mark["voice"] not in mapping or not ours:
                changed |= bool(reg.withdraw(
                    print_origin(self.dir.name, mark["voice"], mark["separation"]),
                    source=self.source.name, only=[mark["name"]],
                    keep=self.state["names"].get(mark["voice"], "") if ours else ""))
        if learned or changed:
            reg.save()
        if self.state.pop("take_back", None):
            self._save_state()
        if learned:
            self.report(f"voice registry: {learned} voice prints enrolled. "
                        "On the next recording these names attach on their own")

    def identify(self, dia: diarize.Diarization) -> dict[str, dict]:
        """Match the voice prints against the voice registry."""
        reg = VoiceRegistry()
        speech = dia.speech_time()
        refused = self.state.get("refused") or {}
        matches: dict[str, dict] = {}
        for label, vec in dia.embeddings.items():
            if speech.get(label, 0.0) < self.s.voice_min_speech_sec:
                # "candidate" has to be present even here. The reporting loop below
                # reads that field on every entry, and a dict built without it raised
                # KeyError on exactly the speakers this branch exists to handle.
                matches[label] = {
                    "name": None, "candidate": None, "score": 0.0,
                    "reason": f"only {speech.get(label, 0):.0f}s of speech: "
                              "voice print too thin to trust",
                }
                continue
            m = reg.match(vec,
                          threshold=self.s.voice_match_threshold,
                          suggest_threshold=self.s.voice_suggest_threshold,
                          margin=self.s.voice_match_margin,
                          refused=refused.get(label, ()))
            matches[label] = {
                "name": m.person.name if m.person else None,
                "candidate": m.candidate.name if m.candidate else None,
                "score": m.score, "reason": m.reason,
            }
        def alike(a: str, b: str) -> bool:
            one, two = dia.embeddings.get(a), dia.embeddings.get(b)
            return one is not None and two is not None and float(
                cosine(one, np.reshape(two, (1, -1)))[0]) >= self.s.voice_match_threshold

        for line in naming.one_name_twice(matches, self._typed(), alike):
            self.report(f"registry: {line}")
        for was in self.state.get("names_unplaced") or []:
            # Offered where a suggestion is, and like one it never reaches the document.
            for label in was["maybe"]:
                here = matches.setdefault(label, {"name": None, "candidate": None,
                                                  "score": 0.0, "reason": ""})
                if not (here["name"] or here["candidate"] or label in self._typed()):
                    here["candidate"] = was["name"]
                    here["reason"] = (f"you named {was['name']} before the voices were "
                                      "separated again, and part of that voice is here: "
                                      "confirm it yourself")
        # Say the stage happened even when it found nothing. The app reads these
        # lines to tick its checklist, and on an empty registry, which is every
        # first run, no line was printed at all: the stage the whole tool is
        # about was the one that never ticked.
        named = sum(1 for i in matches.values() if i.get("name"))
        self.report(f"registry: compared {len(matches)} voices against "
                    f"{len(reg.people)} on file, {named} recognised")
        for label, info in matches.items():
            if info.get("name"):
                self.report(f"voice {label} → {info['name']} ({info['score']:.3f})")
            elif info.get("candidate"):
                self.report(f"voice {label} ≈ {info['candidate']}? "
                            f"({info['score']:.3f}), to be confirmed")
        return matches

    # ------------------------------------------------------------------- run
    def _refuse_if_running(self) -> None:
        """Say no to a second run of a job another process is working on.

        Two runs wrote the same folder (the audio copy, transcript.json, state.json)
        and held the GPU at the same time, and nothing told the person. The second
        took over the first one's note and whichever ended first deleted it, so the
        other was listed as not running while it still was. A note left by a
        process that is gone does not count (`running_pid`). Called before
        anything is written, because the note and the state in this folder belong
        to the run that is going on.
        """
        other = running_pid(self.dir)
        if other and other != os.getpid():
            raise RuntimeError("This recording is already being transcribed by another "
                               "scriba, or its names are being saved "
                               f"(process {other}).")

    def run(self, *, force: str | None = None) -> JobResult:
        self._refuse_if_running()
        # Before the audio is even converted. Converting takes seconds and the
        # model load that follows is where a missing disk shows up, worded by
        # whichever library got there first.
        if problem := model_cache_problem():
            raise RuntimeError(problem)
        self._claim()
        self._names_as_saved()
        # Why an earlier run stopped is not why this one does. A run that is stopped or
        # killed writes no reason of its own, and the old one was shown for it.
        if self.state.pop("failed", None) is not None:
            self._save_state()
        restore = self._release_on_sigterm()
        # From here the machine is working for this recording, whoever started it.
        # After the refusals above, so a run that was turned away holds nothing.
        awake.hold()
        try:
            result = self._run(force=force)
        except Exception as exc:
            # Written down, so the folder can say why it stopped. Until now the
            # reason lived in the terminal that printed it and nowhere else, and
            # the app's "Not finished" panel could list what was missing but
            # never what went wrong.
            self.state["failed"] = str(exc).replace(ERR_NO_TOKEN, "").strip()[:600]
            self._save_state()
            raise
        finally:
            self._release()
            restore()
        self.state.pop("failed", None)
        self._save_state()
        # Made from the words and the voices, and not again by a run: that takes the
        # local model, and minutes.
        if conversations.mark_if_old(self.dir):
            self.report("conversations: the index describes an older transcript; run "
                        "`scriba conversations` again")
        return result

    def _run(self, *, force: str | None) -> JobResult:
        f_all = force == "all"
        self._drop_stale_cache()
        # Before anything is dropped or remembered: it may refuse, and then the document
        # and the head count it was made with have to be as they were.
        self._settle_the_missing_token(force)
        self._drop_changed_recipe()
        if self.s.min_speakers is not None or self.s.max_speakers is not None:
            self.state["speaker_counts"] = {"min": self.s.min_speakers,
                                            "max": self.s.max_speakers}
        self._forget_choices_taken_back()
        self.prepare_audio(force=f_all)
        self.detect_language(force=f_all or force == "lang")
        segments = self.transcribe(force=f_all or force == "asr",
                                   older_will_do=self._older_words_will_do(force))

        dia = None
        matches: dict[str, dict] = {}
        if self.s.diarize and not self._no_token:
            try:
                dia = self.diarize(force=f_all or force == "diar")
            except diarize.TokenRefused as exc:
                # Only asking for the model finds this out, and by now the words are
                # there. Same as with no token at all, and the same exception to it.
                if self._has_had_voices():
                    raise
                self.state["voices_missing"] = export.TOKEN_REFUSED
                self.report(f"{exc} The words are written without the voices.")
        if dia:
            # Only now. A run stopped before this leaves the document it found, and with
            # it the reason that document has nobody in it.
            self.state.pop("voices_missing", None)
            segments = diarize.attribute(segments, dia,
                                         word_level=self.state.get("word_level", False))
            matches = self.identify(dia)

        # Taken again on every run, and forgotten first: with nothing to compare against,
        # the figure in the state is about a transcript that is gone.
        for stale in COVERAGE:
            self.state.pop(stale, None)
        self._measure_coverage(segments, dia or self._voices_on_disk())
        missing, gaps = (self.state.get("untranscribed_seconds", 0.0),
                         self.state.get("untranscribed_gaps", []))
        if missing >= export.MISSING_FROM:
            worst = ", ".join(export.hhmmss(a) for a, _ in
                              sorted(gaps, key=lambda g: g[0] - g[1])[:3])
            self.report(
                f"coverage: {missing:.0f}s of the {self.state['speech_seconds']:.0f}s of "
                f"speech found by the diarizer never reached the transcript, in {len(gaps)} "
                f"stretches of two seconds or more. The longest start at {worst}.")

        return self.write_outputs(self._keep_lines(segments), segments, matches,
                                  speech=dia.speech_time() if dia else {})

    def _keep_lines(self, segments: list[dict]) -> list[dict]:
        """The turns of a document and the words of the player, from the same segments."""
        turns = diarize.to_turns(segments)
        # The words with their times and speakers, for the app's player: the one
        # place where the speaker of each word survives the run.
        write_atomic(self.dir / "words.json",
                     json.dumps(diarize.word_track(segments), ensure_ascii=False))
        # Last: without it a run has not got as far as its document, and no name is taken.
        write_atomic(self.dir / "turns.json",
                     json.dumps(turns, ensure_ascii=False, indent=1))
        return turns

    def _measure_coverage(self, segments: list[dict],
                          heard: diarize.Diarization | None) -> None:
        """Keep in the state what the diarizer heard and the transcriber never wrote down.

        These two look at the same audio and disagree about where the speech is,
        because the transcriber has a gate in front of it deciding what is worth
        decoding. When that gate is wrong nothing says so: the document simply lacks
        what was said and reads perfectly without it. The gaps are kept with their
        timestamps, because the only way to find out whether one of them held a
        sentence is to go and listen.

        For a rewrite as much as for a run. The figure used to be taken only when the
        job ran, so a document written again from a job older than the figure came out
        with no warning at all, which reads as nothing missing.
        """
        if heard is None:
            return
        missing, total = heard.untranscribed(segments)
        self.state["untranscribed_seconds"] = round(missing, 1)
        self.state["speech_seconds"] = round(total, 1)
        self.state["untranscribed_gaps"] = [[round(a, 1), round(b, 1)]
                                            for a, b in heard.gaps(segments)]

    def _other_languages(self, language: str) -> list[dict[str, Any]]:
        """The stretches `scriba conversations` transcribed again in their own language.

        The turns of this document are still the first ones, where whisper was told one
        language for the whole recording and wrote a translation of everything else.
        """
        folder = self.dir / "output" / "conversations"
        try:
            out = []
            for c in json.loads((folder / "conversations.json").read_text()):
                if not c.get("retranscribed") or c["language"] == language:
                    continue
                page = f"{int(c['index']):02d}.md"
                out.append({"start": float(c["start"]), "end": float(c["end"]),
                            "language": str(c["language"]),
                            "file": f"conversations/{page}" if (folder / page).exists() else ""})
            return out
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return []

    def _forget_choices_taken_back(self) -> None:
        """Drop the language and the head count picked by hand that this run gives up.

        Going back to automatic used to change nothing: the state still held the
        Spanish somebody had picked by mistake, so an Italian recording was transcribed
        in Spanish again under a row saying it was being detected. A language that was
        detected stays, since detecting it again would only give the same answer.
        """
        if not self.as_given:
            return
        if self.s.language in (None, "", "auto") \
                and self.state.get("language_note") == lang.BY_HAND:
            self.state.pop("language", None)
            self.state.pop("language_note", None)
        if self.s.min_speakers is None and self.s.max_speakers is None:
            self.state.pop("speaker_counts", None)
            if self.state.get("diar_fingerprint") != self._diar_fingerprint():
                # It holds the count too, and the list read it back from there.
                self.state.pop("diar_fingerprint", None)

    def _settle_the_missing_token(self, force: str | None) -> None:
        """Decide what no token means for this run, before the long stage.

        Only a model other than the one scriba comes with may need one. It used to be
        found out after the transcription: an hour of audio was transcribed, the run
        failed at the diarization, and a night of recordings ended with every one of
        them failed and nothing to read. The words need no token, so without one the
        run goes on to a document that has them and says how to get the voices. The
        next run with a token finds the transcript in the cache and only separates.

        For the one scriba comes with the question is whether its files are sound, asked
        here for the same reason. There the run stops: it is the installation that is
        broken, and putting it right is all it takes to have the whole document.

        A recording that has its voices already is the exception. Going on without them
        would write a document with nobody in it over one that has people, and names
        somebody typed, so that is refused, and before any work rather than after.
        """
        self._no_token = False
        if not self.s.diarize:
            self.state.pop("voices_missing", None)
            return
        separated = self._has_had_voices()
        # What `diarize` asks before it takes the voices from the cache, and audio made
        # another way, which takes the voices with it.
        redo = (force in ("all", "diar") or not (self.dir / "embeddings.npz").exists()
                or self.state.get("diar_fingerprint") != self._diar_fingerprint()
                or self._recipe_changed())
        if separated and not redo:
            return
        if problem := diarize.bundled_problem():
            raise RuntimeError(problem)
        if not diarize.needs_token() or hf_token():
            return
        if separated:
            raise RuntimeError(
                f"{ERR_NO_TOKEN} The voices cannot be separated again with "
                f"{diarize.DIARIZATION_MODEL} without a Hugging Face token.\nAdd one with\n"
                "  scriba token hf_xxxxxxxx\nor unset SCRIBA_DIARIZATION_MODEL, and try "
                "again. The document from before is as it was.")
        self._no_token = True
        self.state["voices_missing"] = export.NO_TOKEN
        self.report(f"no Hugging Face token for {diarize.DIARIZATION_MODEL}: this recording "
                    "will be transcribed and its voices will not be separated")

    def _has_had_voices(self) -> bool:
        """Whether the document on disk may have people in it.

        The names set aside count: the audio was made another way and its voices were
        dropped with it, and the document from before is still the one there is.
        """
        return (self.dir / "diarization.json").exists() or (self.dir / HELD_NAMES).exists()

    def write_outputs(self, turns: list[dict], segments: list[dict],
                      matches: dict[str, dict], *, speech: dict[str, float]) -> JobResult:
        """Everything after the words and the voices: names, briefing, documents.

        Separate from run() so the documents can be rewritten from what is already
        cached. Rewriting used to mean running the whole pipeline again, and after
        any change to the settings that the cache keys on, that meant transcribing
        an hour of audio to produce a file the engine could have written in a
        second from data it already had.
        """
        language = self.state.get("language", "it")
        profiles = naming.build_profiles(turns, speech, language, matches)

        dossier_path = self.dir / "who-is-who.md"
        stem = slugify(self.source.stem)
        earlier.keep_edited(
            self.dir, [dossier_path, *(self.dir / "output" / name.format(stem=stem)
                                       for name in export.FILENAMES.values())],
            self.state.get("written"), self.report)
        dossier_path.write_text(naming.dossier(
            profiles, language=language, title=self.source.stem))

        # What a person said stays put. What the registry said last time does not: it is
        # asked again on every run, and a name it has forgotten or corrected goes.
        names = naming.apply_names(self._typed(), profiles)
        self.state["names"] = names
        self.state["matches"] = matches
        if any(t.get("speaker") for t in turns):
            self.state["separation"] = self._separation()
        self._save_state()

        # Rendered in the language of the documents, because this list is printed into
        # them: "Voce 2" in the header over "Voce 2" in the transcript, not "Voice 2".
        unresolved = [export.display(p.label, names, language) for p in profiles
                      if p.label not in names]

        recorded = None
        if self.state.get("recorded"):
            try:
                recorded = datetime.fromisoformat(self.state["recorded"])
            except ValueError:
                recorded = None

        meta = {
            "title": self.state.get("title") or self.source.stem,
            "recorded": recorded,
            # Where the date came from travels with it. "recorded" is the timestamp
            # the recorder wrote; anything else is the filesystem's opinion, and for
            # an exported voice memo the filesystem thinks the conversation happened
            # at the moment it was copied.
            "recorded_source": self.state.get("recorded_source", ""),
            "duration": self.state.get("duration", 0.0),
            "language": language,
            "source_file": self.source.name,
            "device": self.state.get("device", ""),
            "speaker_stats": speech,
            "untranscribed_seconds": self.state.get("untranscribed_seconds", 0.0),
            "speech_seconds": self.state.get("speech_seconds", 0.0),
            "untranscribed_gaps": self.state.get("untranscribed_gaps", []),
            "language_doubt": lang.second_thoughts(self.state),
            "other_languages": self._other_languages(language),
            # None is a job from before this was kept: not known, and not said.
            "word_level": self.state.get("word_level"),
            "older_recipe": self._older_recipe(),
            "voices_missing": self.state.get("voices_missing", ""),
            "unresolved": unresolved,
            # Typed once and on nobody now.
            "names_not_carried": sorted(
                {was["name"] for was in self.state.get("names_unplaced") or []
                 if name_key(was["name"]) not in {name_key(n) for n in names.values()}}),
        }
        outputs = export.write_all(
            self.dir / "output", stem, self.s.output_formats,
            turns=turns, segments=segments, names=names, meta=meta,
            matches=[{"speaker": k, **v} for k, v in matches.items()],
        )
        self.state["written"] = earlier.digests([dossier_path, *outputs])
        self._save_state()
        self.report(f"wrote {len(outputs)} files to {self.dir / 'output'}")

        return JobResult(
            job_dir=self.dir, outputs=outputs, language=language,
            speakers=[p.label for p in profiles], names=names,
            unresolved=unresolved, dossier_path=dossier_path,
            duration=self.state.get("duration", 0.0),
        )

    def rewrite(self, *, speech: dict[str, float] | None = None) -> JobResult:
        """Write the documents again from the cache, transcribing nothing.

        Needed whenever the shape of a document changes, or a format is added, or
        an output file is lost. Without it the only way to get a document back was
        to run the whole pipeline, and a change to any setting the ASR cache keys
        on turns that into an hour of transcription for a file the engine already
        has the words for.

        The voices are put back on the words from the diarization on disk, as a run
        does. The transcript names nobody, so subtitles written from it as it is said
        "Unattributed" under every line once a voice had been given its name. And
        turns.json can be older than the transcript, when a second run transcribed and
        then stopped at the diarization: half the formats then had the old words and
        half the new. It is also how a recording made before a segment could hold two
        people gets its lines right without being transcribed again.

        `speech` is the seconds each voice spoke, when the caller has a count of its
        own. Without it the diarizer's is used, and failing that the turns are summed,
        which also counts the pauses inside them.
        """
        turns, segments, dia = self.lines_again()
        if speech is None and dia:
            speech = dia.speech_time()
        elif speech is None:
            speech = {}
            for t in turns:
                if t.get("speaker"):
                    speech[t["speaker"]] = speech.get(t["speaker"], 0.0) + (t["end"] - t["start"])

        return self.write_outputs(turns, segments, self.state.get("matches") or {},
                                  speech=speech)

    def lines_again(self) -> tuple[list[dict], list[dict], diarize.Diarization | None]:
        """The turns, the segments and the voices of the cached words, with the names moved.

        The part of `rewrite` before anything is written for somebody to read. No model.
        """
        self._refuse_other_audio()
        turns_path = self.dir / "turns.json"
        transcript = self.dir / "transcript.json"
        dia = self._voices_on_disk()
        if transcript.exists() and dia:
            # Before any line gets a voice. These may be of a later run that stopped, with
            # the labels of the document on other people.
            self._follow_voices(dia)
            if not turns_path.exists():
                # That run, or one that stopped between the voices and the document.
                # Nothing here needs a model.
                self.state["matches"] = self.identify(dia)
        if not transcript.exists() or not (dia or turns_path.exists()):
            raise ValueError(
                f"{self.source.name} has nothing cached to write from. "
                "Transcribe it first with `scriba run`.")

        cached = json.loads(transcript.read_text())
        segments = cached.get("segments", [])
        if "word_level" in cached:
            self.state["word_level"] = cached["word_level"]
        if dia:
            # A run stopped between the voices and the document had left this there.
            self.state.pop("voices_missing", None)
            segments = diarize.attribute(segments, dia,
                                         word_level=self.state.get("word_level", False))
            turns = self._keep_lines(segments)
            self._measure_coverage(segments, dia)
        else:
            turns = json.loads(turns_path.read_text())
            self.report("documents: no separated voices on disk for this recording, so "
                        "the turns are kept as they were and the subtitles name nobody")
        return turns, segments, dia

    def speaker_labels(self) -> set[str]:
        """The speaker labels this job actually produced.

        With the voices that have no print: pyannote makes none for some, the document
        lists them like the others, and refusing one refused the whole command.

        Used to reject a name for a speaker that does not exist. Without this, a typo
        in the label was stored in the job state, reported as a successful enrollment,
        and exited zero.
        """
        emb = self.dir / "embeddings.npz"
        if not emb.exists():
            return set()
        try:
            with np.load(emb) as data:
                labels = set(data.files)
            dia = self._voices_on_disk()
            return labels | set(dia.speakers() if dia else ())
        except (zipfile.BadZipFile, ValueError, OSError):
            # A run killed mid-write leaves a truncated archive. Writes go
            # through a rename now, so this is history rather than a live
            # failure, but the file is already out there on somebody's disk and
            # "no speakers yet" is a better answer than a BadZipFile traceback.
            self.report("the voice prints for this job are unreadable: "
                        "rerun with --force diar to rebuild them")
            return set()

    # ---------------------------------------------------------------- rename
    def set_names(self, mapping: dict[str, str], *, enroll: bool = True) -> JobResult:
        """Assign the names, then learn them for next time. That is the whole point.

        The documents are written again from what is cached and no stage runs. This
        used to call `run()`, and `run()` diarized the recording again whenever the
        speaker count it was given differed from the one the cached diarization was
        made with, which `scriba name` never has a count for. The new diarization
        could find another number of voices and give the labels to other people,
        while the names just typed were applied by label to whoever held it.
        """
        self._refuse_if_running()
        self._refuse_other_audio()
        # Held like a run holds it. A run that started between the look and the write read
        # the names before this one was there, and wrote its own over it.
        self._claim()
        try:
            self._names_as_saved()
            return self._set_names(mapping, enroll=enroll)
        finally:
            self._release()

    def _set_names(self, mapping: dict[str, str], *, enroll: bool) -> JobResult:
        mapping = {label: " ".join(unicodedata.normalize("NFC", name or "").split())
                   for label, name in mapping.items()}
        dia = self._voices_on_disk()
        written = (self.dir / "turns.json").exists()
        if dia and not written and (self.dir / "transcript.json").exists():
            raise ValueError(
                f"The voices of {self.source.name} were separated and no document was "
                "written from them yet, so these labels may not be the ones you read. "
                "Write it first with `scriba export`, and look at who is who again.")
        same = dia is None or self._same_voices(dia)
        before, typed = dict(self.state.get("names") or {}), dict(self._typed())
        settled = self._note_names(mapping)
        if dia and written and same:
            self._file_prints(mapping, dia, enroll=enroll, settled=settled,
                              before=before, typed=typed)
        elif dia and written:
            # The labels are those of the document. `rewrite` carries the names to the
            # voices on disk, and the prints on disk are not of these labels.
            self.report("voice registry: nothing learned, because the voices were separated "
                        "again after this document was written. Check the names in the new "
                        "one and save them again")
        return self.rewrite()
