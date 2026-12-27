"""What scriba has processed, and what it is holding on to.

The job folder is not somewhere anybody browses. Names are slugs with a hash on the
end, state lives in JSON, and "did I ever transcribe that one" has no answer short of
opening files. It is also where the disk goes: every job keeps a full 16 kHz copy of
the audio, which is worth about 2 MB a minute and can be rebuilt from the source in
seconds.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from . import earlier
from .config import JOBS_DIR, write_atomic

# The note a run in progress leaves in its job folder (pipeline.py, Job._claim).
RUNNING_NOTE = "running.json"

# What another process may change in a job's state while a run is going on.
_FROM_OUTSIDE = ("archived",)


@dataclass
class JobRow:
    path: Path
    source_name: str
    source_path: str
    recorded: str
    duration: float
    state: str
    speakers: int
    names: dict[str, str] = field(default_factory=dict)
    size_mb: float = 0.0
    audio_mb: float = 0.0
    # Copies kept from before a run wrote over them (earlier.py).
    earlier_mb: float = 0.0
    has_output: bool = False
    archived: bool = False
    # Where the recording sat, relative to the folder it was added from. Add a
    # tree of recordings and the subfolder is the only thing saying which
    # conversation belongs with which, so it travels into the job.
    collection: str = ""
    # Why the last run stopped, in the engine's words, or empty. Cleared by a
    # run that finishes.
    failed: str = ""
    # Transcribed for want of a token, so the document has the words and nobody in it.
    voices_missing: bool = False
    # A run is on it this minute. Said apart from `state`, because a recording that has
    # a document stays "done", and readable, while it is being done again.
    running: bool = False
    # What somebody picked by hand for this recording, for the app to put back on its
    # row: a language, and how many people. Empty and 0 when it was left automatic, and
    # 0 for a range, which only a terminal can give and one number cannot say.
    chosen_language: str = ""
    chosen_speakers: int = 0
    # Where `recorded` comes from (audio.recorded_at). An exported memo carries the day it
    # was exported, and a list that gives it as the day of the conversation is wrong.
    recorded_source: str = ""


# The two diarizers scriba has used (diarize.py, `_default_model`). Written here because the
# list of jobs reads them, and importing that module loads torch: seconds and half a
# gigabyte each time the app comes to the front.
DIARIZERS = ("pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1")


def diar_fingerprint(model: str, low: int | None, high: int | None, device: str) -> str:
    # The device belongs here. config.py offers cpu as the way to check a
    # suspected Metal problem, and without this the check reused the Metal
    # result and proved nothing.
    payload = {"model": model, "min": low, "max": high, "device": device}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


@functools.cache
def _counts_by_fingerprint() -> dict[str, tuple[str, int | None, int | None]]:
    counts = (None, *range(1, 13))
    models = dict.fromkeys((*DIARIZERS, os.environ.get("SCRIBA_DIARIZATION_MODEL") or DIARIZERS[0]))
    return {diar_fingerprint(model, low, high, device): (model, low, high)
            for model in models for device in ("auto", "cpu", "mps")
            for low in counts for high in counts
            if low is None or high is None or low <= high}


def counts_behind(fingerprint: str, model: str | None = None) -> dict[str, int | None] | None:
    """The speaker count a diarization was made with, or None for none.

    The fingerprint is a hash of the count with the model and the device, so every count
    the app or a command line could have given, 1 to 12 for each bound or neither (the
    app's stepper stops at 12), is tried against it. One that nothing here gives (a count
    of 40) is left alone, and so is one of another model when `model` says which is asked.
    """
    made_by, low, high = _counts_by_fingerprint().get(fingerprint, ("", None, None))
    if (low is None and high is None) or model not in (None, made_by):
        return None
    return {"min": low, "max": high}


def _chosen_speakers(state: dict) -> int:
    counts = state.get("speaker_counts")
    if counts is None and state.get("diar_fingerprint"):
        # Made before the count was kept. Without it the app said "the number was left
        # open" of a recording somebody had given a number for, and did it again without.
        counts = counts_behind(state["diar_fingerprint"])
    if not isinstance(counts, dict) or counts.get("min") != counts.get("max"):
        return 0
    return counts["min"] if isinstance(counts.get("min"), int) else 0


def process_start(pid: int) -> str | None:
    """When a process started, as one stable string, or None when that cannot be read.

    Asks `ps`, in UTC and the C locale so that the same process gives the same
    text whatever the time zone or language the Mac is in when it is asked: a
    laptop that changes zone while a watcher runs must not look like a new
    process. Whole seconds is plenty, since two processes cannot hold one pid
    within the same second.

    None means "could not tell", not "not running": `ps` missing, slow, or a
    process that ended between the check and the question. The caller treats it
    as no information.
    """
    try:
        done = subprocess.run(
            ["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True,
            text=True, timeout=5, env={**os.environ, "LC_ALL": "C", "TZ": "UTC"})
    except (OSError, subprocess.SubprocessError):
        return None
    started = " ".join(done.stdout.split())
    return started if done.returncode == 0 and started else None


def running_pid(job_dir: Path) -> int | None:
    """The process transcribing this job right now, or None.

    Reads the note `Job._claim` leaves. A note whose process is gone is a crash's
    leftover and counts as nothing: the folder's files then say what state the
    job is really in.

    A note can outlive its process for a long time. A Stop used to kill the engine
    before it could remove the note, and macOS hands a pid to the next process
    that asks: that stranger, alive, then refused every run of the job for as
    long as it lived. So the note carries the moment its process started, and a
    pid that started at another moment is somebody else's. A note written before
    that has no moment, and a moment that cannot be read now is no reason to say
    the run is over: both fall back to the pid alone.
    """
    try:
        note = json.loads((job_dir / RUNNING_NOTE).read_text())
        pid = int(note["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # alive, owned by somebody else
    started = note.get("process_started")
    if isinstance(started, str) and started:
        now = process_start(pid)
        if now is not None and now != started:
            return None
    return pid


def read_state(job_dir: Path) -> dict[str, Any]:
    """A job's state, or an empty one when there is nothing to read.

    ValueError covers both a malformed document and invalid UTF-8, which is what a file
    half-written by a killed run looks like. Letting either escape lost the whole
    listing, so every other job became invisible and prune could not run at all. And
    valid JSON that is not an object, null, a list, a bare string, parses and then ends
    the listing at the first .get() with an AttributeError.
    """
    try:
        state = json.loads((job_dir / "state.json").read_text())
    except (ValueError, OSError):
        return {}
    return state if isinstance(state, dict) else {}


def has_documents(job_dir: Path) -> bool:
    """Whether a run of this job ever got as far as writing something to read.

    Not counting dotfiles. The Finder drops a .DS_Store into any folder somebody
    opens, and a job whose only "output" was that was listed as done, with a document
    nobody could find.
    """
    try:
        return any(p.name[0] != "." for p in (job_dir / "output").iterdir())
    except OSError:
        return False


@contextlib.contextmanager
def _one_writer(job_dir: Path) -> Iterator[None]:
    """Hold the job folder while its state is read, changed and written back.

    A lock on the folder itself, so it leaves no file behind and goes with the process
    that holds it. Where the disk has no locks the work goes on without one.
    """
    fd = os.open(job_dir, os.O_RDONLY)
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def save_state(job_dir: Path, state: dict[str, Any]) -> None:
    """Write the state of a job that a run is holding in memory.

    A run reads the state once and writes the whole of it many times, so a recording
    archived in the meantime came back to the list at the next stage. What only other
    processes change is taken from the disk again first.
    """
    with _one_writer(job_dir):
        on_disk = read_state(job_dir)
        state.update({k: on_disk[k] for k in _FROM_OUTSIDE if k in on_disk})
        write_atomic(job_dir / "state.json",
                     json.dumps(state, indent=2, ensure_ascii=False, default=str))


def _dir_size_mb(path: Path) -> float:
    # File by file and forgiving: a run creates and renames scratch files in the folder
    # being measured, and one gone between its listing and its size lost the whole list.
    total = 0
    for folder, _, names in os.walk(path):
        for name in names:
            try:
                total += os.stat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    return total / 1_048_576


def inventory() -> list[JobRow]:
    """Every job on disk, newest recording first.

    Jobs whose state cannot be read are still listed. A folder that failed halfway is
    exactly what somebody is looking for when they run this, so hiding it would defeat
    the purpose.
    """
    if not JOBS_DIR.exists():
        return []

    rows: list[JobRow] = []
    for job_dir in JOBS_DIR.iterdir():
        if not job_dir.is_dir():
            continue
        state = read_state(job_dir)
        has_output = has_documents(job_dir)
        has_transcript = (job_dir / "transcript.json").exists()
        has_diar = (job_dir / "diarization.json").exists()

        running = running_pid(job_dir) is not None
        if has_output:
            what = "done"
        elif running:
            # Being worked on this minute, by whichever scriba started it. Until
            # this state existed the app described a run in progress with the
            # words for a run that had failed.
            what = "running"
        elif has_transcript and has_diar:
            what = "transcribed"
        elif has_diar:
            what = "voices only"
        elif has_transcript:
            what = "text only"
        else:
            what = "nothing"

        try:
            audio_mb = (job_dir / "audio16k.wav").stat().st_size / 1_048_576
        except OSError:
            audio_mb = 0.0
        source = state.get("source", "")
        rows.append(JobRow(
            path=job_dir,
            source_name=Path(source).name if source else job_dir.name,
            source_path=source,
            recorded=(state.get("recorded") or "")[:10],
            duration=float(state.get("duration") or 0.0),
            state=what,
            speakers=len(state.get("matches") or {}),
            names=state.get("names") or {},
            size_mb=_dir_size_mb(job_dir),
            audio_mb=audio_mb,
            earlier_mb=_dir_size_mb(job_dir / earlier.FOLDER),
            has_output=has_output,
            archived=bool(state.get("archived")),
            collection=str(state.get("collection") or ""),
            failed=str(state.get("failed") or ""),
            voices_missing=bool(state.get("voices_missing")),
            running=running,
            chosen_language=(str(state.get("language") or "")
                             if state.get("language_note") == "set by hand" else ""),
            chosen_speakers=_chosen_speakers(state),
            recorded_source=str(state.get("recorded_source") or ""),
        ))

    return sorted(rows, key=lambda r: (r.recorded or "0000", r.source_name), reverse=True)


def _edit_state(job_dir: Path, **changes) -> bool:
    """Change a few fields of a job's state without disturbing the rest.

    Read, alter, write through the same atomic rename everything else uses. A
    job's state carries the transcript fingerprints and the names somebody typed
    in, so a truncated write here costs the work rather than a flag. One that is
    damaged already is copied to `earlier/` first: the names may still be in it.
    """
    with _one_writer(job_dir):
        state = read_state(job_dir)
        path = job_dir / "state.json"
        if not state and path.exists() and path.read_text(errors="replace").strip() != "{}":
            earlier.keep(job_dir, [path])
        state.update(changes)
        write_atomic(job_dir / "state.json",
                     json.dumps(state, indent=2, ensure_ascii=False, default=str))
    return True


def archive(job_dir: Path, *, value: bool = True) -> bool:
    """Take a recording out of the everyday list, keeping every byte of it.

    Not deletion and not a separate folder: a flag, so the work is still there
    and `scriba export` still finds it. The list is the thing being tidied, not
    the disk.
    """
    return _edit_state(job_dir, archived=bool(value))


def forget(job_dir: Path, *, with_source: bool = False) -> float:
    """Delete a job folder, and only the source recording if asked. Returns MB freed.

    The source is off by default and stays that way. Everything in the job folder
    can be made again from the recording; the recording cannot be made again from
    anything, and somebody clearing a list is not usually asking to lose the
    audio of a conversation that already happened.

    Refused while the job is running. The run went on without its folder, failed at
    the next file it opened, and left a new folder with the remains in it.
    """
    if not job_dir.is_dir():
        return 0.0
    if pid := running_pid(job_dir):
        raise RuntimeError(f"{job_dir.name} is being transcribed by another scriba right now "
                           f"(process {pid}). Stop that run or wait until it ends: nothing "
                           "was deleted.")
    freed = _dir_size_mb(job_dir)
    source = read_state(job_dir).get("source", "")

    shutil.rmtree(job_dir, ignore_errors=True)

    if with_source and source:
        path = Path(source)
        if path.is_file():
            freed += path.stat().st_size / 1_048_576
            path.unlink(missing_ok=True)
    return freed


def prune(rows: list[JobRow], *, audio: bool, empty: bool, kept: bool = False,
          dry_run: bool = True) -> list[tuple[Path, float]]:
    """Remove what can be rebuilt, and nothing else.

    Deliberately narrow. Transcripts and diarization cost minutes of CPU each and are
    never touched here. The prepared audio is a conversion of a file that still exists,
    and a job that produced nothing is the residue of a run that failed.

    `kept` is the exception, and is only ever asked for by name: the copies from before
    a second run (earlier.py) cannot be made again by anything. A job that holds some is
    not an empty one, whatever else is missing from it.
    """
    targets: list[tuple[Path, float]] = []

    for row in rows:
        if running_pid(row.path):
            # Its audio is being read this minute and its emptiness is temporary. Asked
            # of the folder and not of the row: a finished recording that is being
            # transcribed again is listed as done, and the rows are as old as the time
            # somebody took to answer "Go ahead?".
            continue
        if empty and row.state == "nothing" and not row.earlier_mb:
            targets.append((row.path, row.size_mb))
            continue
        if audio and row.audio_mb > 0:
            targets.append((row.path / "audio16k.wav", row.audio_mb))
        if kept and row.earlier_mb > 0:
            targets.append((row.path / earlier.FOLDER, row.earlier_mb))

    if not dry_run:
        for path, _ in targets:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)

    return targets
