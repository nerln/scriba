"""What a run is about to write over, kept.

A recording transcribed a second time gets a new transcript and a new document in the
place of the first ones. The new ones are usually better and not always: a name
somebody had corrected, a sentence the first pass had heard. And a document is a file a
person can open and edit, which nothing here used to notice.

Copies go in `earlier/` inside the job folder, under the day they are from, once: what
is there already is not copied twice. `scriba jobs prune --earlier` removes them.
"""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable

FOLDER = "earlier"

# Every document of a job is written in the same moment. One of them changed this many
# seconds after the oldest was changed by somebody else.
_BY_HAND_AFTER = 5.0


def _free_name(folder: Path, stem: str, when: float, suffix: str) -> Path:
    day = datetime.fromtimestamp(when).strftime("%Y-%m-%d")
    path, n = folder / f"{stem} {day}{suffix}", 1
    while path.exists():
        n += 1
        path = folder / f"{stem} {day} {n}{suffix}"
    return path


def keep(job_dir: Path, files: list[Path], *, when: float | None = None) -> list[Path]:
    """Copy these files, and return the copies made now.

    `when` dates them all alike, for a transcript and the document made from it.
    Without it each carries the day it was last changed.
    """
    folder = job_dir / FOLDER
    made: list[Path] = []
    for path in files:
        data = path.read_bytes()
        if folder.is_dir() and any(p.is_file() and p.stat().st_size == len(data)
                                   and p.read_bytes() == data for p in folder.iterdir()):
            continue
        folder.mkdir(exist_ok=True)
        copy = _free_name(folder, path.stem, when or path.stat().st_mtime, path.suffix)
        # Through another name: a copy cut short by a full disk is not a copy, and
        # would be found here later as if it were.
        part = copy.with_name(copy.name + ".part")
        try:
            shutil.copy2(path, part)
            part.replace(copy)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        made.append(copy)
    return made


def _say(report: Callable[[str], None], what: str, copies: list[Path]) -> None:
    if copies:
        names = " and ".join(f'"{p.name}"' for p in copies)
        report(f"{what}, kept as {names} in {copies[0].parent}")


def keep_version(job_dir: Path, report: Callable[[str], None]) -> None:
    """The transcript and its document, before another transcript takes their place."""
    transcript, output = job_dir / "transcript.json", job_dir / "output"
    documents = [p for p in sorted(output.glob("*(source).md"))
                 if p.is_file() and not p.name.startswith(".")]
    found = [transcript, *documents] if transcript.is_file() else documents
    _say(report, "earlier version: the transcript and the document from before this run",
         keep(job_dir, found, when=transcript.stat().st_mtime if transcript.is_file() else None))


def digests(files: list[Path]) -> dict[str, str]:
    """What the documents say when scriba has just written them, to compare later."""
    return {p.name: hashlib.sha1(p.read_bytes()).hexdigest() for p in files if p.is_file()}


def keep_edited(job_dir: Path, files: list[Path], written: dict[str, str] | None,
                report: Callable[[str], None]) -> None:
    """Keep the documents a person has changed since scriba wrote them.

    `written` is what `digests` returned at the time. A job from before it was recorded
    has none, and there the clock says it: an edit leaves one document newer than the
    ones written with it. With a single document there is nothing to compare, and a
    copy too many costs less than somebody's corrections.
    """
    there = [p for p in files if p.is_file()]
    if not there:
        return
    now, oldest = digests(there), min(p.stat().st_mtime for p in there)

    def edited(path: Path) -> bool:
        if path.name in (written or {}):
            return now[path.name] != written[path.name]
        return len(there) == 1 or path.stat().st_mtime > oldest + _BY_HAND_AFTER

    _say(report, "documents: changed by hand since scriba wrote them",
         keep(job_dir, [p for p in there if edited(p)]))


def put_away(job_dir: Path, folder: Path, report: Callable[[str], None]) -> None:
    """Move a whole folder of documents out of the way, dated by its newest file."""
    files = [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []
    if not files:
        return
    (job_dir / FOLDER).mkdir(exist_ok=True)
    to = _free_name(job_dir / FOLDER, folder.name, max(p.stat().st_mtime for p in files), "")
    folder.rename(to)
    _say(report, f"{folder.name}: the pages about the recording that was here before", [to])
