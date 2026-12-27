"""Voice registry: voice prints that survive across separate recordings.

This is the piece whisperx and every menu bar app are missing. Diarization gives
you SPEAKER_00 / SPEAKER_01, but those labels are arbitrary and start over on every
file: the same person is SPEAKER_00 on Monday and SPEAKER_02 on Tuesday.

Here we keep an archive of embeddings (256-dim, wespeaker-voxceleb-resnet34-LM, the
same ones pyannote already computes during diarization) tied to a name. On the next
recording we compare the new centroids against the archive and the names attach
themselves.

Matching policy, conservative on purpose: an "I don't know" beats a wrong name,
because a wrong name quietly poisons every downstream transcript and then lands in
a summary as if it were a fact.
"""

from __future__ import annotations

import io
import json
import re
import unicodedata
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import VOICES_DIR, write_atomic

REGISTRY_PATH = VOICES_DIR / "registry.json"
EMB_PATH = VOICES_DIR / "embeddings.npy"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between a vector (or batch) and a matrix."""
    return l2norm(a) @ l2norm(b).T


# The accents of Latin, Greek and Cyrillic. In other scripts a combining mark can make
# another letter (the Japanese "ga" is "ka" with a mark), so those are left alone.
_ACCENTS = re.compile("[\u0300-\u036f]")


def name_key(name: str) -> str:
    """What two spellings of one person's name have in common.

    The Mac hands over "José" in two Unicode spellings, and somebody in a hurry types
    "Jose". Taken as they come, that is three people with one voice, and from then on
    every one of them is too close to the others to be recognised.
    """
    bare = _ACCENTS.sub("", unicodedata.normalize("NFKD", name))
    return " ".join(unicodedata.normalize("NFC", bare).casefold().split())


def _spelling(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


@dataclass
class Person:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    note: str = ""
    rows: list[int] = field(default_factory=list)   # rows in the embeddings matrix
    sources: list[str] = field(default_factory=list)
    created: str = field(default_factory=_now)
    updated: str = field(default_factory=_now)


@dataclass
class Match:
    person: Person | None
    score: float
    runner_up: str | None
    runner_up_score: float
    reason: str
    # Borderline: close to someone. Not close enough to decide on its own, so we
    # only hand it to the user as a suggestion. That is the difference between an
    # assistant that gets it wrong in silence and one that says "might be her, check".
    candidate: Person | None = None

    @property
    def accepted(self) -> bool:
        return self.person is not None


def print_origin(job: str, voice: str, separation: str, source: str = "") -> dict[str, str]:
    """Which voice of which recording a print is, as the registry keeps it."""
    return {"job": job, "voice": voice, "separation": separation, "source": source}


def _one_voice(a: dict[str, str] | None, b: dict[str, str] | None) -> bool:
    """Whether two origins are the same voice. The file name is not part of it: it is
    there to be read, and a recording can be given another one."""
    return bool(a and b) and all(a.get(k) == b.get(k) for k in ("job", "voice", "separation"))


class VoiceRegistry:
    """Append-only archive of voice prints.

    The `emb` matrix grows by one row per enrollment; `Person.rows` indexes the rows
    that belong to that person. We never delete rows (the indices would end up
    misaligned): `forget` drops the person and leaves their rows orphaned, harmless.

    `origins` says where a row came from: the job, the voice in it, and which
    separation of the voices that label belongs to, since labels start over every
    time. It is what lets a corrected name take back its own print and no other. A
    registry from before it was kept has none, and its rows are recognised by being
    the same print. It is stored beside the people and not inside them, so that a
    scriba from before it can still read the file.
    """

    def __init__(self) -> None:
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        self.people: dict[str, Person] = {}
        self.emb: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.origins: dict[int, dict[str, str]] = {}
        self._load()

    # ------------------------------------------------------------------ I/O
    def _load(self) -> None:
        if REGISTRY_PATH.exists():
            raw = json.loads(REGISTRY_PATH.read_text())
            self.people = {p["id"]: Person(**p) for p in raw.get("people", [])}
            self.origins = {int(row): origin
                            for row, origin in raw.get("prints", {}).items()}
        if EMB_PATH.exists():
            self.emb = np.load(EMB_PATH)

    def save(self) -> None:
        """Write both halves, embeddings first, each through a rename.

        The registry stores row numbers into the embedding matrix, so the two
        files have to agree. Writing the registry first and the matrix second
        meant that losing the second write left names pointing at rows that do
        not exist, which is the one state this module exists to prevent. This
        order leaves an unreferenced row instead, which costs nothing.
        """
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.save(buf, self.emb)
        write_atomic(EMB_PATH, buf.getvalue())
        # A row nobody holds any more has no origin worth keeping, and a row number
        # past the end would be handed to the next print together with it.
        held = {r for p in self.people.values() for r in p.rows if 0 <= r < len(self.emb)}
        self.origins = {r: o for r, o in self.origins.items() if r in held}
        write_atomic(REGISTRY_PATH, json.dumps(
            {"version": 1, "people": [p.__dict__ for p in self.people.values()],
             "prints": {str(r): o for r, o in sorted(self.origins.items())}},
            indent=2, ensure_ascii=False,
        ))

    # ---------------------------------------------------------------- reads
    def by_name(self, name: str) -> Person | None:
        # As it is spelled first: a registry from before `name_key` can hold both
        # spellings as two people, and each is then still reachable by its own.
        for key in (_spelling, name_key):
            for p in self.people.values():
                if key(name) in {key(n) for n in (p.name, *p.aliases)}:
                    return p
        return None

    def vectors_of(self, person: Person) -> np.ndarray:
        width = self.emb.shape[1] if self.emb.ndim == 2 else 0
        # Rows that fall outside the matrix are dropped rather than indexed. They
        # only appear when the two files have come apart, and an IndexError here
        # would take down every later transcription at the identify step.
        rows = [r for r in person.rows if 0 <= r < len(self.emb)]
        if not rows:
            return np.zeros((0, width), dtype=np.float32)
        return self.emb[rows]

    def centroid_of(self, person: Person) -> np.ndarray | None:
        v = self.vectors_of(person)
        if len(v) == 0:
            return None
        return l2norm(l2norm(v).mean(axis=0))

    # -------------------------------------------------------------- writes
    def enroll(
        self,
        name: str,
        embedding: np.ndarray,
        *,
        source: str = "",
        aliases: list[str] | None = None,
        note: str = "",
        origin: dict[str, str] | None = None,
    ) -> Person:
        """Add a voice print to a person, creating the person if they do not exist.

        `origin` is `print_origin(...)`. A voice of a recording files one print: naming
        it again after the voices were separated again replaces the one it had.
        """
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(embedding)):
            raise ValueError("invalid embedding (contains NaN/inf)")

        self._forget_missing_rows()

        if self.emb.size == 0:
            self.emb = np.zeros((0, embedding.shape[0]), dtype=np.float32)
        elif self.emb.shape[1] != embedding.shape[0]:
            raise ValueError(
                f"embedding dimension {embedding.shape[0]} != registry {self.emb.shape[1]}; "
                "you switched embedding model: start from a fresh registry"
            )

        person = self.by_name(name)
        if person is not None:
            # Re-running `scriba name` on the same file is routine (fixing a typo,
            # adding a person). Without this check, each run would pile up an
            # identical copy of the same voice print, which then outweighs the
            # others in the comparison and skews later matches.
            for row in person.rows:
                if 0 <= row < len(self.emb) and self._same_print(embedding, row):
                    if origin:
                        self.origins.setdefault(row, origin)
                    break
            else:
                row = None
            if origin:
                person.rows = [r for r in person.rows
                               if r == row or not _one_voice(self.origins.get(r), origin)]
            if row is not None:
                person.updated = _now()
                if source and source not in person.sources:
                    person.sources.append(source)
                return person
        if person is None:
            person = Person(id=uuid.uuid4().hex[:12], name=name.strip(),
                            aliases=aliases or [], note=note)
            self.people[person.id] = person
        else:
            # Somebody adding an alias for a person already on file meant it: the
            # old code read these two only when creating the person, so the alias
            # was accepted, discarded, and never became findable.
            for alias in aliases or []:
                if alias and alias not in person.aliases:
                    person.aliases.append(alias)
            if note and not person.note:
                person.note = note

        self.emb = np.vstack([self.emb, embedding[None, :]])
        person.rows.append(self.emb.shape[0] - 1)
        if origin:
            self.origins[person.rows[-1]] = origin
        if source and source not in person.sources:
            person.sources.append(source)
        person.updated = _now()
        return person

    def knows_only(self, person: Person, origin: dict[str, str]) -> bool:
        """Whether this voice of this recording is all there is on file for this person."""
        return all(_one_voice(self.origins.get(r), origin) for r in person.rows)

    def _same_print(self, embedding: np.ndarray, row: int) -> bool:
        if self.emb.shape[1] != np.asarray(embedding).size:
            return False
        return float(cosine(np.asarray(embedding).reshape(-1), self.emb[[row]]).max()) > 0.999

    def withdraw(self, origin: dict[str, str], embedding: np.ndarray | None = None, *,
                 source: str = "", keep: str = "",
                 only: Iterable[str] | None = None) -> list[str]:
        """Take back the print this voice of this recording filed, except from `keep`.
        With `only`, from the people of those names and nobody else.

        Returns the names that lost one. Only adding was possible before, so a name typed
        by mistake and corrected left the voice under both, and one bad row is enough:
        `match` takes the best single print. The wrong person was then recognised in the
        next recordings, or neither of the two was.

        A row is this voice's when its origin says so. One whose origin is not known, or
        is the same audio under another file name, is taken back only when it is this
        very print.
        """
        lost: list[str] = []
        for person in list(self.people.values()):
            called = {name_key(n) for n in (person.name, *person.aliases)}
            if keep and name_key(keep) in called:
                continue
            if only is not None and not called & {name_key(n) for n in only}:
                continue
            gone = []
            for row in person.rows:
                known = self.origins.get(row)
                same_job = known is not None and known.get("job") == origin.get("job")
                if _one_voice(known, origin) or (
                        not same_job and embedding is not None and 0 <= row < len(self.emb)
                        and self._same_print(embedding, row)):
                    gone.append(row)
            if not gone:
                continue
            lost.append(person.name)
            person.rows = [r for r in person.rows if r not in gone]
            files = {self.origins.get(r, {}).get("source", source) for r in gone}
            for row in gone:
                self.origins.pop(row, None)
            files -= {self.origins.get(r, {}).get("source") for r in person.rows}
            person.sources = [f for f in person.sources if f not in files]
            person.updated = _now()
            if not person.rows and not person.aliases and not person.note:
                # A misspelling that was corrected. Kept, it would stay in the list of
                # people for ever with nothing to recognise anybody by.
                del self.people[person.id]
        return lost

    def follow(self, job: str, before: str, moved: dict[str, str], after: str) -> bool:
        """The voices of a job have new labels: say so on the prints they filed.

        Without this a name corrected after the voices were separated again would look for
        its print under a label that now belongs to somebody else.
        """
        changed = False
        for row, origin in list(self.origins.items()):
            if (origin.get("job"), origin.get("separation")) == (job, before) \
                    and origin.get("voice") in moved:
                self.origins[row] = {**origin, "voice": moved[origin["voice"]],
                                     "separation": after}
                changed = True
        return changed

    def rename(self, old: str, new: str) -> Person | None:
        p = self.by_name(old)
        if p is None:
            return None
        taken = self.by_name(new)
        if taken is not None and taken.id != p.id:
            # Two people under one name is worse than a refused rename: lookups
            # return whichever comes first, later prints pile onto one of them,
            # and a match can end up reporting somebody as ambiguous with
            # themselves. Merging is a decision, so it is not made here.
            raise ValueError(
                f"{new.strip()!r} is already in the registry. Rename or forget that "
                "one first: two people under one name cannot be told apart afterwards.")
        p.name = new.strip()
        p.updated = _now()
        return p

    def _forget_missing_rows(self) -> None:
        """Drop row numbers that no longer exist, before handing out new ones.

        If the embedding file is lost or truncated, people keep row numbers into a
        matrix that is now shorter. Appending in that state used to hand row 0 to
        the next person enrolled while an older person still claimed it, so a
        stored name ended up pointing at somebody else's voice. Their prints are
        gone either way. Saying so is the only honest option.
        """
        height = len(self.emb)
        for person in self.people.values():
            live = [r for r in person.rows if 0 <= r < height]
            if len(live) != len(person.rows):
                person.rows = live
        self.origins = {r: o for r, o in self.origins.items() if r < height}

    def forget(self, name: str) -> bool:
        p = self.by_name(name)
        if not p:
            return False
        del self.people[p.id]
        return True

    # ----------------------------------------------------------- matching
    def match(
        self,
        embedding: np.ndarray,
        *,
        threshold: float = 0.75,
        suggest_threshold: float = 0.55,
        margin: float = 0.05,
        refused: Iterable[str] = (),
    ) -> Match:
        """Who is this voice?

        `refused` are the names a person has said this voice is not. They are not
        proposed again. Somebody else who scores less than a refused one is only a
        suggestion: the closest voice on file has just been said to be wrong.

        For each person we take the larger of (a) the similarity to the centroid and
        (b) the best similarity to a single voice print. This matters for people
        enrolled in different acoustic settings (phone, room, outdoors), where the
        averaged centroid ends up resembling none of the recordings.
        """
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        # enroll() explains a changed embedding dimension. Matching used to let it
        # through to the matmul, so the same mistake produced a friendly sentence
        # when naming somebody and a numpy traceback when transcribing.
        width = self.emb.shape[1] if self.emb.ndim == 2 else 0
        if width and embedding.shape[0] != width:
            raise ValueError(
                f"embedding dimension {embedding.shape[0]} != registry {width}; "
                "you switched embedding model: start from a fresh registry")
        if not np.all(np.isfinite(embedding)) or not self.people:
            return Match(None, 0.0, None, 0.0,
                         "empty registry" if not self.people else "invalid embedding")

        scores: list[tuple[float, Person]] = []
        for p in self.people.values():
            vecs = self.vectors_of(p)
            if len(vecs) == 0:
                continue
            per_sample = cosine(embedding, vecs).reshape(-1)
            centroid = self.centroid_of(p)
            best = float(per_sample.max())
            if centroid is not None:
                best = max(best, float(cosine(embedding, centroid[None, :]).reshape(-1)[0]))
            scores.append((best, p))

        if not scores:
            return Match(None, 0.0, None, 0.0, "no voice prints in the registry")

        scores.sort(key=lambda t: t[0], reverse=True)
        # Two spellings of one name, on file from before they counted as one person, are
        # not two people too close to call.
        seen: set[str] = set()
        scores = [(v, p) for v, p in scores
                  if name_key(p.name) not in seen and not seen.add(name_key(p.name))]
        no = {name_key(n) for n in refused}
        ruled_out = max((v for v, p in scores if name_key(p.name) in no), default=0.0)
        scores = [(v, p) for v, p in scores if name_key(p.name) not in no]
        if not scores:
            return Match(None, 0.0, None, 0.0,
                         "the only voices on file it resembles were refused by hand")
        top_score, top = scores[0]
        second_score, second = (scores[1] if len(scores) > 1 else (0.0, None))
        second_name = second.name if second else None

        if top_score < suggest_threshold:
            return Match(None, top_score, second_name, second_score,
                         f"no useful similarity (the closest is {top.name} at "
                         f"{top_score:.3f}, below {suggest_threshold:.2f}): "
                         "most likely a new voice")
        if top_score < threshold:
            return Match(None, top_score, second_name, second_score,
                         f"could be {top.name} ({top_score:.3f}). That is under the "
                         f"certainty threshold ({threshold:.2f}), so confirm it yourself",
                         candidate=top)
        if top_score - second_score < margin and second is not None:
            return Match(None, top_score, second_name, second_score,
                         f"ambiguous: {top.name} {top_score:.3f} against {second.name} "
                         f"{second_score:.3f}, they are too close to each other "
                         f"(margin < {margin:.2f})",
                         candidate=top)
        if ruled_out > top_score:
            return Match(None, top_score, second_name, second_score,
                         f"could be {top.name} ({top_score:.3f}), but it resembles more a "
                         "person you said it is not, so confirm it yourself",
                         candidate=top)
        return Match(top, top_score, second_name, second_score, "accepted")

    def summary(self) -> list[dict]:
        out = []
        for p in self.people.values():
            out.append({
                "name": p.name,
                "aliases": ", ".join(p.aliases),
                "prints": len(p.rows),
                "recordings": len(p.sources),
                "updated": p.updated,
            })
        return sorted(out, key=lambda d: d["name"].casefold())
