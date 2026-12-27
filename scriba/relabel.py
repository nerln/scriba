"""Which voice of a new separation is each voice of the old one.

SPEAKER_00 is a position. The voices of a recording are separated again with another
number of people, with `--force diar` or by a newer model, and the labels start over. A
name typed on SPEAKER_00 belongs to whoever was speaking there, so it has to be carried
to the label that person has now, or not at all.

The audio is the same, so the two separations can be laid one over the other: the voice
that speaks at the same moments is the same person. The voice prints can only say no.
They are averages, and when an old voice held two people its print resembles both.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from .voices import cosine

# Each of the two voices has to be at least this much of the other. Half a voice is not
# a match: when somebody runs a recording again because two people came out as one, the
# name typed on that voice belongs to one of the halves and nothing here knows which.
MOSTLY = 0.75
# From here on, part of the old voice may be in the new one.
PARTLY = 0.20
# A new voice this much closer to the old print than the one the times point at, and
# close enough to mean something, is a reason not to decide. The second half matters
# when another model made the prints: compared across models, they say nothing.
CLOSER = 0.05
ALIKE = 0.55

Turn = tuple[float, float, str]


def seconds(turns: Iterable[Turn]) -> dict[str, float]:
    """How long each voice speaks."""
    out: dict[str, float] = {}
    for start, end, label in turns:
        out[label] = out.get(label, 0.0) + (end - start)
    return out


def shared(old: list[Turn], new: list[Turn]) -> dict[str, dict[str, float]]:
    """For each old voice, the seconds each new voice speaks at the same moments."""
    out: dict[str, dict[str, float]] = {label: {} for _, _, label in old}
    if not old or not new:
        return out
    starts = np.array([t[0] for t in new], dtype=float)
    ends = np.array([t[1] for t in new], dtype=float)
    for start, end, label in old:
        both = np.minimum(ends, end) - np.maximum(starts, start)
        for i in np.nonzero(both > 0)[0]:
            out[label][new[i][2]] = out[label].get(new[i][2], 0.0) + float(both[i])
    return out


def follow(old: list[Turn], new: list[Turn], *,
           old_prints: Mapping[str, np.ndarray] | None = None,
           new_prints: Mapping[str, np.ndarray] | None = None,
           names: Mapping[str, str] | None = None) -> dict[str, str]:
    """Old label to new label, only where the match is clear.

    `names` are the names typed on the old voices. Two old voices with one name are one
    person the first separation had cut in two, and together they can be the whole of a
    new one, though neither is by itself.
    """
    overlap, before, after = shared(old, new), seconds(old), seconds(new)
    who = {label: (names or {}).get(label) or label for label in before}
    out: dict[str, str] = {}
    for label, there in overlap.items():
        if not there:
            continue
        best = max(there, key=there.get)
        of_new = sum(o.get(best, 0.0) for other, o in overlap.items() if who[other] == who[label])
        if there[best] < MOSTLY * before[label] or of_new < MOSTLY * after[best]:
            continue
        if _denied(label, best, old_prints or {}, new_prints or {}):
            continue
        out[label] = best
    # Two people who talked over each other all the time can both be most of one voice.
    claims: dict[str, set[str]] = {}
    for label, to in out.items():
        claims.setdefault(to, set()).add(who[label])
    return {label: to for label, to in out.items() if len(claims[to]) == 1}


def _denied(label: str, best: str, old_prints: Mapping[str, np.ndarray],
            new_prints: Mapping[str, np.ndarray]) -> bool:
    was = old_prints.get(label)
    if was is None or best not in new_prints:
        return False
    was = np.asarray(was, dtype=np.float32).reshape(-1)
    like = {n: float(cosine(was, np.asarray(p, dtype=np.float32).reshape(1, -1))[0])
            for n, p in new_prints.items() if np.asarray(p).size == was.size}
    if best not in like:
        return False
    closest = max(like.values())
    return closest >= ALIKE and closest > like[best] + CLOSER


def alike(old: np.ndarray | None, new: np.ndarray | None, at_least: float) -> bool:
    """Whether two prints are close enough to be one person. Without both, no."""
    near = _nearness(old, new)
    return near is not None and near >= at_least


def unlike(old: np.ndarray | None, new: np.ndarray | None) -> bool:
    """Whether two prints say it is somebody else. Without both, they say nothing."""
    near = _nearness(old, new)
    return near is not None and near < ALIKE


def _nearness(old: np.ndarray | None, new: np.ndarray | None) -> float | None:
    if old is None or new is None:
        return None
    a, b = np.asarray(old, dtype=np.float32).reshape(-1), np.asarray(new, dtype=np.float32)
    return float(cosine(a, b.reshape(1, -1))[0]) if a.size == b.size else None


def perhaps(label: str, old: list[Turn], new: list[Turn]) -> list[str]:
    """The new voices an old one may be part of, the likeliest first."""
    before, after = seconds(old), seconds(new)
    there = shared([t for t in old if t[2] == label], new).get(label, {})
    return [n for n, s in sorted(there.items(), key=lambda x: -x[1])
            if s >= PARTLY * before[label] or s >= PARTLY * after[n]]


def agree(document: list[Turn], voices: list[Turn]) -> bool:
    """Whether the labels of a document mean the voices of this separation.

    A line of a document goes to whoever speaks most of it, so in a document made from
    these voices the two agree nearly everywhere. Lines where nobody speaks say nothing.
    """
    if not document or not voices:
        return True
    starts = np.array([t[0] for t in voices], dtype=float)
    ends = np.array([t[1] for t in voices], dtype=float)
    said: dict[str, list[float]] = {}
    for start, end, label in document:
        totals: dict[str, float] = {}
        both = np.minimum(ends, end) - np.maximum(starts, start)
        for i in np.nonzero(both > 0)[0]:
            totals[voices[i][2]] = totals.get(voices[i][2], 0.0) + float(both[i])
        if not totals:
            continue
        right, all_ = said.setdefault(label, [0.0, 0.0])
        said[label] = [right + (end - start) * (totals.get(label, 0.0) >= max(totals.values())),
                       all_ + (end - start)]
    if not said:
        return True
    return (sum(r for r, _ in said.values()) >= 0.9 * sum(a for _, a in said.values())
            and all(r >= 0.5 * a for r, a in said.values()))
