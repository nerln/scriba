#!/usr/bin/env python3
"""How much of the speech in a recording has no words over it.

    python tools/speech-coverage.py                     every job in the library
    python tools/speech-coverage.py mario reg-52        the jobs whose name contains one of these
    python tools/speech-coverage.py --json out.json     the same numbers, for a before and after
    python tools/speech-coverage.py --transcript new/   words from new/<job>.json instead of the job's own

Speech is what the diarizer heard: the union of its turns, so two people talking at
once count once. Text is where the aligner put the words. What is left over is
printed three ways, because each one hides something the others show:

  doc    gaps of two seconds or more between one sentence and the next, the way the
         figure in the document counts them. Blind to words missing inside a sentence.
  word   gaps of `--min-gap` or more between one word and the next, with every word
         held to `--max-word` seconds. The aligner has to put the words it is given
         somewhere, and when whisper skipped a sentence it stretches the word before
         the hole over it, which reads as covered.
  rate   words per minute of speech. A transcript that covers more by saying more
         shows it here, one that covers more by stretching does not.

Nothing here reads or prints a word of what was said: only times and counts, so the
output can be kept next to the code. It needs no model and no GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

JOBS = Path(os.environ.get("SCRIBA_HOME", Path.home() / ".scriba")) / "jobs"


def union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def minus(spans: list[tuple[float, float]],
          holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """What is left of `spans` once `holes` are taken out. Both already merged."""
    out = []
    for a, b in spans:
        cursor = a
        for x, y in holes:
            if y <= cursor:
                continue
            if x >= b:
                break
            if x > cursor:
                out.append((cursor, x))
            cursor = max(cursor, y)
        if cursor < b:
            out.append((cursor, b))
    return out


def total(spans: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in spans)


def word_spans(segments: list[dict], max_word: float) -> list[tuple[float, float]]:
    """Where the words are, each held to `max_word` seconds.

    A sentence the aligner gave up on has no word times, and covers one `max_word` per
    word from its start: three words over thirty seconds do not cover thirty seconds.
    """
    out = []
    for seg in segments:
        timed = [w for w in seg.get("words") or [] if "start" in w and "end" in w]
        if timed:
            out += [(float(w["start"]), min(float(w["end"]), float(w["start"]) + max_word))
                    for w in timed]
        elif said := (seg.get("text") or "").split():
            start = float(seg["start"])
            out.append((start, min(float(seg["end"]), start + max_word * len(said))))
    return out


def measure(turns: list[dict], segments: list[dict], *, min_gap: float = 1.0,
            max_word: float = 1.0) -> dict:
    speech = union([(float(t["start"]), float(t["end"])) for t in turns])
    # A window left empty comes back as a segment with no text and its whole span.
    sentences = union([(float(s["start"]), float(s["end"])) for s in segments
                       if (s.get("text") or "").strip()
                       and s.get("start") is not None and s.get("end") is not None])
    words = union(word_spans(segments, max_word))
    doc = [g for g in minus(speech, sentences) if g[1] - g[0] >= 2.0]
    fine = [g for g in minus(speech, words) if g[1] - g[0] >= min_gap]
    n = sum(len((s.get("text") or "").split()) for s in segments)
    seconds = total(speech)
    return {
        "speech": round(seconds, 1),
        "doc_missing": round(total(doc), 1),
        "doc_share": round(total(doc) / seconds, 4) if seconds else 0.0,
        "word_missing": round(total(fine), 1),
        "word_share": round(total(fine) / seconds, 4) if seconds else 0.0,
        "gaps": [[round(a, 2), round(b, 2)] for a, b in fine],
        "words": n,
        "words_per_min": round(n / seconds * 60, 1) if seconds else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", nargs="*", help="only the jobs whose folder name contains this")
    p.add_argument("--transcript", type=Path, metavar="DIR",
                   help="read the words from DIR/<job>.json")
    p.add_argument("--min-gap", type=float, default=1.0)
    p.add_argument("--max-word", type=float, default=1.0)
    p.add_argument("--json", type=Path, metavar="FILE")
    a = p.parse_args()

    out = {}
    print(f"{'job':44} {'lang':4} {'speech':>7} {'doc':>6} {'word':>6} {'rate':>6}")
    for job in sorted(JOBS.iterdir()):
        if a.jobs and not any(want in job.name for want in a.jobs):
            continue
        source = a.transcript / f"{job.name}.json" if a.transcript else job / "transcript.json"
        if not source.is_file() or not (job / "diarization.json").is_file():
            continue
        turns = json.loads((job / "diarization.json").read_text())
        heard = json.loads(source.read_text())
        if not turns:
            continue
        m = measure(turns, heard["segments"], min_gap=a.min_gap, max_word=a.max_word)
        m["language"] = heard.get("language", "")
        out[job.name] = m
        print(f"{job.name[:44]:44} {m['language']:4} {m['speech']:6.0f}s "
              f"{m['doc_share']:6.1%} {m['word_share']:6.1%} {m['words_per_min']:6.0f}")
    if out:
        speech = sum(m["speech"] for m in out.values())
        print(f"{'all of them':44} {'':4} {speech:6.0f}s "
              f"{sum(m['doc_missing'] for m in out.values()) / speech:6.1%} "
              f"{sum(m['word_missing'] for m in out.values()) / speech:6.1%} "
              f"{sum(m['words'] for m in out.values()) / speech * 60:6.0f}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
