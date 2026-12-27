#!/usr/bin/env python3
"""A conversation whose every word is known, transcribed by scriba and scored.

    python tools/known-conversation.py --lang es
    python tools/known-conversation.py --lang es --set asr_timestamps=false vad_onset=0.5

FLEURS (public, read speech) clip by clip hides the failure that matters on a real
recording: a window with several people in it, one near the phone and one across the
table, where whisper writes some of the sentences and leaves the others out. So this
strings the clips together into one recording: different voices, some of them up to
18 dB quieter, short pauses, a little noise under everything. The clips are taken in
file order, and the levels, the pauses and the noise come from a fixed seed, so two
runs hear the same audio.

It then runs scriba.asr.transcribe, the same code a real recording goes through, and
scores the words. Deletions are what coverage is about; insertions are the words
nobody said, and a change that lowers the first by raising the second has not worked.
Needs the FLEURS clips that tools/wer-benchmark.py downloads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
RATE = 16_000


def build(rows: list[dict], *, noise_db: float, seed: int = 7):
    """One recording out of many clips, as float32 mono at 16 kHz."""
    import numpy as np
    import whisperx

    rng = np.random.default_rng(seed)
    out = [np.zeros(RATE // 2, np.float32)]
    for row in rows:
        x = whisperx.load_audio(row["wav"])
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 10 ** (-22 / 20)
        out.append((x * 10 ** (-rng.choice([0, 6, 12, 18]) / 20)).astype(np.float32))
        out.append(np.zeros(int(rng.uniform(0.2, 1.2) * RATE), np.float32))
    audio = np.concatenate(out)
    noise = rng.normal(size=len(audio)).astype(np.float32)
    return np.clip(audio + noise * 10 ** (noise_db / 20), -1, 1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", default="es")
    p.add_argument("--clips", type=int, default=24)
    p.add_argument("--noise-db", type=float, default=-52.0)
    p.add_argument("--cache", type=Path, default=Path.home() / ".scriba" / "fleurs")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                   help="scriba settings to change, values as JSON")
    p.add_argument("--json", type=Path)
    a = p.parse_args()

    import soundfile as sf

    from scriba import asr
    from scriba.config import Settings

    spec = importlib.util.spec_from_file_location("wer", HERE / "wer-benchmark.py")
    wer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wer)

    changes = {}
    for item in a.set:
        name, _, value = item.partition("=")
        try:
            changes[name] = json.loads(value)
        except ValueError:
            changes[name] = value
    s = Settings(**{**changes, "language": a.lang})
    s.validate()

    rows = wer.load_samples(a.lang, a.clips, a.cache)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "conversation.wav"
        audio = build(rows, noise_db=a.noise_db)
        sf.write(wav, audio, RATE)
        t0 = time.perf_counter()
        heard = asr.transcribe(wav, s, progress=False)
        took = time.perf_counter() - t0
    said = " ".join(seg["text"] for seg in heard.segments)
    whole = [{"reference": " ".join(r["reference"] for r in rows)}]
    m = wer.score([said], whole, a.lang)
    n = m["reference_words"]
    result = {"lang": a.lang, "set": changes, "audio_s": round(len(audio) / RATE, 1),
              "stage_s": round(took, 1), **m}
    print(f"{a.lang} {json.dumps(changes)}: {result['audio_s']:.0f} s of audio in {took:.0f} s, "
          f"{n} words, WER {m['wer']:.2%} (missing {m['deletions'] / n:.2%}, "
          f"added {m['insertions'] / n:.2%}, wrong {m['substitutions'] / n:.2%})")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
