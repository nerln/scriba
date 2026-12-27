#!/usr/bin/env python3
"""Turn what a run of scriba left behind into what docs/index.html shows.

The page plays three recordings, lights the word being said and shows the files that
came out. All of that is data, and this script is the only thing that writes it:

    docs/js/recordings.js   words with their times, voices, names, files
    docs/audio/<name>.m4a   the sound, mono
    docs/index.html         the same lines as plain text, between the marker comments,
                            for a reader without JavaScript

Give it the job folders of real runs, in the Python scriba is installed in:

    python tools/site-data.py ~/.scriba/jobs/the-clock-keeper-* ~/.scriba/jobs/up-the-tower-*
    python tools/site-data.py JOB --audio FOLDER      # the sound from FOLDER/<name>.wav

The film of the page is one more recording, called film or launch-film, without a sound
of its own: its lines go under the video and light up with it.

Or a folder of stand-ins, <name>.words.json beside <name>.wav:

    python tools/site-data.py FOLDER

The files are made by scriba/export.py itself. For a job they are first written with the
names the job has and compared with the ones on disk, and a difference stops the script,
so the page cannot show a format scriba does not write. Then they are written again with a
mark where each name goes, which is how the page puts in the names a visitor types.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scriba import export  # noqa: E402

DOCS = ROOT / "docs"
DATA = DOCS / "js" / "recordings.js"
PAGE = DOCS / "index.html"
AUDIO = DOCS / "audio"
BEFORE = "window.scribaRecordings = "

# The order the page meets them in. The people of the first are the ones the others know.
ORDER = ["the-clock-keeper", "up-the-tower", "voice-message", "film"]
OTHER_NAMES = {"launch-film": "film"}
FORMATS = ["source", "md", "txt", "srt", "vtt", "json"]
# Only for the stand-ins, which have voices and no run behind them. A job says its own.
STAND_IN = {
    "the-clock-keeper": {"SPEAKER_00": {"name": "Nora", "how": "typed"},
                         "SPEAKER_01": {"name": "Leo", "how": "typed"}},
    "up-the-tower": {"SPEAKER_00": {"name": "Nora", "how": "registry"},
                     "SPEAKER_01": {"name": "Leo", "how": "registry"}},
    "voice-message": {"SPEAKER_00": {"name": "Leo", "how": "maybe"}},
}
LANGUAGES = {"en": "English", "it": "Italian", "es": "Spanish"}
PAUSE = 4.0     # WordTrack.paragraphs: one voice that goes on after this starts a new line


def mark(n: int) -> str:
    """Where the name of voice n goes: a private-use character no recording has in it."""
    return chr(0xE000 + n)


def lines_of(words: list[list]) -> list[list[list]]:
    """The words cut into lines the way the app's player cuts them (WordTrack.swift)."""
    lines: list[list[list]] = []
    for word in words:
        before = lines[-1][-1] if lines else None
        if before and before[3] == word[3] and word[0] - before[1] <= PAUSE:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def render(meta: dict, turns: list[dict], segments: list[dict], names: dict[str, str],
           matches: list[dict]) -> dict[str, str]:
    """The text of every format, from the functions write_all calls."""
    language = meta.get("language", "en")
    recorded = meta.get("recorded")
    if isinstance(recorded, str):
        recorded = datetime.fromisoformat(recorded)
    keep = ("duration", "source_file", "speaker_stats", "unresolved", "recorded_source",
            "device", "untranscribed_seconds", "speech_seconds", "untranscribed_gaps",
            "language_doubt", "other_languages", "word_level", "older_recipe",
            "voices_missing", "names_not_carried")
    source = export.source_doc(turns, title=meta.get("title", ""), names=names,
                               recorded=recorded, language=language,
                               **{k: meta[k] for k in keep if meta.get(k) is not None})
    return {
        "source": source,
        "md": export.markdown(turns, names=names, language=language),
        "txt": export.plain(turns, names=names, language=language),
        "srt": export.srt(segments, names=names, language=language),
        "vtt": export.vtt(segments, names=names, language=language),
        "json": export.payload_json(meta=meta, segments=segments, turns=turns, names=names,
                                    matches=matches),
    }


def with_marks(stem: str, meta: dict, turns: list[dict], segments: list[dict],
               names: dict[str, str], matches: list[dict]) -> list[dict]:
    """The files with a mark for every voice, in the order of their labels.

    Only for the first recording, which is the one whose files the page opens.
    """
    if stem != ORDER[0]:
        return []
    order = sorted(names)
    marks = {label: mark(i) for i, label in enumerate(order)}
    known = {names[label]: marks[label] for label in order}
    matches = [{**m, **{k: known.get(m.get(k), m.get(k)) for k in ("name", "candidate")}}
               for m in matches]
    texts = render(meta, turns, segments, marks, matches)
    return [{"name": export.FILENAMES[f].format(stem=stem), "format": f, "text": texts[f]}
            for f in FORMATS]


def from_job(job: Path) -> dict:
    """A recording of the page from the folder scriba keeps for it."""
    found = [p for p in (job / "output").glob("*.json")]
    if len(found) != 1:
        sys.exit(f"{job}: expected one .json in output/, found {len(found)}")
    stem = found[0].stem
    data = json.loads(found[0].read_text())
    meta, turns, segments = data["meta"], data["turns"], data["segments"]
    names, matches = data["names"], data["speaker_matches"]

    again = render(meta, turns, segments, names, matches)
    for fmt, text in again.items():
        path = job / "output" / export.FILENAMES[fmt].format(stem=stem)
        if path.exists() and path.read_text() != text:
            sys.exit(f"{path} is not what scriba/export.py writes now. Write the documents "
                     f"again with `scriba export`, then run this script again.")

    state = json.loads((job / "state.json").read_text())
    voices = {}
    for match in matches:
        label = match["speaker"]
        # A name the registry applied has the score it was applied with. One that was
        # only offered is a question on the page, whatever was answered afterwards.
        how = ("registry" if match.get("name") else "maybe" if match.get("candidate")
               else "typed" if label in names else "new")
        voices[label] = {"name": match.get("name") or match.get("candidate")
                         or names.get(label), "how": how}
        if how in ("registry", "maybe"):
            voices[label]["score"] = round(float(match["score"]), 2)
    if stem == ORDER[0]:
        # The page starts this one from nothing, so its names are the ones typed.
        voices = {label: {"name": name, "how": "typed"} for label, name in names.items()}
    return {"stem": stem, "words": json.loads((job / "words.json").read_text()),
            "duration": meta.get("duration", 0.0), "language": meta.get("language", "en"),
            "voices": voices, "sound": Path(state.get("source", "")),
            "files": with_marks(stem, meta, turns, segments, names, matches)}


def from_words(path: Path, sound: Path) -> dict:
    """A recording of the page from a file of words, while there is no run to read."""
    stem = path.name.removesuffix(".words.json")
    words = json.loads(path.read_text())
    # Labels start over in every recording, so one voice alone is the first one.
    labels = {old: f"SPEAKER_{i:02d}" for i, old in enumerate(sorted({w[3] for w in words}))}
    words = [[start, end, text, labels[who]] for start, end, text, who in words]
    voices = STAND_IN.get(stem, {})
    names = {label: v["name"] for label, v in voices.items() if v["how"] != "maybe"}

    turns, segments, speech = [], [], {}
    for line in lines_of(words):
        who = line[0][3]
        turns.append({"speaker": who, "start": line[0][0], "end": line[-1][1],
                      "text": " ".join(w[2] for w in line), "confidence": 1.0})
        speech[who] = round(speech.get(who, 0.0) + line[-1][1] - line[0][0], 2)
        sentence: list[list] = []
        for word in line:
            sentence.append(word)
            if word[2][-1] in ".?!" or word is line[-1]:
                segments.append({
                    "start": sentence[0][0], "end": sentence[-1][1],
                    "text": " ".join(w[2] for w in sentence), "speaker": who,
                    "words": [{"word": w[2], "start": w[0], "end": w[1], "speaker": who}
                              for w in sentence]})
                sentence = []
    meta = {"title": stem, "duration": length_of(sound) or words[-1][1], "language": "en",
            "source_file": f"{stem}.m4a", "speaker_stats": speech, "unresolved": []}
    matches = [{"speaker": label, "name": v["name"]} for label, v in voices.items()
               if v["how"] == "registry"]
    return {"stem": stem, "words": words, "duration": meta["duration"], "language": "en",
            "voices": voices, "sound": sound, "stand_in": True,
            "files": with_marks(stem, meta, turns, segments, names, matches)}


def length_of(sound: Path) -> float | None:
    """Seconds of a recording, or None where there is no file or nothing to ask."""
    if not sound.is_file():
        return None
    asked = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(sound)], capture_output=True, text=True)
    return round(float(asked.stdout), 2) if asked.returncode == 0 and asked.stdout.strip() else None


def encode(sound: Path, to: Path) -> None:
    """Mono AAC at 64 kbit/s, with the index in front so it plays before it is all here."""
    to.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(sound), "-vn", "-ac", "1",
                    "-ar", "44100", "-c:a", "aac", "-b:a", "64k", "-map_metadata", "-1",
                    "-movflags", "+faststart", str(to)], check=True)


def clock(seconds: float) -> str:
    return export.hhmmss(seconds)


def as_html(recording: dict, *, film: bool = False) -> str:
    """The lines as the page has them before any script runs, names already written."""
    out, met = [], set()
    for line in lines_of(recording["words"]):
        label = line[0][3]
        voice = recording["voices"].get(label, {})
        how = voice.get("how")
        named = how in ("typed", "registry")
        name = voice["name"] if named else export.display(label, None)
        who = f'<span class="who">{html.escape(name)}<span class="colon">:</span></span>'
        text = html.escape(" ".join(w[2] for w in line), quote=False)
        if film:
            # Under a film the lines are short and close together, and have no minutes.
            asks = ' class="asks"' if name == "You" else ""
            out.append(f"        <li{asks}>{who} <p>{text}</p></li>")
            continue
        cell = f'<div class="cell"><span class="at">{clock(line[0][0])}</span> {who}</div>'
        note = {"registry": "from the voice registry",
                "maybe": f"Maybe \u201c{voice.get('name')}\u201d?"}.get(how)
        if note and label not in met:
            cell = f'<div>{cell} <span class="from">{html.escape(note)}</span></div>'
        met.add(label)
        bare = "" if named else ' class="bare"'
        out.append(f"        <li{bare}>{cell} <p>{text}</p></li>")
    return "\n".join(out)


def document(recording: dict) -> str:
    """The document as text, with the names it was saved with."""
    text = recording["files"][0]["text"]
    for i, label in enumerate(sorted(recording["voices"])):
        text = text.replace(mark(i), recording["voices"][label]["name"])
    return html.escape(text.strip(), quote=False)


def put_in_page(recordings: dict[str, dict]) -> None:
    page = PAGE.read_text()
    if ORDER[0] in recordings:
        page = re.sub(r"(<!-- document -->).*?(<!-- end: document -->)",
                      lambda m: m[1] + document(recordings[ORDER[0]]) + m[2], page, flags=re.S)
    for stem, recording in recordings.items():
        start, end = f"<!-- lines: {stem} -->", f"<!-- end: {stem} -->"
        if start not in page:
            print(f"{PAGE.name}: no place for {stem}, skipped")
            continue
        page = re.sub(re.escape(start) + r".*?" + re.escape(end),
                      lambda _: f"{start}\n{as_html(recording, film=stem == 'film')}\n"
                                f"        {end}", page, flags=re.S)
    PAGE.write_text(page)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path, help="job folders, or one of stand-ins")
    ap.add_argument("--audio", type=Path, help="take the sound from <name>.wav in here")
    ap.add_argument("--no-audio", action="store_true", help="leave docs/audio as it is")
    args = ap.parse_args()

    read: list[dict] = []
    for folder in args.folders:
        folder = folder.expanduser()
        if (folder / "state.json").exists():
            read.append(from_job(folder))
        else:
            for p in sorted(folder.glob("*.words.json")):
                stem = p.name.removesuffix(".words.json")
                # What the page plays is what gets measured, when it is not made again.
                read.append(from_words(p, AUDIO / f"{stem}.m4a" if args.no_audio
                                       else (args.audio or folder) / f"{stem}.wav"))
    if not read:
        sys.exit("nothing to read: no state.json and no *.words.json in there")

    recordings = {}
    if DATA.exists():
        recordings = json.loads(DATA.read_text().split(BEFORE, 1)[1].rstrip().rstrip(";"))
    for r in read:
        stem, sound = r.pop("stem"), r.pop("sound")
        stem = OTHER_NAMES.get(stem, stem)
        if stem not in ORDER:
            sys.exit(f"{stem}: the page has no place for it, only for {', '.join(ORDER)}")
        if args.audio:
            sound = args.audio / f"{stem}.wav"
        if stem != "film" and not args.no_audio:
            if not sound.is_file():
                sys.exit(f"{stem}: no sound at {sound}. Say where it is with --audio")
            encode(sound, AUDIO / f"{stem}.m4a")
        r["language"] = LANGUAGES.get(r["language"], r["language"])
        recordings[stem] = r
        hows = ", ".join(f"{k} {v['name']} ({v['how']})" for k, v in r["voices"].items())
        print(f"{stem}: {len(r['words'])} words, {len(lines_of(r['words']))} lines, {hows}")
        if stem == "voice-message" and not any(v["how"] == "maybe" for v in r["voices"].values()):
            print("  the page asks a question about this one, and this run was sure or had no "
                  "idea. Pick a recording with a similarity between 0.55 and 0.75")

    DATA.parent.mkdir(parents=True, exist_ok=True)
    ordered = {k: recordings[k] for k in ORDER if k in recordings}
    DATA.write_text("// Written by tools/site-data.py. Do not edit by hand.\n" + BEFORE
                    + json.dumps(ordered, ensure_ascii=False, separators=(",", ":")) + ";\n")
    if PAGE.exists():
        put_in_page(ordered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
