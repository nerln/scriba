"""A whole pass of `scriba conversations`, with a stand-in for the model, and what it cleans.

Everything here is invented: Ada made the recording, at a boat fair, and met Rafiq, Lucía
and a rope maker.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from scriba import conversations as conv


def turn(a, b, who):
    return {"start": a, "end": b, "speaker": who}


def said(a, b, who, text):
    return {"start": a, "end": b, "speaker": who, "text": text}


FAIR_DIA = [turn(0, 40, "SPEAKER_00"), turn(40, 90, "SPEAKER_01"),
            turn(300, 340, "SPEAKER_00"), turn(340, 400, "SPEAKER_02"),
            turn(600, 640, "SPEAKER_00"), turn(640, 700, "SPEAKER_03")]
FAIR_TURNS = [
    said(0, 40, "SPEAKER_00", "Hi, I'm Ada. I draw harbour maps at the university and I would "
                              "like to know how long it takes you to build a ferry these days."),
    said(40, 90, "SPEAKER_01", "I'm Rafiq, the CTO of Lake Boats. A ferry takes about a year, "
                               "most of it waiting for the engine. I'll send you the drawings on "
                               "Monday."),
    said(300, 340, "SPEAKER_00", "Hola, ¿qué hacéis en este puesto? Yo dibujo mapas de puertos y "
                                 "me interesa saber cómo pintáis los barcos."),
    said(340, 400, "SPEAKER_02", "Soy Lucía. Pintamos barcos de madera, sobre todo en invierno, "
                                 "cuando están fuera del agua y hay tiempo para secar. Muchas "
                                 "gracias por venir."),
    said(600, 640, "SPEAKER_00", "And what do you do here? The map of the hall says this stand is "
                                 "about ropes and nothing else at all."),
    said(640, 700, "SPEAKER_03", "Ropes, yes, for sailing boats of every size, made by hand, and "
                                 "we also repair the old ones when people bring them in time.")]


def fair_job(tmp_path, reports=None):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "diarization.json").write_text(json.dumps(FAIR_DIA))
    (job_dir / "turns.json").write_text(json.dumps(FAIR_TURNS))
    return SimpleNamespace(
        dir=job_dir, wav=job_dir / "audio16k.wav", source=Path("Fair.m4a"),
        state={"language": "en", "names": {"SPEAKER_00": "Ada"}}, s=None,
        report=(reports if reports is not None else []).append,
        _refuse_if_running=lambda: None, _claim=lambda: None, _names_as_saved=lambda: None,
        _release=lambda: None,
        _release_on_sigterm=lambda: (lambda: None), _asr_fingerprint=lambda: "abc123",
        # Making the lines and the document again is the job's own business, tested with a
        # real one in test_job_end_to_end.py.
        lines_again=lambda: None, rewrite=lambda: None)


def model_that_says(monkeypatch, answers):
    """Stand in for the local model: one answer per conversation, in order."""
    asked = []

    def post(url, body, timeout):
        if url.endswith("/api/generate"):
            return b"{}"
        asked.append(json.loads(body)["messages"][0]["content"])
        return json.dumps({"message": {"content": answers[len(asked) - 1]}}).encode()

    monkeypatch.setattr(conv, "_post", post)
    return asked


STOCK = ["connettersi su LinkedIn", "inviare un'email", "un'introduzione", "un incontro",
         "un'offerta"]


def test_a_model_that_makes_things_up_leaves_only_what_was_said(tmp_path, monkeypatch):
    drawings = {"what": "mandare i disegni", "quote": "I'll send you the drawings on Monday",
                "who": "P2", "minute": "01:15"}
    answers = [
        {"summary": "P2 costruisce traghetti.",
         "people": [{"name": "Rafiq", "company": "Lake Boats", "role": "CTO", "who": "P2",
                     "minute": "00:40", "quote": "I'm Rafiq, the CTO of Lake Boats"},
                    {"name": "Laura", "company": "TechNova", "role": "PM", "who": "P2",
                     "minute": "00:40", "quote": "I am Laura from TechNova"}],
         "agreements": [drawings, *STOCK, {**drawings, "minute": "40:00"},
                        {**drawings, "who": "Ada"}],
         "next_step": {**drawings, "what": "Ada manda i disegni"}},
        # The next one answers with what was said in the one before, and a polite line.
        {"summary": "Dipingono barche.", "people": [], "next_step": "Contattare P3 su LinkedIn.",
         "agreements": [{**drawings, "minute": "06:00", "who": "P3"},
                        {"what": "connettersi su LinkedIn", "who": "P3", "minute": "06:30",
                         "quote": "Muchas gracias por venir"}]}]
    asked = model_that_says(monkeypatch, [*map(json.dumps, answers), "{\"summary\": \"cut"])
    reports = []
    job = fair_job(tmp_path, reports)
    conv.run(job, keep_language=True)

    assert len(asked) == 3 and "[00:40] P2: I'm Rafiq" in asked[0]
    out = job.dir / "output" / "conversations"
    first, second, third = (d["summary"] for d in
                            json.loads((out / "conversations.json").read_text()))
    assert [x["what"] for x in first["agreements"]] == ["mandare i disegni"]
    assert first["agreements"][0]["by"] == "SPEAKER_01"
    assert first["next_step"] is None
    assert [p["name"] for p in first["people"]] == ["Rafiq"]
    assert first["proposed"] == 11 and sum(first["dropped"].values()) == 9
    assert second["agreements"] == second["mentioned"] == second["people"] == []
    assert second["proposed"] == 3 and sum(second["dropped"].values()) == 3
    assert "error" in third
    assert "Voce 2 costruisce traghetti." in (out / "01.md").read_text()
    assert "LinkedIn" not in "".join(p.read_text() for p in out.glob("*.md"))
    assert any("14 names, agreements and next steps proposed" in r and "12 dropped" in r
               for r in reports)

    # Kept as the model gave it: a second pass asks only about the one that failed.
    asked = model_that_says(monkeypatch, [json.dumps({"summary": "Corde."})])
    conv.run(job, keep_language=True)
    assert len(asked) == 1 and "Corde." in (out / "03.md").read_text()


def test_half_an_answer_in_the_cache_is_asked_again(tmp_path, monkeypatch):
    job = fair_job(tmp_path)
    model_that_says(monkeypatch, [json.dumps({"summary": s}) for s in ("a", "b", "c")])
    conv.run(job, keep_language=True)
    kept = sorted((job.dir / "conversations").glob("summary-*.json"))
    assert len(kept) == 3
    kept[0].write_text(kept[0].read_text()[:5])
    asked = model_that_says(monkeypatch, [json.dumps({"summary": "again"})])
    conv.run(job, keep_language=True)
    assert len(asked) == 1


def test_the_questions_stop_when_the_time_is_up(tmp_path, monkeypatch):
    asked = model_that_says(monkeypatch, [])
    convs = conv.split(FAIR_DIA, FAIR_TURNS, "SPEAKER_00")
    conv.number(convs)
    left = conv.conclude(convs, tmp_path, owner="SPEAKER_00", names={}, model="m", until=0.0)
    assert left == 3 and asked == []


# ------------------------------------------------------------------- what an earlier pass left

def own_page(n, extra=""):
    return (f"# {n}. non detto\n\n- **Ora**: 16:00 to 16:02 (00:00 to 02:00 in the recording)\n"
            f"- **Durata**: 02:00\n- **Lingua**: es\n\n## Trascrizione\n\n"
            f"**Voce 2** [00:05]: Hola.\n{extra}")


def pages(out):
    return sorted(p.name for p in out.glob("*.md"))


def test_pages_of_an_earlier_split_go_and_everything_else_stays(tmp_path):
    job = fair_job(tmp_path)
    conv.run(job, keep_language=True, summaries=False)
    out = job.dir / "output" / "conversations"
    (out / "notes.md").write_text("call Rafiq")
    (out / "04.md").write_text("a page nobody here wrote")
    (out / "03.md").write_text((out / "03.md").read_text() + "\nmy notes on the ropes\n")

    # Another transcript, in which only the first conversation is left.
    (job.dir / "diarization.json").write_text(json.dumps(FAIR_DIA[:2]))
    reports = []
    job.report = reports.append
    conv.run(job, keep_language=True, summaries=False)
    assert pages(out) == ["01.md", "03.md", "04.md", "index.md", "notes.md"]
    assert any("removed 1 pages" in r for r in reports)
    assert any("left alone: 03.md, 04.md" in r for r in reports)


def kept(job):
    folder = job.dir / "earlier"
    return {p.name: p.read_text() for p in folder.iterdir()} if folder.is_dir() else {}


def test_a_page_somebody_wrote_in_is_copied_before_it_is_made_again(tmp_path):
    job = fair_job(tmp_path)
    conv.run(job, keep_language=True, summaries=False)
    conv.run(job, keep_language=True, summaries=False)
    assert kept(job) == {}                          # nobody touched them
    page = job.dir / "output" / "conversations" / "01.md"
    mine = page.read_text() + "\ncall Rafiq about the ferry\n"
    page.write_text(mine)
    reports = []
    job.report = reports.append

    conv.run(job, keep_language=True, summaries=False)

    assert "call Rafiq" not in page.read_text()
    assert list(kept(job).values()) == [mine]
    assert any("changed by hand" in r for r in reports)


def test_the_mark_of_an_older_transcript_is_not_somebodys_note(tmp_path):
    job = fair_job(tmp_path)
    conv.run(job, keep_language=True, summaries=False)
    (job.dir / "turns.json").write_text(json.dumps(FAIR_TURNS[:4]))
    assert conv.mark_if_old(job.dir) is True
    conv.run(job, keep_language=True, summaries=False)
    assert kept(job) == {}

    index = job.dir / "output" / "conversations" / "index.md"
    index.write_text(index.read_text() + "\nthe rope maker was the best\n")
    (job.dir / "turns.json").write_text(json.dumps(FAIR_TURNS))
    assert conv.mark_if_old(job.dir) is True        # and a note is still one, marked or not
    conv.run(job, keep_language=True, summaries=False)
    (text,) = kept(job).values()
    assert "the rope maker was the best" in text


def test_a_page_that_is_not_ours_is_copied_from_before_there_was_a_list_too(tmp_path):
    job = fair_job(tmp_path)
    out = job.dir / "output" / "conversations"
    out.mkdir(parents=True)
    (out / "01.md").write_text(own_page(1))
    (out / "02.md").write_text("# 2. shopping\n\nmilk\n")
    (out / "conversations.json").write_text("[]")
    conv.run(job, keep_language=True, summaries=False)
    assert list(kept(job).values()) == ["# 2. shopping\n\nmilk\n"]


def test_the_date_of_a_copy_gives_no_time_of_day(tmp_path):
    job = fair_job(tmp_path)
    job.state.update(recorded="2026-07-18T16:00:00", recorded_source="recorded")
    index = job.dir / "output" / "conversations" / "index.md"
    conv.run(job, keep_language=True, summaries=False)
    assert "| 16:05 |" in index.read_text()
    for source in ("file created", "file modified", "file converted"):
        job.state["recorded_source"] = source
        conv.run(job, keep_language=True, summaries=False)
        assert "| 05:00 |" in index.read_text() and "16:0" not in index.read_text()


def test_pages_from_before_there_was_a_list_are_told_by_how_they_are_written(tmp_path):
    job = fair_job(tmp_path)
    out = job.dir / "output" / "conversations"
    out.mkdir(parents=True)
    (out / "07.md").write_text(own_page(7))
    (out / "08.md").write_text(own_page(8, "\nremember to call\n"))
    (out / "09.md").write_text(own_page(12))
    (out / "10.md").write_text("# 10. shopping\n\nmilk\n")
    (out / "conversations.json").write_text("[]")
    late = out / "11.md"
    late.write_text(own_page(11))
    os.utime(late, (time.time() + 60, time.time() + 60))
    conv.run(job, keep_language=True, summaries=False)
    assert pages(out) == ["01.md", "02.md", "03.md", "08.md", "09.md", "10.md", "11.md",
                          "index.md"]


def test_a_list_cannot_name_a_file_outside_the_folder(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    mine = tmp_path / "mine.md"
    mine.write_text("mine")
    before = {"../mine.md": conv._digest(mine)}
    assert conv.sweep(out, [], before, made_from="x") == ([], [])
    assert mine.exists()


def test_the_cache_keeps_what_can_be_read_again_and_nothing_more(tmp_path):
    work = tmp_path / "conversations"
    work.mkdir()
    keep = ["es-0-60000-abc123.json", "summary-0-60000-0123456789ab.json", "notes.wav",
            "my-06-notes.json"]
    clips = ["02.wav", "0-60000.wav"]
    old = ["04-en.json", "16-nn.json", "es-0-60000-old999.json", "es-0-60000.json"]
    for name in keep + clips + old:
        (work / name).write_bytes(b"1234")
    # With the languages not looked at, only the clips are known to be of no use.
    assert conv.tidy(work, None) == 4 * len(clips)
    assert conv.tidy(work, "abc123") == 4 * len(old)
    assert sorted(p.name for p in work.iterdir()) == sorted(keep)
    assert conv.tidy(tmp_path / "never made", "abc123") == 0


def test_the_clips_are_gone_when_the_command_ends(tmp_path, monkeypatch):
    from scriba import lang, stage

    @dataclass
    class Settings:
        model: str = "m"

    job = fair_job(tmp_path)
    job.s = Settings()
    sf.write(str(job.wav), np.zeros(16000 * 700, dtype="float32"), 16000)
    monkeypatch.setattr(lang, "detect", lambda clip, n_samples: SimpleNamespace(
        language="es" if Path(clip).name.startswith("300000-") else "en", agreement=1.0))

    def call(target, payload, **more):
        for item in payload["items"]:
            assert Path(item["wav"]).exists()
            Path(item["out"]).write_text(json.dumps({"segments": [
                {"start": 1.0, "end": 60.0, "text": "Hola, pintamos barcos."}],
                "language": "es"}))

    monkeypatch.setattr(stage, "call", call)
    conv.run(job, summaries=False)
    assert [p.name for p in (job.dir / "conversations").iterdir()] \
        == ["es-300000-400000-abc123.json"]
    assert "pintamos barcos" in (job.dir / "output" / "conversations" / "02.md").read_text()


def test_a_new_transcript_marks_the_index_that_describes_the_old_one(tmp_path):
    job = fair_job(tmp_path)
    assert conv.mark_if_old(job.dir) is False      # nothing was ever split
    conv.run(job, keep_language=True, summaries=False)
    index = job.dir / "output" / "conversations" / "index.md"
    clean = index.read_text()
    assert conv.mark_if_old(job.dir) is False and index.read_text() == clean

    changed = [{**t, "text": t["text"] + " One more word."} for t in FAIR_TURNS]
    (job.dir / "turns.json").write_text(json.dumps(changed))
    assert conv.mark_if_old(job.dir) is True
    marked = index.read_text()
    assert marked.startswith("# Conversazioni: Fair.m4a\n\n**Fatto da una trascrizione più vecchia")
    assert conv.mark_if_old(job.dir) is True and index.read_text() == marked

    # The command makes them again, from the words there are now.
    conv.run(job, keep_language=True, summaries=False)
    assert "più vecchia" not in index.read_text()
    assert "One more word." in (index.parent / "01.md").read_text()
    assert conv.mark_if_old(job.dir) is False


def test_an_index_from_before_there_was_a_list_is_judged_by_its_date(tmp_path):
    job = fair_job(tmp_path)
    index = job.dir / "output" / "conversations" / "index.md"
    index.parent.mkdir(parents=True)
    index.write_text("# Conversaciones: Fair.m4a\n\n| # |\n")
    os.utime(job.dir / "turns.json", (1000, 1000))
    assert conv.mark_if_old(job.dir) is False
    os.utime(index, (500, 500))
    assert conv.mark_if_old(job.dir) is True
    assert "transcripción más antigua" in index.read_text()
