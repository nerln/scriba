"""The day scriba changes how it decodes, seen from the recordings already on disk.

On 24 December 2026 whisper started writing the times with the words, and every
transcript made before that day has a fingerprint the new code does not ask for. These
tests build such a job with the old way of decoding, then do to it what a person does:
watch its folder, correct the head count, put it back in the queue, run it again.

The real Job, watcher and command line run. The models are stand-ins that say which way
they were asked to decode. Every name and sentence is invented.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scriba import (asr, audio, cli, config, diarize, earlier, jobs, lang, pipeline, recipes,
                    voices, watch)
from scriba.config import Settings

DAY = "24 December 2026"


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "home"
    for name in ("jobs", "voices"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "VOICES_DIR", root / "voices")
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    for module in (config, pipeline, jobs):
        monkeypatch.setattr(module, "JOBS_DIR", root / "jobs")
    monkeypatch.setattr(voices, "VOICES_DIR", root / "voices")
    monkeypatch.setattr(voices, "REGISTRY_PATH", root / "voices" / "registry.json")
    monkeypatch.setattr(voices, "EMB_PATH", root / "voices" / "embeddings.npy")
    monkeypatch.setattr(pipeline, "hf_token", lambda: "x")
    monkeypatch.setattr(pipeline, "model_cache_problem", lambda: None)
    monkeypatch.setattr(asr, "_asr_device", lambda s: ("cpu", "int8"))
    monkeypatch.setattr(diarize, "_pick_device", lambda d: "cpu")
    monkeypatch.setattr(lang, "detect", lambda *a, **k: pytest.fail("the language was guessed"))
    monkeypatch.setattr(audio, "probe", lambda p: audio.AudioInfo(
        path=Path(p), duration=90.0, sample_rate=16_000, channels=1, codec="aac",
        created="2026-09-18T10:00:00Z"))
    monkeypatch.setattr(audio, "prepare",
                        lambda src, dest, **k: Path(dest).write_bytes(b"RIFF" + b"\1" * 40))
    monkeypatch.setattr(audio, "is_digital_silence", lambda p: False)

    w = SimpleNamespace(heard=[], diarized=[], log=[], folder=tmp_path / "memos",
                        during=lambda: None, voices_fail=False)
    w.folder.mkdir()

    def transcribe(wav, s, **k):
        w.heard.append(s)
        w.during()
        way = "apple" if s.backend == "apple" else "times" if s.asr_timestamps else "alone"
        segment = {"start": 0.0, "end": 40.0, "text": f"Ada parla del lago ({way})."}
        if s.backend == "apple":
            segment["confidence"] = 0.9
        return asr.Transcript(segments=[segment], language=s.language, word_level=False)

    def separate(wav, **k):
        w.diarized.append((k["min_speakers"], k["max_speakers"]))
        if w.voices_fail:
            raise RuntimeError("MPS backend out of memory")
        return diarize.Diarization(
            turns=[diarize.SpeakerTurn(0.0, 40.0, "SPEAKER_00")],
            embeddings={"SPEAKER_00": np.eye(8, dtype=np.float32)[0]})

    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(diarize, "run", separate)

    def record(name="lago.m4a", data=b"first take"):
        path = w.folder / name
        path.write_bytes(data)
        return path

    def job(path, **settings):
        return pipeline.Job(path, Settings(**{"language": "it", **settings}),
                            report=w.log.append)

    def old_job(name="lago.m4a", *, documents=True, **settings):
        """A recording transcribed before the change, as the code of then left it."""
        j = job(record(name), asr_timestamps=False, **settings)
        j.run()
        path = j.dir / "transcript.json"
        data = json.loads(path.read_text())
        data.pop("made_with", None)            # nothing was signed then
        path.write_text(json.dumps(data))
        os.utime(path, (1_789_725_600, 1_789_725_600))      # 18 September 2026
        j.state.pop("written", None)
        j._save_state()
        if not documents:
            for p in (j.dir / "output").iterdir():
                p.unlink()
        w.heard.clear(), w.diarized.clear(), w.log.clear()
        return j

    w.record, w.job, w.old_job = record, job, old_job
    return w


def words(job) -> str:
    return json.loads((job.dir / "transcript.json").read_text())["segments"][0]["text"]


def document(job) -> Path:
    return next((job.dir / "output").glob("*(source).md"))


def kept(job) -> list[str]:
    folder = job.dir / earlier.FOLDER
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


# --------------------------------------------------------------------- telling them apart

def test_the_fingerprints_on_disk_are_still_the_ones_computed_today():
    """Read off real job folders. A change here transcribes a library again."""
    assert recipes.fingerprint(Settings(asr_timestamps=False), "es") == "22783680d1f6"
    assert recipes.fingerprint(Settings(asr_timestamps=False), "it") == "9c827cb417d8"
    # Today's, with the thresholds of 25 December 2026. Not on any disk but by this code.
    assert recipes.fingerprint(Settings(), "es") == "5f628aafaa30"


@pytest.mark.parametrize("filed", ["22783680d1f6", "ac8b16f15ba4", "d84ace98e3ba"],
                         ids=["the last one", "before the device was in it",
                              "before the thresholds were"])
def test_every_fingerprint_the_old_way_ever_had_is_the_old_way(filed):
    made = recipes.made_by({"segments": []}, filed, Settings(), "es")
    assert made is not None and made.replaced == DAY


def test_other_settings_are_nobodys_recipe():
    then = recipes.fingerprint(Settings(asr_timestamps=False, model="small"), "es")
    assert recipes.made_by({"segments": []}, then, Settings(), "es") is None
    assert recipes.made_by({"segments": []}, None, Settings(), "es") is None


def test_the_next_recipe_is_one_more_row(monkeypatch):
    """What the table is for: today's way becomes an older one by being given a day."""
    from dataclasses import replace

    *before, times, apple = recipes.RECIPES
    today = recipes.fingerprint(Settings(), "it")
    monkeypatch.setattr(recipes, "RECIPES", (
        *before, replace(times, replaced="3 March 2027"),
        recipes.Recipe("invented", "whisperx", chosen_by={"asr_timestamps": True},
                       marks={"recipe": "invented"}), apple))
    assert recipes.fingerprint(Settings(), "it") != today
    assert recipes.made_by({}, today, Settings(), "it").replaced == "3 March 2027"
    assert recipes.made_by({}, "9c827cb417d8", Settings(), "it").replaced == DAY


def test_a_default_that_changes_is_not_a_setting_somebody_changed():
    """The thresholds of the detector were 0.5 and 0.363 when the old transcripts were made."""
    then = "9c827cb417d8"           # read off a job folder of that time
    own = recipes.fingerprint(Settings(asr_timestamps=False, vad_onset=0.4), "it")
    assert (Settings().vad_onset, Settings().vad_offset) == (0.25, 0.15)
    assert recipes.made_by({}, then, Settings(), "it").replaced == DAY
    # Their own value then and now is theirs, and one they chose today is a change.
    assert recipes.made_by({}, own, Settings(vad_onset=0.4), "it").replaced == DAY
    assert recipes.made_by({}, then, Settings(vad_onset=0.4), "it") is None


def test_the_old_way_is_asked_for_whole():
    """Its fingerprint says 0.5 and 0.363, so the detector has to be given those."""
    def detector(**settings):
        s = Settings(**settings)
        return recipes.in_force(s, "vad_onset"), recipes.in_force(s, "vad_offset")

    assert detector() == (0.25, 0.15)
    assert detector(asr_timestamps=False) == (0.5, 0.363)
    assert detector(asr_timestamps=False, vad_onset=0.4) == (0.4, 0.363)
    assert recipes.sign(Settings(asr_timestamps=False))["settings"]["vad_onset"] == 0.5


def test_somebody_who_asks_for_the_old_way_keeps_its_cache(world):
    old = world.old_job()
    world.job(old.source, asr_timestamps=False).run()
    assert world.heard == [] and "transcription: reusing the cache" in world.log


# --------------------------------------------------------------------- 1. the watcher

def watch_for(world, monkeypatch, rounds=3):
    seen = []

    def sleep(_):
        seen.append(1)
        if len(seen) >= rounds:
            raise KeyboardInterrupt

    monkeypatch.setattr(watch, "time", SimpleNamespace(sleep=sleep))
    watch.watch(world.folder, Settings(language="it"), report=world.log.append)


def test_the_watcher_leaves_alone_what_the_app_transcribed(world, monkeypatch):
    old = world.old_job()
    before = document(old).read_text()
    watch_for(world, monkeypatch)
    assert world.heard == []
    assert document(old).read_text() == before
    assert (world.folder / watch.DONE_MARK / "lago.m4a").exists()
    assert any("already transcribed" in line for line in world.log)


def test_memos_once_leaves_it_alone_too(world, capsys):
    world.old_job()
    cli._run_folder_once(world.folder, Settings(language="it"))
    assert world.heard == []
    assert (world.folder / watch.DONE_MARK / "lago.m4a").exists()
    assert "Nothing new in the library" in capsys.readouterr().out


def test_a_new_recording_under_an_old_name_is_still_transcribed(world, monkeypatch):
    old = world.old_job()
    old.source.write_bytes(b"another conversation altogether")
    watch_for(world, monkeypatch)
    assert len(world.heard) == 1


def test_a_folder_watched_under_other_capitals_holds_the_same_recordings(world):
    old = world.old_job()
    # A folder with the old kind of name, which came from the path as it was written.
    was = pipeline.JOBS_DIR / pipeline._folder_slug(old.source)
    old.dir.rename(was)
    typed = old.source.parent.with_name(old.source.parent.name.upper()) / old.source.name
    if not typed.exists():
        pytest.skip("this disk tells capitals apart")
    assert watch.already_done(old.source) and watch.already_done(typed)


def test_a_recording_never_seen_is_not_called_done_and_gets_no_folder(world):
    path = world.record("nuova.m4a")
    assert not watch.already_done(path)
    assert not (pipeline.JOBS_DIR / pipeline.job_slug(path.resolve())).exists()


def test_a_job_that_never_said_which_audio_it_was_goes_by_the_dates(world):
    old = world.old_job()
    old.state.pop("source_fingerprint")
    old._save_state()
    assert watch.already_done(old.source)
    os.utime(old.source, (4_000_000_000, 4_000_000_000))
    assert not watch.already_done(old.source)


def test_a_job_with_no_document_is_finished_by_the_watcher_from_the_old_words(
        world, monkeypatch):
    old = world.old_job(documents=False)
    watch_for(world, monkeypatch)
    assert world.heard == []
    assert "(alone)" in document(old).read_text()


# --------------------------------------------------------------------- 2. what was asked for

def says_it_is_old(log) -> bool:
    return any(DAY in line and "older version" in line and "--force asr" in line
               for line in log)


@pytest.mark.parametrize("force", ["diar", "lang"])
def test_another_stage_does_not_transcribe_again(world, force):
    old = world.old_job()
    world.job(old.source).run(force=force)
    assert world.heard == [] and says_it_is_old(world.log)
    assert len(world.diarized) == (1 if force == "diar" else 0)


def test_a_corrected_head_count_does_not_transcribe_again(world):
    old = world.old_job()
    world.job(old.source, min_speakers=3, max_speakers=3).run()
    assert world.heard == [] and world.diarized == [(3, 3)] and says_it_is_old(world.log)


def test_nor_does_trying_again_after_the_voices_failed(world):
    old = world.old_job()
    world.voices_fail = True
    with pytest.raises(RuntimeError):
        world.job(old.source, min_speakers=3, max_speakers=3).run()
    world.voices_fail = False
    world.job(old.source, min_speakers=3, max_speakers=3).run()
    assert world.heard == []


def test_putting_an_unfinished_job_back_does_not_transcribe_again(world):
    old = world.old_job(documents=False)
    world.job(old.source).run()
    assert world.heard == [] and world.diarized == [] and says_it_is_old(world.log)


def test_running_a_finished_recording_again_does_and_says_why(world):
    old = world.old_job()
    world.job(old.source).run()
    assert "(times)" in words(old)
    assert f"transcription: made before {DAY}, transcribing again" in world.log
    assert not any("settings changed" in line for line in world.log)
    world.job(old.source).run()
    assert len(world.heard) == 1            # and once is enough


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_with_no_token_running_again_is_about_the_words(world, monkeypatch):
    """There are no voices to separate, and saying "add the token" for ever would leave the
    old words in the document with no way out but a flag nobody knows."""
    monkeypatch.setattr(pipeline, "hf_token", lambda: None)
    old = world.old_job()
    world.job(old.source).run()
    assert "(times)" in words(old) and world.diarized == []
    # The token added, the words are not made again for it.
    monkeypatch.setattr(pipeline, "hf_token", lambda: "x")
    world.job(old.source).run()
    assert len(world.heard) == 1 and len(world.diarized) == 1


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_the_token_added_to_an_old_recording_only_separates(world, monkeypatch):
    monkeypatch.setattr(pipeline, "hf_token", lambda: None)
    old = world.old_job()
    monkeypatch.setattr(pipeline, "hf_token", lambda: "x")
    world.job(old.source).run()
    assert world.heard == [] and len(world.diarized) == 1


def test_a_changed_setting_is_still_called_one(world):
    old = world.old_job()
    world.job(old.source, model="small").run(force="diar")
    assert len(world.heard) == 1
    assert any("settings changed" in line for line in world.log)


def test_words_from_before_there_were_fingerprints_are_old_ones_too(world):
    old = world.old_job(documents=False)
    old.state.pop("asr_fingerprint")
    old._save_state()
    world.job(old.source).run()
    assert world.heard == [] and says_it_is_old(world.log)
    world.job(old.source, language="es").run(force="diar")
    assert [s.language for s in world.heard] == ["es"]


# --------------------------------------------------------------------- 3. what is replaced

def test_the_version_before_is_kept_once_with_its_day(world):
    old = world.old_job()
    before = document(old).read_text()
    world.job(old.source).run()
    assert kept(old) == ["lago (source) 2026-09-18.md", "transcript 2026-09-18.json"]
    folder = old.dir / earlier.FOLDER
    assert (folder / "lago (source) 2026-09-18.md").read_text() == before
    assert "(alone)" in (folder / "transcript 2026-09-18.json").read_text()
    assert any(str(folder) in line and "transcript 2026-09-18.json" in line
               for line in world.log)
    # The same words again are not another version.
    world.job(old.source).run(force="asr")
    assert len(world.heard) == 2 and len(kept(old)) == 2


def test_a_run_that_fails_to_transcribe_keeps_and_replaces_nothing(world, monkeypatch):
    old = world.old_job()

    def fails(*a, **k):
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setattr(asr, "transcribe", fails)
    with pytest.raises(RuntimeError):
        world.job(old.source).run()
    assert kept(old) == [] and "(alone)" in words(old)


def test_two_versions_of_one_day_do_not_meet(world):
    old = world.old_job()
    folder = old.dir / earlier.FOLDER
    folder.mkdir()
    (folder / "transcript 2026-09-18.json").write_text("another one")
    world.job(old.source).run()
    assert "transcript 2026-09-18 2.json" in kept(old)
    assert (folder / "transcript 2026-09-18.json").read_text() == "another one"


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "from before"])
def test_a_document_edited_by_hand_is_copied_before_it_is_written_over(world, recorded):
    job = world.job(world.record())
    job.run()
    if not recorded:
        job.state.pop("written")
        job._save_state()
    path = document(job)
    edited = path.read_text() + "\nAda: ricordarsi della barca.\n"
    path.write_text(edited)
    later = path.stat().st_mtime + 60
    os.utime(path, (later, later))
    world.job(job.source).set_names({"SPEAKER_00": "Ada"}, enroll=False)
    assert "barca" not in document(job).read_text()
    (copy,) = kept(job)
    assert (job.dir / earlier.FOLDER / copy).read_text() == edited
    assert any("changed by hand" in line and copy in line for line in world.log)


def test_a_document_nobody_touched_is_not_copied(world):
    old = world.old_job()
    world.job(old.source).set_names({"SPEAKER_00": "Ada"}, enroll=False)
    world.job(old.source).set_names({"SPEAKER_00": "Rafiq"}, enroll=False)
    world.job(old.source).rewrite()
    assert kept(old) == []


def test_an_edited_document_whose_format_was_dropped_is_copied_too(world):
    job = world.job(world.record())
    job.run()
    srt = job.dir / "output" / "lago.srt"
    srt.write_text("corrected by hand")
    world.job(job.source, output_formats=["source"]).rewrite()
    assert not srt.exists()
    (copy,) = kept(job)
    assert (job.dir / earlier.FOLDER / copy).read_text() == "corrected by hand"


# --------------------------------------------------------------------- 5. an older parent

def test_words_filed_under_the_old_fingerprint_are_known_for_what_they_are(world):
    """A watcher from before the update: old settings, new child, old fingerprint."""
    old = world.old_job()
    settings = {k: v for k, v in asdict(Settings(language="it")).items()
                if k != "asr_timestamps"}
    filed = old.state["asr_fingerprint"]
    asr.transcribe_to_file(str(old.wav), settings, str(old.dir / "transcript.json"),
                           report=world.log.append)
    assert jobs.read_state(old.dir)["asr_fingerprint"] == filed
    world.heard.clear()

    later = world.job(old.source)
    later.run()
    assert world.heard == [] and "transcription: reusing the cache" in world.log
    assert later.state["asr_fingerprint"] == later._asr_fingerprint() != filed
    assert len(kept(old)) == 2              # the child kept what it wrote over


def test_the_parent_files_the_words_under_what_the_child_says(world, monkeypatch):
    def newer_child(report, wav, settings, out):
        Path(out).write_text(json.dumps({
            "segments": [], "language": "it", "word_level": False,
            "made_with": {"recipe": "from the future", "fingerprint": "f00df00df00d"}}))

    monkeypatch.setattr(asr, "transcribe_to_file", newer_child)
    job = world.job(world.record())
    job.prepare_audio()
    job.transcribe()
    assert job.state["asr_fingerprint"] == "f00df00df00d"


def test_a_transcript_says_what_made_it(world):
    job = world.job(world.record(), hotwords=["Quadrifoglio", "Bergamotto"])
    job.run()
    made = json.loads((job.dir / "transcript.json").read_text())["made_with"]
    assert made["fingerprint"] == job._asr_fingerprint()
    assert made["recipe"] == recipes.in_use(job.s).name
    assert made["settings"]["hotwords"] == ["Bergamotto", "Quadrifoglio"]
    assert made["settings"]["language"] == "it" and made["settings"]["backend"] == "whisperx"


# --------------------------------------------------------------------- 6. the engine

def test_switching_to_apples_engine_is_not_answered_with_whispers_words(world):
    old = world.old_job()
    world.job(old.source, backend="apple").run()
    assert "(apple)" in words(old)
    assert any("settings changed" in line for line in world.log)
    world.job(old.source).run()
    assert "(times)" in words(old)


def test_apples_own_transcripts_from_before_are_still_apples(world):
    job = world.job(world.record(), backend="apple")
    job.run()
    path = job.dir / "transcript.json"
    data = json.loads(path.read_text())
    del data["made_with"]
    path.write_text(json.dumps(data))
    job.state["asr_fingerprint"] = recipes.fingerprint(Settings(asr_timestamps=False), "it")
    job._save_state()
    world.heard.clear()
    world.job(job.source, backend="apple").run()
    assert world.heard == []
    # And they are not whisper's, which is what the fingerprint alone would say.
    world.job(job.source, asr_timestamps=False).run()
    assert "(alone)" in words(job)


# --------------------------------------------------------------------- 7. another recording

def test_nothing_heard_in_the_old_audio_outlives_it(world):
    old = world.old_job()
    for name in ("second-opinion-apple.json", "second-opinion-whisperx.json",
                 "verification.json"):
        (old.dir / name).write_text("{}")
    (old.dir / "conversations").mkdir()
    (old.dir / "conversations" / "01.wav").write_bytes(b"clip")
    pages = old.dir / "output" / "conversations"
    pages.mkdir()
    (pages / "01.md").write_text("Ada, call back on Monday")

    old.source.write_bytes(b"another conversation altogether")
    world.job(old.source).run()

    left = {p.name for p in old.dir.iterdir()}
    assert not left & {"second-opinion-apple.json", "second-opinion-whisperx.json",
                       "verification.json", "conversations"}
    assert not pages.exists()
    # What could be read about it is all that is left of it, so that is kept.
    names = kept(old)
    assert "transcript 2026-09-18.json" in names and "lago (source) 2026-09-18.md" in names
    (moved,) = [n for n in names if n.startswith("conversations ")]
    assert (old.dir / earlier.FOLDER / moved / "01.md").read_text() == "Ada, call back on Monday"


# --------------------------------------------------------------------- 4. tidying up meanwhile

def test_a_recording_archived_while_it_is_transcribed_again_stays_archived(world):
    old = world.old_job()
    world.during = lambda: jobs.archive(old.dir)
    world.job(old.source).run()
    state = jobs.read_state(old.dir)
    assert state["archived"] is True
    assert state["asr_fingerprint"] == recipes.fingerprint(Settings(), "it")

    world.during = lambda: jobs.archive(old.dir, value=False)
    world.job(old.source).run(force="asr")
    assert jobs.read_state(old.dir)["archived"] is False


def test_the_audio_of_a_finished_recording_is_not_pruned_from_under_a_second_run(world):
    old = world.old_job()
    before = jobs.inventory()               # as old as an answer to "Go ahead?" can be
    seen = []

    def during():
        seen.append([r.state for r in jobs.inventory()])
        seen.append(jobs.prune(before, audio=True, empty=True, kept=True, dry_run=False))
        with pytest.raises(RuntimeError, match="right now"):
            jobs.forget(old.dir, with_source=True)

    world.during = during
    world.job(old.source).run()
    assert seen == [["done"], []]
    assert old.wav.exists() and old.source.exists()


def test_the_copies_go_only_when_named(world):
    from typer.testing import CliRunner

    old = world.old_job()
    world.job(old.source).run()
    (row,) = jobs.inventory()
    assert row.earlier_mb > 0
    assert [p.name for p, _ in jobs.prune([row], audio=True, empty=True)] == ["audio16k.wav"]

    plain = CliRunner().invoke(cli.app, ["jobs", "prune", "--yes"])
    assert "--earlier" in plain.output and len(kept(old)) == 2
    named = CliRunner().invoke(cli.app, ["jobs", "prune", "--earlier", "--yes"])
    assert named.exit_code == 0 and kept(old) == []
    assert document(old).exists() and old.wav.exists()


def test_a_job_that_holds_only_copies_is_not_an_empty_one(world):
    folder = pipeline.JOBS_DIR / "fermato-ab12cd"
    (folder / earlier.FOLDER).mkdir(parents=True)
    (folder / earlier.FOLDER / "transcript 2026-09-18.json").write_text("{}")
    assert jobs.prune(jobs.inventory(), audio=True, empty=True) == []


def test_forgetting_a_job_that_is_running_is_refused_and_the_others_go(world):
    from typer.testing import CliRunner

    busy, idle = world.old_job("uno.m4a"), world.old_job("due.m4a")
    busy._claim()
    out = CliRunner().invoke(cli.app, ["jobs", "forget", str(busy.dir), str(idle.dir), "--yes"])
    assert out.exit_code == 1 and "right now" in out.output
    assert busy.dir.is_dir() and not idle.dir.exists()
