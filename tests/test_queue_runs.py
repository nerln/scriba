"""What the app's queue asks of the engine, and what it gets back.

A review followed the app's buttons through the engine and found places where a
recording was transcribed for nothing, a choice made in the window was not the one the
engine used, or a name somebody typed did not survive. Each test here is one of those
steps, on the real `Job.run` or the real command line, with the models replaced.

Nothing here loads a model or reaches the network. Every name is invented.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from scriba import asr, audio, cli, diarize as diarize_mod, export, jobs, lang, pipeline
from scriba.config import Settings
from test_job_end_to_end import (  # noqa: F401 - the fixtures are used by name
    CERTAIN_NAME, DIM, HAND_NAME, TALK, _no_ffmpeg, _no_models, build_job, certain, home,
    marker, source_doc_of, stub_registry)

ROOT = Path(__file__).resolve().parent.parent
# For a process of its own to import the engine: seconds, and minutes on a Mac that is
# busy transcribing.
PATIENCE = 300


@pytest.fixture(autouse=True)
def only_these_jobs(home, monkeypatch):
    """`jobs` keeps its own copy of where the jobs are, and `home` does not know it."""
    monkeypatch.setattr(jobs, "JOBS_DIR", pipeline.JOBS_DIR)
    monkeypatch.setattr(pipeline, "model_cache_problem", lambda: None)


def never_separated(tmp_path, monkeypatch, *, settings=None, log=None) -> pipeline.Job:
    """A recording nobody has separated the voices of, with a transcriber that counts."""
    job = build_job(tmp_path, monkeypatch, TALK, settings=settings, log=log)
    (job.dir / "diarization.json").unlink()
    (job.dir / "embeddings.npz").unlink()
    job.state.pop("diar_fingerprint")
    return job


def count_transcriptions(monkeypatch) -> list[str]:
    """Every language the transcriber is called with, in order."""
    heard: list[str] = []
    real = asr.transcribe

    def counted(wav, settings, **kw):
        heard.append(settings.language)
        return real(wav, settings, **kw)

    monkeypatch.setattr(asr, "transcribe", counted)
    return heard


def two_voices(monkeypatch, spans=TALK) -> list[dict]:
    """A diarizer that finds the people in `spans`, and what it was asked for."""
    asked: list[dict] = []

    def run(wav, **kw):
        asked.append(kw)
        labels = sorted({label for label, *_ in spans})
        return diarize_mod.Diarization(
            turns=[diarize_mod.SpeakerTurn(start=a, end=b, speaker=label)
                   for label, a, b, _ in spans],
            embeddings={label: np.full(DIM, marker(label), dtype=np.float32)
                        for label in labels})

    monkeypatch.setattr(diarize_mod, "run", run)
    monkeypatch.setattr(diarize_mod, "_pick_device", lambda requested: "cpu")
    return asked


def again(job: pipeline.Job, settings: Settings | None = None) -> pipeline.Job:
    """The same recording, opened as the next command would open it."""
    return pipeline.Job(job.source, settings or Settings(language="it"), report=lambda m: None)


# --------------------------------------------------------------------------- #
# a model that needs a token, and no token
#
# Not the one scriba comes with: test_bundled_model.py has what happens there.
# --------------------------------------------------------------------------- #

@pytest.mark.usefixtures("a_model_behind_a_token")
@pytest.mark.parametrize("code, label", [
    ("it", "- **Voci**: non separate."), ("es", "- **Voces**: sin separar."),
    ("en", "- **Voices**: not separated."), ("fr", "- **Voices**: not separated.")])
def test_without_a_token_the_run_ends_with_the_words_and_says_how_to_get_the_voices(
        tmp_path, monkeypatch, code, label):
    job = never_separated(tmp_path, monkeypatch, settings=Settings(language=code))

    result = job.run()

    doc = source_doc_of(result)
    for *_, text in TALK:
        assert text in doc
    header = doc.partition(f"\n## {export.words(code)['transcript']}\n")[0]
    assert label in header
    assert "scriba token hf_" in header and "pyannote/another-model" in header
    state = json.loads(job.state_path.read_text())
    assert "failed" not in state
    (row,) = jobs.inventory()
    assert row.state == "done" and row.voices_missing


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_the_token_added_later_brings_the_voices_without_transcribing_again(
        tmp_path, monkeypatch):
    job = never_separated(tmp_path, monkeypatch)
    heard = count_transcriptions(monkeypatch)
    job.run()
    assert heard == ["it"]

    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_invented")
    two_voices(monkeypatch)
    stub_registry(monkeypatch, {"SPEAKER_00": certain(CERTAIN_NAME)})
    result = again(job).run()

    assert heard == ["it"]
    doc = source_doc_of(result)
    assert f"**{CERTAIN_NAME}** [" in doc
    assert "non separate" not in doc
    assert "voices_missing" not in json.loads(job.state_path.read_text())


@pytest.mark.usefixtures("a_model_behind_a_token")
@pytest.mark.parametrize("ending", [RuntimeError("no network"), KeyboardInterrupt()])
def test_a_try_for_the_voices_that_ends_badly_still_says_why_they_are_missing(
        tmp_path, monkeypatch, ending):
    """The document on disk is still the one with nobody in it."""
    job = never_separated(tmp_path, monkeypatch)
    job.run()
    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_invented")

    def broken(wav, **kw):
        raise ending
    monkeypatch.setattr(diarize_mod, "run", broken)
    with pytest.raises(type(ending)):
        again(job).run()

    assert json.loads(job.state_path.read_text())["voices_missing"] == export.NO_TOKEN
    assert jobs.inventory()[0].voices_missing


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_the_line_survives_the_document_being_written_again(tmp_path, monkeypatch):
    job = never_separated(tmp_path, monkeypatch)
    job.run()

    doc = source_doc_of(again(job).rewrite())

    assert doc.count("- **Voci**: non separate.") == 1


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_a_recording_that_has_its_voices_never_loses_them_to_a_missing_token(
        tmp_path, monkeypatch):
    """Another head count needs the diarizer, which needs the token. The document with
    the names in it stays, and nothing is transcribed before saying so."""
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    named = source_doc_of(again(job).set_names({"SPEAKER_00": HAND_NAME}, enroll=False))
    assert HAND_NAME in named
    heard = count_transcriptions(monkeypatch)

    with pytest.raises(RuntimeError) as err:
        again(job, Settings(language="es", min_speakers=3, max_speakers=3)).run()

    assert str(err.value).startswith(pipeline.ERR_NO_TOKEN)
    assert heard == []
    (document,) = (job.dir / "output").glob("* (source).md")
    assert document.read_text() == named
    assert json.loads(job.state_path.read_text())["names"] == {"SPEAKER_00": HAND_NAME}


def refused(monkeypatch) -> list[str]:
    """Hugging Face says no to the token, until the list it returns is emptied."""
    says = ["Hugging Face rejected the token in the Keychain."]
    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_revoked")
    asked = two_voices(monkeypatch)
    answer = diarize_mod.run

    def run(wav, **kw):
        if says:
            raise diarize_mod.TokenRefused(says[0])
        return answer(wav, **kw)

    monkeypatch.setattr(diarize_mod, "run", run)
    assert asked == []
    return says


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_a_token_that_is_refused_still_leaves_the_words(tmp_path, monkeypatch):
    """It is found out after the transcription, and used to throw the whole run away."""
    log: list[str] = []
    job = never_separated(tmp_path, monkeypatch, log=log)
    heard = count_transcriptions(monkeypatch)
    says = refused(monkeypatch)

    result = job.run()

    doc = source_doc_of(result)
    assert all(text in doc for *_, text in TALK)
    (line,) = [x for x in doc.splitlines() if x.startswith("- **Voci**: non separate.")]
    assert "ha rifiutato il token" in line and "https://hf.co/" in line
    assert "Non attribuito" not in next(
        p for p in result.outputs if p.suffix == ".srt").read_text()
    assert any("rejected the token" in x and "without the voices" in x for x in log)
    state = json.loads(job.state_path.read_text())
    assert state["voices_missing"] == export.TOKEN_REFUSED and "failed" not in state

    says.clear()
    stub_registry(monkeypatch, {})
    doc = source_doc_of(again(job).run())
    assert heard == ["it"] and "**Voce 1 (non identificata)** [" in doc
    assert "non separate" not in doc


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_a_refused_token_never_takes_the_voices_a_document_has(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    named = source_doc_of(again(job).set_names({"SPEAKER_00": HAND_NAME}, enroll=False))
    refused(monkeypatch)

    with pytest.raises(diarize_mod.TokenRefused):
        again(job, Settings(language="it", min_speakers=3, max_speakers=3)).run()

    (document,) = (job.dir / "output").glob("* (source).md")
    assert document.read_text() == named
    assert json.loads(job.state_path.read_text())["typed"] == {"SPEAKER_00": HAND_NAME}


@pytest.mark.usefixtures("a_model_behind_a_token")
@pytest.mark.parametrize("token", [None, "hf_revoked"])
def test_nor_when_the_audio_is_made_another_way(tmp_path, monkeypatch, token):
    """The voices go with the audio they were heard in. The document that has them stays
    until there are others to put in its place."""
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    named = source_doc_of(again(job).set_names({"SPEAKER_00": HAND_NAME}, enroll=False))
    refused(monkeypatch)
    monkeypatch.setattr(pipeline, "hf_token", lambda: token)
    monkeypatch.setattr(pipeline.Job, "_audio_recipe", lambda self: "layers@0.50")

    for _ in range(2):          # the second finds what the first left
        with pytest.raises(RuntimeError, match="token"):
            again(job).run()
        (document,) = (job.dir / "output").glob("* (source).md")
        assert document.read_text() == named


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_the_terminal_says_it_at_the_end_too(tmp_path, monkeypatch):
    job = never_separated(tmp_path, monkeypatch)

    outcome = CliRunner().invoke(cli.app, ["run", str(job.source), "--lang", "it"])

    assert outcome.exit_code == 0, outcome.output
    assert "The voices were not separated" in outcome.output
    assert "scriba token hf_xxxxxxxx" in outcome.output


# --------------------------------------------------------------------------- #
# going back to automatic
# --------------------------------------------------------------------------- #

def detects(monkeypatch, language: str) -> list[Path]:
    asked: list[Path] = []

    def detect(wav):
        asked.append(wav)
        return lang.LanguageGuess(language=language, confidence=0.99, votes={}, samples=[],
                                  reliable=True, note="clear", agreement=1.0, strength=0.99)

    monkeypatch.setattr(lang, "detect", detect)
    return asked


def run_app(job, *options: str):
    """`scriba run` as the app sends it."""
    outcome = CliRunner().invoke(cli.app, ["run", str(job.source), *options, "--as-given"])
    assert outcome.exit_code == 0, outcome.output
    return json.loads(job.state_path.read_text())


def test_a_language_picked_by_mistake_is_forgotten_when_the_row_goes_back_to_automatic(
        tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job._save_state()
    stub_registry(monkeypatch, {})
    heard = count_transcriptions(monkeypatch)
    assert run_app(job, "--lang", "es")["language"] == "es"
    asked = detects(monkeypatch, "it")

    state = run_app(job, "--lang", "auto")

    assert len(asked) == 1
    assert state["language"] == "it" and state["language_note"] == "clear"
    assert heard == ["es", "it"]


def test_a_detected_language_is_not_detected_again(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job._save_state()
    stub_registry(monkeypatch, {})
    asked = detects(monkeypatch, "it")
    run_app(job, "--lang", "auto")

    run_app(job, "--lang", "auto")

    assert len(asked) == 1


def test_a_command_that_says_nothing_still_keeps_the_language_picked_by_hand(
        tmp_path, monkeypatch):
    """`scriba memos --once` goes over recordings whose language was chosen in the app."""
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()

    again(job, Settings(language="auto")).run()     # lang.detect is forbidden here

    assert json.loads(job.state_path.read_text())["language"] == "it"


def test_a_head_count_taken_back_is_forgotten_and_the_names_follow_their_voices(
        tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK, settings=Settings(
        language="it", min_speakers=2, max_speakers=2))
    stub_registry(monkeypatch, {})
    job.run()
    again(job).set_names({"SPEAKER_00": HAND_NAME}, enroll=False)
    assert jobs.inventory()[0].chosen_speakers == 2
    # The same people, and the diarizer hands out the labels the other way round.
    swapped = [({"SPEAKER_00": "SPEAKER_01", "SPEAKER_01": "SPEAKER_00"}[who], a, b, text)
               for who, a, b, text in TALK]
    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_invented")
    asked = two_voices(monkeypatch, swapped)

    state = run_app(job, "--lang", "it")

    assert (asked[0]["min_speakers"], asked[0]["max_speakers"]) == (None, None)
    assert "speaker_counts" not in state
    assert state["names"] == {"SPEAKER_01": HAND_NAME}
    (document,) = (job.dir / "output").glob("* (source).md")
    assert f"**{HAND_NAME}** [00:00]: {TALK[0][3]}" in document.read_text()
    assert jobs.inventory()[0].chosen_speakers == 0


def test_the_list_says_what_was_picked_by_hand_and_nothing_else(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    for state, expected in [
            ({"language": "es", "language_note": "set by hand",
              "speaker_counts": {"min": 3, "max": 3}}, ("es", 3)),
            ({"language": "es", "language_note": "clear",
              "speaker_counts": {"min": 2, "max": 5}}, ("", 0)),
            ({}, ("", 0))]:
        job.state_path.write_text(json.dumps(state))
        (row,) = jobs.inventory()
        assert (row.chosen_language, row.chosen_speakers) == expected


# --------------------------------------------------------------------------- #
# names somebody typed
# --------------------------------------------------------------------------- #

def test_names_are_saved_when_the_recording_has_moved(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    job.source.rename(tmp_path / "moved.m4a")

    outcome = CliRunner().invoke(
        cli.app, ["name", str(job.source), f"SPEAKER_00={HAND_NAME}", "--no-enroll"])

    assert outcome.exit_code == 0, outcome.output
    assert json.loads(job.state_path.read_text())["names"] == {"SPEAKER_00": HAND_NAME}
    (document,) = (job.dir / "output").glob("* (source).md")
    assert f"**{HAND_NAME}** [" in document.read_text()
    # What the app reads next, and the other commands that need only the folder.
    for command in ("info", "words", "export", "show", "dossier"):
        outcome = CliRunner().invoke(cli.app, [command, str(job.source)])
        assert outcome.exit_code == 0, (command, outcome.output)


def test_a_recording_that_is_gone_still_cannot_be_run_or_invented(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job.source.rename(tmp_path / "moved.m4a")
    with pytest.raises(FileNotFoundError):
        again(job)
    with pytest.raises(FileNotFoundError):
        cli._open_job(tmp_path / "never" / "seen.m4a")
    assert len(list(pipeline.JOBS_DIR.iterdir())) == 1


SAVE = """
import sys, time
sys.path.insert(0, {root!r})
from pathlib import Path
from scriba import cli, pipeline
real = pipeline.Job._save_state
def slowly(self):
    real(self)
    Path({ready!r}).write_text("the names are in the job")
    time.sleep(1.5)
pipeline.Job._save_state = slowly
sys.argv = ["scriba", "name", {source!r}, "SPEAKER_00={name}", "--no-enroll"]
cli.main()
"""


@pytest.mark.parametrize("how", ["the window is gone", "it is told to stop"])
def test_a_save_that_has_begun_is_finished_whatever_happens_to_the_app(
        tmp_path, monkeypatch, how):
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    ready = tmp_path / "ready"
    env = dict(os.environ, SCRIBA_MARKERS="1", SCRIBA_HOME=str(pipeline.JOBS_DIR.parent))
    proc = subprocess.Popen(
        [sys.executable, "-c", SAVE.format(root=str(ROOT), ready=str(ready),
                                           source=str(job.source), name=HAND_NAME)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + PATIENCE
        while not ready.exists():
            assert proc.poll() is None, proc.stderr.read().decode()
            assert time.monotonic() < deadline, "the save never started"
            time.sleep(0.05)
        if how == "the window is gone":
            proc.stdout.close()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=PATIENCE)
    finally:
        proc.kill()
        proc.stderr.close()

    (document,) = (job.dir / "output").glob("* (source).md")
    assert f"**{HAND_NAME}** [" in document.read_text()


# --------------------------------------------------------------------------- #
# how a run ends
# --------------------------------------------------------------------------- #

def test_the_reason_of_an_older_failure_is_gone_as_soon_as_a_run_starts(
        tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job.state["failed"] = "the token was rejected"
    job._save_state()
    seen: list[dict] = []
    monkeypatch.setattr(job, "_run", lambda *, force: seen.append(
        json.loads(job.state_path.read_text())))

    job.run()

    assert "failed" not in seen[0]


CONVERTING = """
import sys
sys.path.insert(0, {root!r})
from pathlib import Path
from scriba import audio, pipeline, stage
from scriba.config import Settings
pipeline.model_cache_problem = lambda: None
job = pipeline.Job(Path({source!r}), Settings(language="it"), report=lambda m: None)
job._run = lambda *, force: audio.prepare(job.source, job.wav)
if {lifeline!r}:
    stage.stop_when_closed(0)
job.run()
"""


@pytest.mark.parametrize("app_dies", [False, True], ids=["stop", "the app is gone"])
def test_a_stop_during_the_conversion_stops_the_converter_and_leaves_no_half_file(
        tmp_path, app_dies):
    tools = tmp_path / "bin"
    tools.mkdir()
    pidfile = tmp_path / "converter.pid"
    fake = tools / "ffmpeg"
    # The scratch file is the last argument, as in audio.prepare.
    fake.write_text('#!/bin/sh\nfor last; do :; done\necho half > "$last"\n'
                    f"echo $$ > '{pidfile}'\nexec sleep 60\n")
    fake.chmod(0o755)
    source = tmp_path / "memos" / "Lake trip.m4a"
    source.parent.mkdir()
    source.write_bytes(b"nothing decodes this")
    env = dict(os.environ, PATH=f"{tools}:/usr/bin:/bin",
               SCRIBA_HOME=str(pipeline.JOBS_DIR.parent))
    proc = subprocess.Popen(
        [sys.executable, "-c", CONVERTING.format(root=str(ROOT), source=str(source),
                                                 lifeline=app_dies)],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + PATIENCE
        while not (pidfile.exists() and pidfile.read_text().strip()):
            assert proc.poll() is None, proc.stderr.read().decode()
            assert time.monotonic() < deadline, "the conversion never started"
            time.sleep(0.05)
        (job_dir,) = pipeline.JOBS_DIR.iterdir()
        assert (job_dir / "audio16k.wav.part").exists()
        if app_dies:
            proc.stdin.close()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=PATIENCE)
    finally:
        proc.kill()
        proc.stderr.close()

    assert proc.returncode == -signal.SIGTERM
    assert not (job_dir / "audio16k.wav.part").exists()
    assert not (job_dir / "running.json").exists()
    assert "failed" not in json.loads((job_dir / "state.json").read_text())
    converter = int(pidfile.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(converter, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the converter is still running")


def test_without_the_audio_tools_the_reason_is_the_tools_and_not_the_recording(
        tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    nothing = audio.AudioInfo(path=job.source, duration=0.0, sample_rate=0, channels=0,
                              codec="?")
    monkeypatch.setattr(audio, "probe", lambda path: nothing)
    monkeypatch.setattr(audio, "_ffprobe", lambda: None)
    with pytest.raises(audio.FFmpegMissing, match="brew install"):
        job.run()

    monkeypatch.setattr(audio, "_ffprobe", lambda: "/usr/bin/true")
    with pytest.raises(RuntimeError, match="has no audio track"):
        job.run()


# --------------------------------------------------------------------------- #
# the list, while something is running
# --------------------------------------------------------------------------- #

@pytest.fixture
def busy_job(tmp_path, monkeypatch):
    """A finished recording that another process is doing again."""
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    job.run()
    other = subprocess.Popen(["/bin/sleep", "600"])
    (job.dir / jobs.RUNNING_NOTE).write_text(json.dumps({"pid": other.pid}))
    yield job
    other.kill()
    other.wait()


def test_a_finished_recording_being_done_again_is_listed_as_both(busy_job):
    (row,) = jobs.inventory()
    assert (row.state, row.running) == ("done", True)
    assert jobs.prune([row], audio=True, empty=True, dry_run=True) == []


def test_a_job_somebody_is_running_is_not_deleted(busy_job):
    with pytest.raises(RuntimeError, match="being transcribed by another scriba"):
        jobs.forget(busy_job.dir, with_source=True)
    assert (busy_job.dir / "state.json").exists() and busy_job.source.exists()


def test_a_file_that_vanishes_while_it_is_measured_does_not_lose_the_list(
        tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job._save_state()
    (job.dir / "audio16k.wav.part").symlink_to(tmp_path / "already renamed")
    (row,) = jobs.inventory()
    assert row.size_mb > 0


def test_the_engine_takes_every_type_the_app_knows_by_name():
    import re

    source = (ROOT / "macapp/Sources/Scriba/Library.swift").read_text()
    listed = source.partition("knownExtensions: Set<String> = [")[2].partition("]")[0]
    assert {f".{x}" for x in re.findall(r'"(\w+)"', listed)} == audio.AUDIO_EXTS


def test_a_damaged_file_is_named_to_the_app_with_what_to_do(tmp_path, monkeypatch):
    from scriba import config

    monkeypatch.setenv("SCRIBA_MARKERS", "1")
    job = build_job(tmp_path, monkeypatch, TALK)

    def reason() -> str:
        outcome = CliRunner().invoke(cli.app, ["run", str(job.source)])
        assert outcome.exit_code != 0
        (line,) = [x for x in outcome.output.splitlines() if x.startswith("[scriba:error]")]
        return line

    job.state_path.write_text("")
    assert str(job.state_path) in reason() and "run the recording again" in reason()
    assert job.state_path.read_text() == ""         # nothing is written over it

    config.SETTINGS_PATH.write_text("{\"model\": ")
    assert str(config.SETTINGS_PATH) in reason() and "default settings" in reason()


def test_archiving_keeps_a_copy_of_a_damaged_state(tmp_path, monkeypatch):
    """The flag was all that was left of it, and the names may still have been in there."""
    job = build_job(tmp_path, monkeypatch, TALK)
    half = json.dumps({"typed": {"SPEAKER_00": HAND_NAME}})[:-2]
    job.state_path.write_text(half)
    jobs.archive(job.dir)
    assert jobs.read_state(job.dir) == {"archived": True}
    (copy,) = (job.dir / "earlier").iterdir()
    assert copy.read_text() == half


TOGETHER = """
import sys, time
sys.path.insert(0, {root!r})
from pathlib import Path
from scriba import pipeline
from scriba.config import Settings
job = pipeline.Job(Path({source!r}), Settings(language="it"), report=lambda m: None)
job._refuse_if_running()            # the first look, which finds nobody
Path(sys.argv[1]).write_text("looked")
while not Path({go!r}).exists():
    time.sleep(0.01)
try:
    job._claim()
except RuntimeError:
    sys.exit(3)
time.sleep(5)
"""


def test_two_runs_started_together_do_not_both_get_the_recording(tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    job._save_state()
    go = tmp_path / "go"
    code = TOGETHER.format(root=str(ROOT), source=str(job.source), go=str(go))
    env = dict(os.environ, SCRIBA_HOME=str(pipeline.JOBS_DIR.parent))
    looked = [tmp_path / "one", tmp_path / "two"]
    runs = [subprocess.Popen([sys.executable, "-c", code, str(path)], env=env)
            for path in looked]
    try:
        deadline = time.monotonic() + 90
        while not all(path.exists() for path in looked):
            assert time.monotonic() < deadline, "the runs never started"
            time.sleep(0.05)
        go.write_text("now")
        codes = sorted(run.wait(timeout=60) for run in runs)
    finally:
        for run in runs:
            run.kill()
    assert codes == [0, 3]


def in_other_capitals(tmp_path) -> tuple[Path, Path]:
    source = tmp_path / "Memos" / "Lake Trip.m4a"
    source.parent.mkdir()
    source.write_bytes(b"nothing decodes this")
    typed = tmp_path / "memos" / "lake trip.m4a"
    if not typed.exists():
        pytest.skip("this disk tells capitals apart")
    return source, typed


def test_a_path_typed_in_other_capitals_is_the_same_recording(tmp_path):
    source, typed = in_other_capitals(tmp_path)

    first = pipeline.Job(source, Settings(), report=lambda m: None)
    second = pipeline.Job(typed, Settings(), report=lambda m: None)

    assert second.dir == first.dir and second.source == first.source
    assert cli._job_dir(typed) == first.dir


def test_a_job_made_under_another_spelling_keeps_its_folder(tmp_path):
    _, typed = in_other_capitals(tmp_path)
    old = pipeline.JOBS_DIR / pipeline.job_slug(typed.resolve())
    old.mkdir()

    assert pipeline.Job(typed, Settings(), report=lambda m: None).dir == old


@pytest.mark.parametrize("people, shown", [(2, 2), (None, 0)])
def test_the_list_knows_the_head_count_of_a_recording_from_before_it_was_kept(
        tmp_path, monkeypatch, people, shown):
    job = build_job(tmp_path, monkeypatch, TALK, settings=Settings(
        language="it", min_speakers=people, max_speakers=people))
    stub_registry(monkeypatch, {})
    job.run()
    state = json.loads(job.state_path.read_text())
    state.pop("speaker_counts", None)
    state["diar_fingerprint"] = pipeline._diar_fingerprint_of(people, people, "auto")
    job.state_path.write_text(json.dumps(state))

    assert jobs.inventory()[0].chosen_speakers == shown


def test_a_head_count_taken_back_does_not_return_from_the_fingerprint(tmp_path, monkeypatch):
    """Done again with "as many as it finds", and stopped before the voices."""
    job = build_job(tmp_path, monkeypatch, TALK, settings=Settings(
        language="it", min_speakers=2, max_speakers=2))
    stub_registry(monkeypatch, {})
    job.run()
    assert jobs.inventory()[0].chosen_speakers == 2
    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_invented")
    monkeypatch.setattr(pipeline.Job, "transcribe", lambda *a, **kw: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pipeline.Job(job.source, Settings(language="it"), report=lambda m: None,
                     as_given=True).run()
    assert jobs.inventory()[0].chosen_speakers == 0


def test_the_list_of_jobs_loads_no_model_library(tmp_path):
    """The app reads it whenever its window comes to the front."""
    folder = tmp_path / "home" / "jobs" / "memo-aaaaaa"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps({
        "source": str(tmp_path / "memo.m4a"),
        "diar_fingerprint": jobs.diar_fingerprint(jobs.DIARIZERS[0], 2, 2, "auto")}))
    done = subprocess.run(
        [sys.executable, "-c", "import sys; from scriba import jobs; "
         "print(jobs.inventory()[0].chosen_speakers, "
         "sorted({'torch', 'pyannote', 'whisperx'} & set(sys.modules)))"],
        capture_output=True, text=True, cwd=Path(__file__).parent.parent,
        env={**os.environ, "SCRIBA_HOME": str(tmp_path / "home")})
    assert done.stdout.strip() == "2 []", done.stderr


def test_the_list_knows_the_diarizer_in_use():
    assert diarize_mod.DIARIZATION_MODEL in jobs.DIARIZERS
