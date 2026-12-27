"""The model that separates the voices comes with scriba: no account, no token, no network.

It used to be fetched from Hugging Face with a token, and the voices stopped the day the
token did. What is guarded here is that the copy is there and whole, that nobody is asked
for anything, and that the recordings separated before keep their voices.

One test loads the real model, the only one of the suite that does, in a process of its own.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scriba import bundled, diarize, export, jobs, pipeline
from scriba.config import Settings
from test_job_end_to_end import (  # noqa: F401 - the fixtures are used by name
    TALK, _no_ffmpeg, _no_models, build_job, home, source_doc_of, stub_registry)
from test_queue_runs import (  # noqa: F401
    again, count_transcriptions, never_separated, only_these_jobs, two_voices)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def copy(tmp_path, monkeypatch) -> Path:
    """The model in a folder a test may break."""
    folder = tmp_path / "community-1"
    shutil.copytree(bundled.FOLDER, folder)
    monkeypatch.setattr(bundled, "FOLDER", folder)
    return folder


# --------------------------------------------------------------------------- #
# the files
# --------------------------------------------------------------------------- #

def test_every_file_is_there_whole_and_there_is_no_other():
    assert bundled.problem() is None
    there = {str(p.relative_to(bundled.FOLDER)) for p in bundled.FOLDER.rglob("*")
             if p.is_file() and p.name != ".DS_Store"}
    assert there == {*bundled.FILES, "ATTRIBUTION.md"}


def test_an_install_carries_every_file():
    """What pip copies is what pyproject.toml names, and a folder of data is not a package:
    left out of it, the model is in the clone and in nobody's install."""
    tomllib = pytest.importorskip("tomllib")
    setup = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    carried = {p for pattern in setup["package-data"]["scriba"]
               for p in (ROOT / "scriba").glob(pattern)}
    for name in (*bundled.FILES, "ATTRIBUTION.md"):
        assert bundled.FOLDER / name in carried


def test_the_authors_and_the_licence_travel_with_it():
    said = (bundled.FOLDER / "ATTRIBUTION.md").read_text()
    for owed in ("huggingface.co/pyannote/speaker-diarization-community-1",
                 "creativecommons.org/licenses/by/4.0/", "unmodified", "Hervé Bredin",
                 "Wang, Hongji", "Landini, Federico", "Brno University of Technology"):
        assert owed in said


@pytest.mark.parametrize("name", bundled.FILES)
def test_a_missing_file_is_named(copy, name):
    (copy / name).unlink()
    why = bundled.problem()
    assert "is incomplete" in why and name in why and "Install scriba again" in why


@pytest.mark.parametrize("name", bundled.FILES)
def test_one_byte_that_changed_is_damage(copy, name):
    data = bytearray((copy / name).read_bytes())
    data[len(data) // 2] ^= 1
    (copy / name).write_bytes(data)
    why = bundled.problem()
    assert "is damaged" in why and name in why and "token" not in why


def test_a_damaged_copy_is_never_loaded(copy, monkeypatch, tmp_path):
    """The real `run`, which the fixtures here replace."""
    from pyannote.audio import Pipeline
    monkeypatch.undo()
    monkeypatch.setattr(bundled, "FOLDER", copy)
    monkeypatch.setattr(Pipeline, "from_pretrained",
                        lambda *a, **kw: pytest.fail("a damaged model was loaded"))
    (copy / "plda/plda.npz").write_bytes(b"half")
    with pytest.raises(RuntimeError, match="is damaged: plda/plda.npz"):
        diarize.run(tmp_path / "never read.wav", hf_token=None)


def test_a_damaged_copy_stops_the_run_before_the_long_stage(copy, tmp_path, monkeypatch):
    job = never_separated(tmp_path, monkeypatch)
    heard = count_transcriptions(monkeypatch)
    (copy / "config.yaml").unlink()

    with pytest.raises(RuntimeError, match="config.yaml is missing"):
        job.run()

    assert heard == []
    assert "Install scriba again" in json.loads(job.state_path.read_text())["failed"]
    assert not list((job.dir).glob("output/*"))


def test_a_recording_that_needs_no_separation_does_not_mind_a_damaged_copy(
        copy, tmp_path, monkeypatch):
    job = build_job(tmp_path, monkeypatch, TALK)
    stub_registry(monkeypatch, {})
    (copy / "config.yaml").unlink()
    assert "Voce 1" in source_doc_of(job.run())


# --------------------------------------------------------------------------- #
# nobody is asked for anything
# --------------------------------------------------------------------------- #

def test_the_voices_are_separated_without_looking_for_a_token(tmp_path, monkeypatch):
    job = never_separated(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "hf_token",
                        lambda: pytest.fail("the Keychain was read for nothing"))
    asked = two_voices(monkeypatch)
    stub_registry(monkeypatch, {})

    doc = source_doc_of(job.run())

    assert asked[0]["hf_token"] is None
    assert "**Voce 1 (non identificata)** [" in doc and "non separate" not in doc


@pytest.mark.parametrize("model, source, token", [
    (bundled.MODEL, None, None),
    ("a folder", "a folder", None),
    ("somebody/a-model", "somebody/a-model", "hf_invented")])
def test_what_pyannote_is_asked_for(monkeypatch, tmp_path, model, source, token):
    """The folder for ours, and a token only for a model that is not on this Mac."""
    from pyannote.audio import Pipeline
    monkeypatch.undo()
    if model == "a folder":
        model = source = str(tmp_path)
    monkeypatch.setattr(diarize, "DIARIZATION_MODEL", model)
    asked = []

    def from_pretrained(checkpoint, token="not said"):
        asked.append((checkpoint, token))
        raise ValueError("enough")

    monkeypatch.setattr(Pipeline, "from_pretrained", from_pretrained)
    with pytest.raises(RuntimeError) as err:
        diarize.run(tmp_path / "never read.wav", hf_token="hf_invented")
    assert asked == [(source or str(bundled.FOLDER), token)]
    if token is None:
        assert "token" not in str(err.value).lower() and "enough" in str(err.value)


SEPARATE = """
import json, socket, sys
tried = []
def refuse(name):
    def blocked(*a, **kw):
        tried.append(name)
        raise OSError("no network in this test")
    return blocked
for name in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, name, refuse(name))
for name in ("getaddrinfo", "gethostbyname", "create_connection"):
    setattr(socket, name, refuse(name))
from scriba import diarize
from pyannote.audio.telemetry.metrics import is_metrics_enabled
heard = diarize.run(sys.argv[1], hf_token=None, device="cpu")
print(json.dumps({"tried": tried, "turns": len(heard.turns), "telemetry": is_metrics_enabled(),
                  "prints": {k: len(v) for k, v in heard.embeddings.items()}}))
"""


def test_the_real_model_separates_with_no_token_and_no_network(tmp_path):
    """Every way out of the process is shut and noted, and the cache is an empty folder, so
    a model that came from anywhere but the package could not load."""
    import soundfile as sf
    whole, wav = tmp_path / "whole.wav", tmp_path / "short.wav"
    subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                    str(ROOT / "demo/follow-up.m4a"), str(whole)], check=True)
    sound, rate = sf.read(whole, dtype="int16")
    sf.write(wav, sound[:20 * rate], rate)

    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_CACHE",
                        "SCRIBA_DIARIZATION_MODEL", "PYANNOTE_METRICS_ENABLED")}
    done = subprocess.run(
        [sys.executable, "-c", SEPARATE, str(wav)], capture_output=True, text=True, cwd=ROOT,
        env={**env, "HF_HOME": str(tmp_path / "empty"), "SCRIBA_HOME": str(tmp_path / "home")})

    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["tried"] == [] and result["telemetry"] is False
    assert result["turns"] > 0
    assert result["prints"] and set(result["prints"].values()) == {256}


# --------------------------------------------------------------------------- #
# the recordings there already are
# --------------------------------------------------------------------------- #

def test_the_fingerprint_is_the_one_it_always_was(tmp_path, monkeypatch):
    """These three are written down and not worked out: they are in the state of every
    recording separated since September, and another value separates them all again."""
    assert diarize.DIARIZATION_MODEL == bundled.MODEL == jobs.DIARIZERS[0]
    for low, high, device, known in FINGERPRINTS:
        assert jobs.diar_fingerprint(diarize.DIARIZATION_MODEL, low, high, device) == known

    job = build_job(tmp_path, monkeypatch, TALK)
    job.state["diar_fingerprint"] = FINGERPRINTS[0][3]
    stub_registry(monkeypatch, {})
    job.run()       # diarize.run is forbidden here
    assert json.loads(job.state_path.read_text())["diar_fingerprint"] == FINGERPRINTS[0][3]


FINGERPRINTS = [(None, None, "auto", "fe60455f82b2"), (2, 2, "auto", "0a8ca299baa5"),
                (None, None, "cpu", "56bedf3809d7")]


@pytest.mark.parametrize("missing", [export.NO_TOKEN, export.TOKEN_REFUSED])
def test_a_document_from_before_is_done_again_with_nothing_to_set_up(
        tmp_path, monkeypatch, missing):
    """It was left without voices for want of a token. Written again it says what is true
    today, and running the recording again is all there is to do."""
    job = never_separated(tmp_path, monkeypatch)
    monkeypatch.setattr(diarize, "DIARIZATION_MODEL", "pyannote/another-model")
    job.run()
    monkeypatch.setattr(diarize, "DIARIZATION_MODEL", bundled.MODEL)
    state = json.loads(job.state_path.read_text())
    job.state_path.write_text(json.dumps({**state, "voices_missing": missing}))

    (line,) = [x for x in source_doc_of(again(job).rewrite()).splitlines()
               if x.startswith("- **Voci**: non separate.")]
    assert "lancia di nuovo" in line and "niente da configurare" in line
    assert "scriba token" not in line and "Settings" not in line
    assert ("rifiutato" in line) == (missing == export.TOKEN_REFUSED)

    heard = count_transcriptions(monkeypatch)
    two_voices(monkeypatch)
    stub_registry(monkeypatch, {})
    doc = source_doc_of(again(job, Settings(language="it")).run())
    assert heard == [] and "**Voce 1 (non identificata)** [" in doc
    assert "voices_missing" not in json.loads(job.state_path.read_text())
