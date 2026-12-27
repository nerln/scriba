"""The times of the words are worked out on the CPU, where the memory does not grow.

On Metal it went up with every sentence. All five recordings of 58 minutes or more in a
real library had come out with no word times, and without them every half minute goes
whole to one voice. Nothing here loads a model.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from scriba import asr
from scriba.config import Settings


@pytest.fixture
def stand_in(monkeypatch):
    """whisperX with an aligner that fails where `seen.fails` says."""
    seen = types.SimpleNamespace(fails={}, loaded=[], aligned=[])

    def load_align_model(language_code, device):
        seen.loaded.append(device)
        if isinstance(seen.fails.get(device), ValueError):
            raise seen.fails[device]
        return "aligner", {}

    def align(segments, model, metadata, audio, device, **kwargs):
        if device in seen.fails:
            raise seen.fails[device]
        seen.aligned.append(device)
        return {"segments": [{**x, "words": [{"word": x["text"], "start": 0.0, "end": 1.0}]}
                             for x in segments]}

    package = types.ModuleType("whisperx")
    package.load_audio = lambda path: "audio"
    package.load_align_model, package.align = load_align_model, align
    monkeypatch.setitem(sys.modules, "whisperx", package)
    monkeypatch.setattr(asr, "_asr_device", lambda s: ("mps", "float16"))
    monkeypatch.setattr(asr, "_asr_flash", lambda s, device, compute_type: False)
    monkeypatch.setattr(asr, "_run_whisper", lambda *a, **k: (object(), {
        "segments": [{"start": 0.0, "end": 30.0, "text": "hola"}], "language": "es"}))
    return seen


def transcribe():
    return asr.transcribe(Path("memo.wav"), Settings(language="es"), progress=False)


@pytest.mark.parametrize("asr_device, where", [("mps", "cpu"), ("cpu", "cpu"), ("cuda", "cuda")])
def test_the_words_get_their_times_away_from_metal(stand_in, monkeypatch, asr_device, where):
    monkeypatch.setattr(asr, "_asr_device", lambda s: (asr_device, "float16"))
    t = transcribe()
    assert t.word_level is True and t.segments[0]["words"]
    assert stand_in.aligned == [where] and stand_in.loaded == [where]


def test_the_words_survive_when_they_cannot_be_timed(stand_in, capsys):
    stand_in.fails = {"cpu": RuntimeError("no")}
    t = transcribe()
    assert t.word_level is False and t.segments[0]["text"] == "hola"
    assert "continuing without word-level timestamps" in capsys.readouterr().out


def test_a_language_without_an_aligner_is_tried_once(stand_in):
    stand_in.fails = {"cpu": ValueError("No default align-model for language: xx")}
    assert transcribe().word_level is False
    assert stand_in.loaded == ["cpu"]


def test_no_alignment_when_it_is_off(stand_in):
    t = asr.transcribe(Path("memo.wav"), Settings(language="es", align=False), progress=False)
    assert t.word_level is False and stand_in.loaded == []
