"""Tests for the recording with nothing in it.

Two of the recordings made in the app on 4 August were digital silence: every
sample at zero, which is what a Mac app records when it has the microphone
permission but was built without the audio-input entitlement. The pipeline took
them for conversations. The language guess answered English for one and Nynorsk
for the other, each with the warning an unsure but real recording gets, and six
documents with nothing in them were written for each.
"""

from __future__ import annotations

import wave

import numpy as np
import pytest

from scriba import audio, lang, pipeline
from scriba import config as cfg
from scriba.config import Settings


def _wav(path, samples, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


def test_every_sample_at_zero_is_digital_silence(tmp_path):
    assert audio.is_digital_silence(_wav(tmp_path / "zero.wav", np.zeros(48000)))


def test_one_sample_of_signal_is_not_silence(tmp_path):
    # The quietest sound a 16-bit file can hold, a room is far louder than this,
    # and past the first block the check reads, so a check that gave up after one
    # block would call it silence.
    samples = np.zeros(200_000)
    samples[150_000] = 1
    assert not audio.is_digital_silence(_wav(tmp_path / "one.wav", samples))


def test_silence_is_still_silence_after_the_conversion(tmp_path):
    """The check runs on the 16 kHz copy, after loudnorm. That only works if the
    conversion leaves zeros as zeros, which is what it did to the August files."""
    if audio._ffprobe() is None:
        pytest.skip("no ffmpeg here")
    src = _wav(tmp_path / "recording.wav", np.zeros(48000 * 3), rate=48000)
    out = audio.prepare(src, tmp_path / "audio16k.wav")
    assert audio.is_digital_silence(out)


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(pipeline, "JOBS_DIR", tmp_path / "jobs")
    src = tmp_path / "Recording 2026-08-04 12-30.wav"
    src.write_bytes(b"\0" * 2048)
    monkeypatch.setattr(audio, "probe", lambda p: audio.AudioInfo(p, 3.0, 48000, 1, "pcm_s16le"))
    monkeypatch.setattr(audio, "recorded_at", lambda info: (None, ""))

    def guessed(*a, **kw):
        raise AssertionError("the language was guessed on a silent recording")

    monkeypatch.setattr(lang, "detect", guessed)
    return pipeline.Job(src, Settings(), report=lambda m: None)


def _prepare_writing(monkeypatch, samples):
    def prepare(src, dest, **kw):
        _wav(dest, samples)
        return dest
    monkeypatch.setattr(audio, "prepare", prepare)


def test_a_silent_recording_stops_before_the_language_guess(job, monkeypatch):
    _prepare_writing(monkeypatch, np.zeros(48000))
    with pytest.raises(RuntimeError, match="digital silence") as caught:
        job._run(force=None)
    assert "entitlement" in str(caught.value)
    assert not (job.dir / "transcript.json").exists()


def test_a_silent_copy_already_prepared_is_refused_too(job, monkeypatch):
    # The second run of the same file finds the 16 kHz copy in the cache and
    # skips the conversion. It must not skip the check with it.
    def converted(*a, **kw):
        raise AssertionError("converted again although the copy was cached")

    monkeypatch.setattr(audio, "prepare", converted)
    job.dir.mkdir(parents=True, exist_ok=True)
    _wav(job.wav, np.zeros(48000))
    with pytest.raises(RuntimeError, match="digital silence"):
        job.prepare_audio()


def test_a_quiet_recording_goes_through(job, monkeypatch):
    samples = np.zeros(48000)
    samples[30_000] = 3
    _prepare_writing(monkeypatch, samples)
    assert job.prepare_audio() == job.wav
