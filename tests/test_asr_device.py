"""Tests for where the decoder runs and in what numeric type.

Two ways this can be wrong and neither of them announces itself. Falling back to
the CPU on a machine that has the Metal build makes a seven-minute recording cost
seven minutes instead of one, and the only symptom is that it feels slow. Carrying
the CPU's int8 over to the GPU picks the slowest configuration the build offers,
which looks exactly like asking for the fast one: measured on an M4, MPS int8
57.6 s against MPS float16 24.9 s and CPU int8 50.5 s.

The Metal backend is in ctranslate2 from 4.9.0, and an older install or a wheel built
without it does not have it. `mps_available` asks the library for the function the
backend came with rather than asking macOS whether there is a GPU, because a Mac with
a good GPU and an old ctranslate2 must come back CPU, and that is what most of these
check.
"""

from __future__ import annotations

import sys
import types

import pytest

from scriba import asr
from scriba.config import Settings


class FakeCT2:
    """Stands in for the ctranslate2 module, with or without the Metal backend."""

    def __init__(self, *, metal: bool, devices: int = 1, raises: bool = False):
        self.devices = devices
        self.raises = raises
        if metal:
            self.get_mps_device_count = self._count

    def _count(self):
        if self.raises:
            raise RuntimeError("Metal driver said no")
        return self.devices


@pytest.fixture
def ct2(monkeypatch):
    def install(**kwargs):
        module = FakeCT2(**kwargs)
        monkeypatch.setitem(sys.modules, "ctranslate2", module)
        return module
    return install


def test_a_ctranslate2_without_the_backend_reports_no_metal(ct2):
    ct2(metal=False)
    ok, why = asr.mps_available()
    assert ok is False
    # The reason has to name the cause. "Metal unavailable" on a machine with a
    # GPU sends somebody to look at their hardware for a missing library.
    assert "older than 4.9.0" in why


def test_a_ctranslate2_with_the_backend_reports_metal(ct2):
    ct2(metal=True)
    assert asr.mps_available() == (True, "")


def test_a_machine_with_the_build_and_no_device_is_not_metal(ct2):
    ct2(metal=True, devices=0)
    ok, why = asr.mps_available()
    # From 4.9.0 the function is in every build, so a build without Metal lands
    # here too, and the reason has to cover both.
    assert ok is False and "built without Metal" in why and "machine has none" in why


def test_a_driver_that_throws_is_not_fatal(ct2):
    ct2(metal=True, raises=True)
    ok, why = asr.mps_available()
    assert ok is False and "Metal driver said no" in why


def test_auto_uses_the_gpu_when_it_is_there(ct2):
    ct2(metal=True)
    assert asr._asr_device(Settings(asr_device="auto", compute_type="int8")) \
        == ("mps", "float16")


def test_auto_stays_on_the_cpu_without_the_backend(ct2):
    ct2(metal=False)
    assert asr._asr_device(Settings(asr_device="auto", compute_type="int8")) \
        == ("cpu", "int8")


def test_cpu_is_obeyed_even_where_metal_exists(ct2):
    ct2(metal=True)
    assert asr._asr_device(Settings(asr_device="cpu", compute_type="int8")) \
        == ("cpu", "int8")


def test_asking_for_metal_without_it_fails_loudly(ct2):
    """Rather than quietly running on the CPU for twenty minutes.

    Somebody who wrote mps in the settings did it for a reason. A silent fallback
    means the machine is slow and nothing says why.
    """
    ct2(metal=False)
    with pytest.raises(RuntimeError) as caught:
        asr._asr_device(Settings(asr_device="mps"))
    # Only the reason carries these words: the advice around it does not.
    assert "no Metal backend" in str(caught.value)
    assert "asr_device back to auto" in str(caught.value)


def test_int8_becomes_float16_on_the_gpu_and_float32_is_left_alone(ct2):
    ct2(metal=True)
    assert asr._asr_device(Settings(asr_device="mps", compute_type="int8"))[1] == "float16"
    assert asr._asr_device(Settings(asr_device="mps", compute_type="float32"))[1] == "float32"
    assert asr._asr_device(Settings(asr_device="mps", compute_type="bfloat16"))[1] == "bfloat16"


def test_settings_reject_a_device_that_does_not_exist():
    with pytest.raises(ValueError, match="asr_device"):
        Settings(asr_device="cuda").validate()
    for good in ("auto", "cpu", "mps"):
        Settings(asr_device=good).validate()


def test_the_cache_notices_the_device_changing(tmp_path, monkeypatch):
    """A transcript decoded on the GPU is not the one decoded in int8 on the CPU.

    Without the device in the fingerprint, switching would print "reusing the
    cache" and hand back the other one, which is the kind of wrong answer that
    survives for months.
    """
    monkeypatch.setenv("SCRIBA_HOME", str(tmp_path))
    from scriba import config as cfg
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "JOBS_DIR", tmp_path / "jobs")

    from scriba.pipeline import Job
    import scriba.pipeline as pipeline
    monkeypatch.setattr(pipeline, "JOBS_DIR", tmp_path / "jobs")

    source = tmp_path / "memo.wav"
    source.write_bytes(b"RIFF____WAVEfmt ")

    job = Job(source, Settings(asr_device="cpu"))
    on_cpu = job._asr_fingerprint()
    job.s = Settings(asr_device="mps")
    assert job._asr_fingerprint() != on_cpu


class FakeLogLevels:
    """Stands in for ctranslate2's log level, recording every change."""

    def __init__(self, level: int | None):
        # None is what CT2_VERBOSE=-3 looks like from Python: no level to read.
        self.level = level
        self.changes: list[int] = []

    def get_log_level(self) -> int:
        if self.level is None:
            raise KeyError("LogLevel.Off")
        return self.level

    def set_log_level(self, level: int) -> None:
        self.changes.append(level)
        self.level = level


@pytest.fixture
def levels(monkeypatch):
    def install(level):
        module = FakeLogLevels(level)
        monkeypatch.setitem(sys.modules, "ctranslate2", module)
        return module
    return install


def test_the_metal_load_is_quiet_and_the_level_comes_back(levels):
    # The Metal build warns on every model load that it is experimental, and the
    # app showed that line under its progress bar for the whole transcription.
    ct2 = levels(30)
    with asr._quiet_ctranslate2("mps"):
        assert ct2.level == 40
    assert ct2.level == 30


def test_the_level_comes_back_when_the_load_fails(levels):
    ct2 = levels(30)
    with pytest.raises(RuntimeError):
        with asr._quiet_ctranslate2("mps"):
            raise RuntimeError("model not found")
    assert ct2.level == 30


def test_the_cpu_load_does_not_touch_the_level(levels):
    ct2 = levels(30)
    with asr._quiet_ctranslate2("cpu"):
        pass
    assert ct2.changes == []


def test_the_tip_on_a_cpu_load_is_quiet_when_asked(levels):
    # A build with Metal answers a load on the CPU with a tip about Metal. The
    # language is guessed on the CPU on purpose, and the window showed the tip.
    ct2 = levels(30)
    with asr._quiet_ctranslate2("cpu", tip=True):
        assert ct2.level == 40
    assert ct2.level == 30


def test_a_level_already_quieter_is_not_made_louder(levels):
    ct2 = levels(50)
    with asr._quiet_ctranslate2("mps"):
        assert ct2.level == 50
    assert ct2.level == 50


def test_logging_switched_off_is_left_alone(levels):
    # CT2_VERBOSE=-3 has no Python level, so reading it raises. That used to
    # break the load on every device, not only on Metal.
    ct2 = levels(None)
    with asr._quiet_ctranslate2("mps"):
        pass
    assert ct2.changes == []
