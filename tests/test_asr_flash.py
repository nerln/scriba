"""Tests for when whisper is asked for FlashAttention, and for the build that says no.

FlashAttention on Metal comes with OpenNMT/CTranslate2#2163, which is not in a
release. The trap is that the option is older than the Metal version of it: the
Metal builds before #2163 take `flash_attention=True`, load the model with it, and
stop at the first decode with "MPS FlashAttention not implemented". Measured on
14 December 2026 with the build installed here on that day (4.8.2 at 35d1ecd) and
with the 4.9.0 wheel from PyPI: both took the option, both failed at `generate`.

So two things are checked. scriba must not ask a build that lacks it, and if it
asks one that turns out to refuse, the recording is transcribed anyway.
"""

from __future__ import annotations

import sys
import types
from dataclasses import asdict
from pathlib import Path

import pytest

from scriba import asr
from scriba.config import Settings


class FakeCT2:
    """Stands in for ctranslate2: with or without Metal, with or without #2163."""

    def __init__(self, *, metal: bool, flash: bool, devices: int = 1):
        if metal:
            self.get_mps_device_count = lambda: devices
        # The whisper class looks the same before and after. What #2163 added
        # where Python can see it is a kv_cache_type on Generator.
        self.Generator = type("Generator", (), {"kv_cache_type": "auto"} if flash else {})
        self.level = 30

    # asr.transcribe quiets the library while a model loads on Metal.
    def get_log_level(self) -> int:
        return self.level

    def set_log_level(self, level: int) -> None:
        self.level = level


@pytest.fixture
def ct2(monkeypatch):
    def install(**kwargs):
        module = FakeCT2(**kwargs)
        monkeypatch.setitem(sys.modules, "ctranslate2", module)
        return module
    return install


# --------------------------------------------------------------------------- #
# The sign
# --------------------------------------------------------------------------- #

def test_a_released_metal_build_has_no_flash(ct2):
    ct2(metal=True, flash=False)
    ok, why = asr.flash_available()
    assert ok is False
    # The reason names where it comes from, so nobody goes looking for a setting.
    assert "2163" in why


def test_a_build_of_2163_has_it(ct2):
    ct2(metal=True, flash=True)
    assert asr.flash_available() == (True, "")


def test_without_metal_the_reason_is_metal(ct2):
    ct2(metal=False, flash=True)
    ok, why = asr.flash_available()
    assert ok is False and "no Metal backend" in why


def test_a_module_with_no_generator_is_not_fatal(monkeypatch):
    module = types.SimpleNamespace(get_mps_device_count=lambda: 1)
    monkeypatch.setitem(sys.modules, "ctranslate2", module)
    assert asr.flash_available()[0] is False


# --------------------------------------------------------------------------- #
# auto, on, off
# --------------------------------------------------------------------------- #

def test_auto_turns_it_on_for_float16_on_metal(ct2):
    ct2(metal=True, flash=True)
    assert asr._asr_flash(Settings(), "mps", "float16") is True


def test_auto_leaves_the_other_types_alone(ct2):
    """float16 is what was measured. ctranslate2 refuses float32 with FlashAttention
    when it loads the model, and nobody ran bfloat16 here."""
    ct2(metal=True, flash=True)
    assert asr._asr_flash(Settings(), "mps", "float32") is False
    assert asr._asr_flash(Settings(), "mps", "bfloat16") is False


def test_auto_does_not_ask_a_build_that_lacks_it(ct2):
    """The released wheels would take the option and fail at the first window."""
    ct2(metal=True, flash=False)
    assert asr._asr_flash(Settings(), "mps", "float16") is False


def test_auto_is_off_on_the_cpu_whatever_the_type(ct2):
    ct2(metal=True, flash=True)
    assert asr._asr_flash(Settings(), "cpu", "int8") is False
    # The device decides, not the type: float16 on the CPU must not ask either.
    assert asr._asr_flash(Settings(), "cpu", "float16") is False


def test_off_is_obeyed_where_it_exists(ct2):
    ct2(metal=True, flash=True)
    assert asr._asr_flash(Settings(asr_flash="off"), "mps", "float16") is False


def test_on_asks_past_what_was_measured(ct2):
    """Nobody ran bfloat16 on Metal. ctranslate2 loads it with FlashAttention, so "on" asks."""
    ct2(metal=True, flash=True)
    assert asr._asr_flash(Settings(asr_flash="on"), "mps", "bfloat16") is True


def test_on_asks_a_build_that_does_not_show_the_sign(ct2):
    """The sign is a stand-in. If a release drops it and keeps FlashAttention,
    "auto" stops asking and "on" is the way through; a build that really lacks it
    answers for itself, and `_run_whisper` passes the answer on."""
    ct2(metal=True, flash=False)
    assert asr._asr_flash(Settings(asr_flash="on"), "mps", "float16") is True


def test_on_with_float32_fails_and_names_the_setting(ct2):
    """ctranslate2 takes FlashAttention in fp16 and bf16 only, and says so at load,
    in its own words and after the weights were read."""
    ct2(metal=True, flash=True)
    with pytest.raises(RuntimeError, match="compute_type is float32"):
        asr._asr_flash(Settings(asr_flash="on"), "mps", "float32")


def test_on_with_the_cpu_asked_for_says_so(ct2):
    ct2(metal=True, flash=True)
    with pytest.raises(RuntimeError, match="asr_device is cpu"):
        asr._asr_flash(Settings(asr_flash="on", asr_device="cpu"), "cpu", "int8")


def test_on_without_metal_gives_the_reason_metal_is_missing(ct2):
    """asr_device is auto and nobody set the CPU: the cause is the library."""
    ct2(metal=False, flash=False)
    with pytest.raises(RuntimeError) as caught:
        asr._asr_flash(Settings(asr_flash="on"), "cpu", "int8")
    assert "older than 4.9.0" in str(caught.value)
    assert "asr_device is cpu" not in str(caught.value)


def test_settings_reject_a_value_that_does_not_exist():
    with pytest.raises(ValueError, match="asr_flash"):
        Settings(asr_flash="yes").validate()
    for good in ("auto", "on", "off"):
        Settings(asr_flash=good).validate()


# --------------------------------------------------------------------------- #
# Building the model
# --------------------------------------------------------------------------- #

class FakePipeline:
    """A whisperX pipeline that decodes, or refuses the way ctranslate2 does."""

    def __init__(self, *, error: Exception | None = None):
        self.error = error
        self.unloaded = False
        self.calls: list[dict] = []
        outer = self

        class Inner:
            def unload_model(self):
                outer.unloaded = True

        self.model = types.SimpleNamespace(model=Inner())

    def transcribe(self, audio, *, batch_size, print_progress):
        self.calls.append({"audio": audio, "batch_size": batch_size,
                           "print_progress": print_progress})
        if self.error is not None:
            raise self.error
        return {"segments": [{"text": "hola"}], "language": "es"}


@pytest.fixture
def whisperx_stand_in(monkeypatch):
    """whisperx.load_model and whisperx.asr.WhisperModel, recording what they get.

    `refusal` is what the pipeline raises when it was handed a model built with
    FlashAttention, which is how a build that shows the sign and refuses behaves.
    """
    seen = types.SimpleNamespace(models=[], loads=[], pipelines=[], refusal=None)

    class WhisperModel:
        def __init__(self, name, **kwargs):
            self.kwargs = kwargs
            seen.models.append((name, kwargs))

    def load_model(name, **kwargs):
        seen.loads.append((name, kwargs))
        flash = getattr(kwargs["model"], "kwargs", {}).get("flash_attention")
        pipeline = FakePipeline(error=seen.refusal if flash else None)
        seen.pipelines.append(pipeline)
        return pipeline

    package = types.ModuleType("whisperx")
    package.load_model = load_model
    package.load_audio = lambda path: f"audio of {path}"
    module = types.ModuleType("whisperx.asr")
    module.WhisperModel = WhisperModel
    package.asr = module
    monkeypatch.setitem(sys.modules, "whisperx", package)
    monkeypatch.setitem(sys.modules, "whisperx.asr", module)
    return seen


def test_with_flash_the_model_is_built_here_with_the_option(whisperx_stand_in):
    """whisperx.load_model cannot pass a word down to ctranslate2, a model can."""
    from whisperx.asr import WhisperModel

    seen = whisperx_stand_in
    s = Settings(model="large-v3")
    asr._load_whisper(s, "mps", "float16", "es", 4, flash=True)

    (name, built), = seen.models
    assert name == "large-v3"
    assert built == {"device": "mps", "compute_type": "float16", "cpu_threads": 4,
                     "flash_attention": True}
    (_, loaded), = seen.loads
    assert isinstance(loaded["model"], WhisperModel)
    # The pipeline around it is the one whisperX would have made.
    assert loaded["device"] == "mps" and loaded["compute_type"] == "float16"
    assert loaded["language"] == "es" and loaded["threads"] == 4


def test_without_flash_the_model_is_built_without_the_word(whisperx_stand_in):
    """Built here all the same, for the check for loops, and never told flash=False:
    a ctranslate2 from before the option would refuse the keyword."""
    seen = whisperx_stand_in
    asr._load_whisper(Settings(), "cpu", "int8", None, 4, flash=False)
    (_, built), = seen.models
    assert built == {"device": "cpu", "compute_type": "int8", "cpu_threads": 4}
    (_, loaded), = seen.loads
    assert loaded["model"].kwargs is built


# --------------------------------------------------------------------------- #
# The build that refuses
# --------------------------------------------------------------------------- #

# What the releases up to 4.9.0 raise at the first decode, and what the build of
# #2163 raises for inputs it does not take (std::invalid_argument, a ValueError
# by the time it reaches Python).
OLD_REFUSAL = RuntimeError("MPS FlashAttention not implemented")
NEW_REFUSAL = ValueError("invalid MPS FlashAttention inputs")


def _loader(*pipelines):
    """A loader handing out `pipelines` in order, noting what it was asked for
    and whether the pipeline before had given its memory back by then."""
    asked: list[tuple[bool, bool | None]] = []

    def load(flash: bool):
        before = pipelines[len(asked) - 1].unloaded if asked else None
        asked.append((flash, before))
        return pipelines[len(asked) - 1]

    return load, asked


@pytest.mark.parametrize("refusal", [OLD_REFUSAL, NEW_REFUSAL])
def test_a_refusal_at_the_first_window_starts_again_without(refusal, capsys):
    """A recording is not lost to a faster way of doing the same thing."""
    refusing, plain = FakePipeline(error=refusal), FakePipeline()
    load, asked = _loader(refusing, plain)

    model, result = asr._run_whisper(load, "audio", Settings(batch_size=8),
                                     flash=True, progress=True)

    # Asked with it, then without, and the model that refused had already given
    # its memory back when the second one loaded: two large-v3 do not fit well in
    # 16 GB.
    assert asked == [(True, None), (False, True)]
    assert model is plain and result["segments"] == [{"text": "hola"}]
    # The second pass is the same request: same audio, batch and progress.
    assert plain.calls == [{"audio": "audio", "batch_size": 8, "print_progress": True}]
    # The window reads the phase from this prefix: it must stay "transcribing".
    assert "[scriba] transcription:" in capsys.readouterr().out


def test_a_refusal_while_the_model_loads_starts_again_too():
    """ctranslate2 also refuses at load, for a numeric type it does not take."""
    plain = FakePipeline()
    asked: list[bool] = []

    def load(flash: bool):
        asked.append(flash)
        if flash:
            raise RuntimeError("FlashAttention only support fp16 and bf16 data type")
        return plain

    model, result = asr._run_whisper(load, "audio", Settings(), flash=True,
                                     progress=False)
    assert asked == [True, False] and model is plain


def test_on_gets_the_error_with_the_setting_that_caused_it():
    load, asked = _loader(FakePipeline(error=OLD_REFUSAL), FakePipeline())
    with pytest.raises(RuntimeError) as caught:
        asr._run_whisper(load, "audio", Settings(asr_flash="on"), flash=True,
                         progress=False)
    assert [flash for flash, _ in asked] == [True]
    assert "asr_flash is on" in str(caught.value)
    assert "MPS FlashAttention not implemented" in str(caught.value)


def test_another_error_is_not_mistaken_for_the_refusal():
    broken = FakePipeline(error=RuntimeError("out of memory"))
    load, asked = _loader(broken, FakePipeline())
    with pytest.raises(RuntimeError, match="out of memory"):
        asr._run_whisper(load, "audio", Settings(), flash=True, progress=False)
    assert [flash for flash, _ in asked] == [True]
    # Whatever went wrong, the weights do not stay behind.
    assert broken.unloaded is True


def test_a_run_without_flash_is_never_retried():
    load, asked = _loader(FakePipeline(error=OLD_REFUSAL), FakePipeline())
    with pytest.raises(RuntimeError):
        asr._run_whisper(load, "audio", Settings(), flash=False, progress=False)
    assert [flash for flash, _ in asked] == [False]


def test_a_run_that_works_loads_once_and_passes_the_request_on():
    working = FakePipeline()
    load, asked = _loader(working)
    model, result = asr._run_whisper(load, "audio", Settings(batch_size=4), flash=True,
                                     progress=True)
    assert asked == [(True, None)] and model is working
    assert working.calls == [{"audio": "audio", "batch_size": 4, "print_progress": True}]


# --------------------------------------------------------------------------- #
# The whole of asr.transcribe, on stand-ins
# --------------------------------------------------------------------------- #

def test_transcribe_asks_for_flash_and_says_so(ct2, whisperx_stand_in, capsys):
    ct2(metal=True, flash=True)
    seen = whisperx_stand_in

    t = asr.transcribe(Path("memo.wav"), Settings(align=False, language="es"),
                       progress=False)

    assert t.segments == [{"text": "hola"}] and t.language == "es"
    (_, built), = seen.models
    assert built["flash_attention"] is True and built["compute_type"] == "float16"
    assert "on Metal (float16, FlashAttention)" in capsys.readouterr().out


def test_transcribe_on_a_released_build_is_what_it_was(ct2, whisperx_stand_in, capsys):
    ct2(metal=True, flash=False)
    seen = whisperx_stand_in

    asr.transcribe(Path("memo.wav"), Settings(align=False, language="es"), progress=False)

    (_, built), = seen.models
    assert "flash_attention" not in built and len(seen.loads) == 1
    out = capsys.readouterr().out
    assert "on Metal (float16)" in out and "FlashAttention" not in out


def test_transcribe_keeps_the_recording_when_the_build_refuses(ct2, whisperx_stand_in,
                                                               capsys):
    """The wiring, not only the helper: the second load must be the one without."""
    ct2(metal=True, flash=True)
    seen = whisperx_stand_in
    seen.refusal = NEW_REFUSAL

    t = asr.transcribe(Path("memo.wav"), Settings(align=False, language="es"),
                       progress=False)

    assert t.segments == [{"text": "hola"}]
    first, second = (built for _, built in seen.models)
    assert first["flash_attention"] is True and "flash_attention" not in second
    assert seen.pipelines[0].unloaded is True
    assert "starting again without" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The cache
# --------------------------------------------------------------------------- #

@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRIBA_HOME", str(tmp_path))
    from scriba import config as cfg
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "JOBS_DIR", tmp_path / "jobs")

    from scriba.pipeline import Job
    import scriba.pipeline as pipeline
    monkeypatch.setattr(pipeline, "JOBS_DIR", tmp_path / "jobs")

    source = tmp_path / "memo.wav"
    source.write_bytes(b"RIFF____WAVEfmt ")
    return Job(source, Settings())


def test_auto_keeps_every_transcript_made_before_the_setting_existed(job):
    """Installing a build that has it must not redo every recording.

    FlashAttention moves a few words per recording, as a newer build of the library
    does, and a build is not in the fingerprint either.
    """
    with_the_field = job._asr_fingerprint()
    before = asdict(Settings())
    del before["asr_flash"]
    job.s = types.SimpleNamespace(**before)
    assert job._asr_fingerprint() == with_the_field


def test_writing_on_or_off_makes_a_transcript_of_its_own(job):
    """Somebody comparing the two must not be handed the same transcript twice."""
    auto = job._asr_fingerprint()
    job.s = Settings(asr_flash="on")
    on = job._asr_fingerprint()
    job.s = Settings(asr_flash="off")
    off = job._asr_fingerprint()
    assert len({auto, on, off}) == 3
