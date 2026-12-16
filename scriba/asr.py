"""Transcription. The backend is abstracted; today it is whisperx/faster-whisper.

The settings are not the whisperx CLI defaults: they are tuned for real Italian
conversations recorded with a phone lying on the table, which is the use case
here. Every deviation is commented, so it can be checked instead of taken on faith.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .config import Settings, write_atomic

# Priming prompt: it shows whisper an example of the punctuation and accents we want.
# This is not "prompt magic". It conditions the decoder on the right register
# (spoken Italian, punctuated, with capital letters) and cuts down on the
# all-lowercase, comma-free transcripts that make the markdown unreadable.
DEFAULT_INITIAL_PROMPTS = {
    "it": ("Registrazione di una conversazione in italiano fra più persone. "
           "Trascrizione fedele, con punteggiatura, maiuscole e accenti corretti. "
           "Ecco, allora, secondo me la questione è un'altra: perché no?"),
    "es": ("Grabación de una conversación en español entre varias personas. "
           "Transcripción fiel, con puntuación, mayúsculas y acentos correctos. "
           "Bueno, entonces, a ver: ¿cómo lo hacemos? Vale, perfecto."),
    "en": ("Recording of a conversation in English between several people. "
           "Faithful transcription with punctuation and capitalisation. "
           "So, right, the way I see it is: why not?"),
}


@dataclass
class Transcript:
    segments: list[dict[str, Any]]
    language: str
    word_level: bool


@contextlib.contextmanager
def _quiet_ctranslate2(device: str, *, tip: bool = False) -> Iterator[None]:
    """Keep ctranslate2's warnings out of the output while a model loads on Metal.

    ctranslate2 warns on every model load on Metal that the backend is
    experimental, and the app shows the engine's last line under its progress
    bar: the warning sat there for the whole transcription, reading like a
    fault. It also takes the note that a requested int8 resolved to float16,
    which scriba never asks for on Metal.

    A build that has Metal also answers a load on the CPU, with a tip that Metal
    would be faster. `tip` quiets that one. The language is guessed on the CPU
    with a small model on purpose, and the tip sat under the bar meanwhile.

    The level is read only in those two cases, never made louder than it was, and
    put back whichever way the load ends. CT2_VERBOSE=-3 switches logging off with
    a level that has no Python equivalent: reading it raises, and there is nothing
    to quiet.
    """
    if device != "mps" and not tip:
        yield
        return
    import ctranslate2

    try:
        previous = ctranslate2.get_log_level()
    except KeyError:
        yield
        return
    ctranslate2.set_log_level(max(previous, logging.ERROR))
    try:
        yield
    finally:
        ctranslate2.set_log_level(previous)


def mps_available() -> tuple[bool, str]:
    """Whether this install of ctranslate2 can use the GPU, and why not when it cannot.

    ctranslate2 had no Metal backend until 4.9.0, which is the reason a seven-minute
    recording used to cost seven minutes of CPU. The backend (OpenNMT/CTranslate2#2077)
    is in the Apple Silicon wheels from that release on, and ctranslate2 itself keeps
    `device="auto"` on the CPU, so scriba asks the library whether it has the backend
    and picks Metal itself. An older install, or a build without Metal, must come
    back False, whatever GPU the Mac has.
    """
    try:
        import ctranslate2
    except ImportError:
        return False, "ctranslate2 is not installed"
    if not hasattr(ctranslate2, "get_mps_device_count"):
        return False, ("this ctranslate2 has no Metal backend: it is older than "
                       "4.9.0, the first release with one")
    try:
        if ctranslate2.get_mps_device_count() < 1:
            # From 4.9.0 the function is in every build and counts what it finds.
            return False, ("this ctranslate2 finds no Metal device: it was built "
                           "without Metal, or the machine has none")
    except Exception as exc:  # pragma: no cover - depends on the build
        return False, f"Metal unavailable: {exc}"
    return True, ""


def _asr_device(s) -> tuple[str, str]:
    """The device to decode on, and the numeric type to decode in.

    They are decided together because the sensible type differs per device: int8 is
    what makes the CPU bearable and was, when this was written, the slowest thing
    the GPU could be asked to do. Measured on an M4 with the branch build at
    2f6a066, batch of one: MPS int8 57.6 s against MPS float16 24.9 s and CPU int8
    50.5 s. Asking for int8 on Metal looked like asking for the fast path and got
    the slowest one in the build.

    Re-measured at branch head 74b510a0, which resolves a generic MPS int8 to
    int8_float16 and expands the weights to FP16 once on first use. The resolution
    happens and the speed does not follow: MPS int8 39.9 s against MPS float16
    16.2 s and CPU int8 35.1 s, repeated in a second pass at 38.0, 16.0 and 36.0.
    Turning the weight cache off with CT2_MPS_CACHE_INT8_FP16=0 costs 1.5%, inside
    the spread between windows, so the time is not going into the weights. The
    mapping below stands, now on a number rather than on an old one.

    On that head MPS int8 also produced different words from the other four
    configurations on one recording, dropping the first two words of a window,
    reproducibly. Another reason not to send anybody down that path by default.

    "auto" prefers Metal when the installed ctranslate2 has it. On the reference
    recording that is 80 s against 443 s, with 724 words against 725 and the same
    text; the whole difference is where the matrices are multiplied.
    """
    wanted = getattr(s, "asr_device", "auto")
    if wanted == "cpu":
        return "cpu", s.compute_type

    ok, why = mps_available()
    if wanted == "mps":
        if not ok:
            raise RuntimeError(
                f"asr_device is set to mps but {why}. Set asr_device back to "
                "auto to transcribe on the CPU.")
        return "mps", _mps_compute_type(s.compute_type)
    return ("mps", _mps_compute_type(s.compute_type)) if ok else ("cpu", s.compute_type)


def flash_available() -> tuple[bool, str]:
    """Whether this ctranslate2 can run whisper with FlashAttention on Metal.

    The option itself says nothing. It is older than its Metal version, because
    it was written for CUDA, and the Metal builds up to 4.9.0 take
    `flash_attention=True`, load the model, and then stop at the first decode with
    "MPS FlashAttention not implemented". The Metal version comes with
    OpenNMT/CTranslate2#2163, which is not in a release yet, and nothing on the
    whisper class tells the two apart. The same change gave `Generator` a
    `kv_cache_type`, so that is what this looks for. It is a stand-in for the real
    question and can be wrong both ways: `_run_whisper` catches a build that shows
    the sign and refuses, and asr_flash "on" asks a build that does not show it.
    """
    ok, why = mps_available()
    if not ok:
        return False, why
    import ctranslate2
    if not hasattr(getattr(ctranslate2, "Generator", None), "kv_cache_type"):
        return False, ("this ctranslate2 has Metal without FlashAttention: that "
                       "comes with OpenNMT/CTranslate2#2163")
    return True, ""


# The numeric types ctranslate2 loads a model in with FlashAttention: the ones
# whose activations are float16 or bfloat16. It refuses the rest at load.
_FLASH_TYPES = ("float16", "bfloat16", "int8_float16", "int8_bfloat16")


def _asr_flash(s, device: str, compute_type: str) -> bool:
    """Whether to ask ctranslate2 for FlashAttention on this run.

    On Metal it computes the attention of a 30-second window in tiles and never
    holds the full table of scores. Measured on an M4 on 14 December 2026 with a
    build of #2163 at 804a9fa, through this module with the default settings, on
    four recordings of 7 to 36 minutes: 406 s of transcription against 623 s on
    the 14 October build (4.8.2 at 35d1ecd), between 29% and 38% less on each.
    The words are not identical. With case and punctuation set aside, 1 to 4 words
    per recording differ, and on the two recordings where it was checked the two
    builds without FlashAttention differ from each other by 1 and by 9.

    "auto" turns it on where that was measured, float16 on Metal with a build that
    shows the sign, and nowhere else. "on" asks whatever the sign says, because
    the sign can be wrong, and fails with the reason where it cannot work at all.
    """
    wanted = getattr(s, "asr_flash", "auto")
    if wanted == "off":
        return False
    if wanted == "on":
        if device != "mps":
            if getattr(s, "asr_device", "auto") == "cpu":
                why = "asr_device is cpu"
            else:
                why = mps_available()[1] or "transcription is not on Metal"
            raise RuntimeError(
                f"asr_flash is on but {why}. FlashAttention here is for Metal: "
                "set asr_flash back to auto.")
        if compute_type not in _FLASH_TYPES:
            raise RuntimeError(
                f"asr_flash is on and compute_type is {compute_type}. ctranslate2 "
                "runs FlashAttention in float16 or bfloat16 only: set compute_type "
                "to float16, or asr_flash back to auto.")
        return True
    return device == "mps" and compute_type == "float16" and flash_available()[0]


def _mps_compute_type(requested: str) -> str:
    """float16 on the GPU unless somebody insisted on something else.

    int8 is the scriba default because of the CPU, and carrying it over to Metal
    would silently pick the slowest configuration this build offers. A person who
    writes float32 in the settings meant it and gets it.
    """
    return "float16" if requested in ("int8", "int8_float32", "auto", "default") else requested


def _cpu_threads(requested: int) -> int:
    if requested > 0:
        return requested
    # The count is for the CPU path. Only the P cores are worth using. Throwing
    # the E cores in makes it slower, not faster: they run about 4x behind, and the
    # sync barrier waits for the slowest thread. That is why the sysctl below asks
    # for perflevel0, the P cluster.
    try:
        import subprocess
        perf = int(subprocess.run(["sysctl", "-n", "hw.perflevel0.logicalcpu"],
                                  capture_output=True, text=True).stdout.strip())
        return max(perf, 1)
    except Exception:
        return max((os.cpu_count() or 4) // 2, 1)


def build_asr_options(s: Settings) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "beam_size": s.beam_size,
        "best_of": s.beam_size,
        # The temperature fallback is the safety net against loops: if greedy
        # decoding produces text that is too compressible (repetitions) or too
        # unlikely, it retries hotter. Removing it makes the output unstable.
        "temperatures": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if s.temperature_fallback else [0.0],
        "compression_ratio_threshold": s.compression_ratio_threshold,
        "log_prob_threshold": s.log_prob_threshold,
        "no_speech_threshold": s.no_speech_threshold,
        # False: every window is independent. With True, whisper latches onto its
        # own previous output and falls into repetition loops during long pauses.
        # That is the classic failure on voice memos full of silences.
        "condition_on_previous_text": s.condition_on_previous_text,
        "initial_prompt": (s.initial_prompt if s.initial_prompt is not None
                           else DEFAULT_INITIAL_PROMPTS.get(s.language)),
        "hotwords": ", ".join(s.hotwords) if s.hotwords else None,
        "suppress_numerals": False,
    }
    return opts


def transcribe(
    wav: Path,
    s: Settings,
    *,
    progress: bool = True,
) -> Transcript:
    import whisperx

    # The words can come from two places. The boundaries only ever come from one.
    #
    # Apple's transcriber runs on the Neural Engine and returns text in about a
    # hundredth of the time whisper takes on this hardware, but its word ranges
    # are contiguous: each word starts where the last one ended, so the silence
    # between them ends up inside them. Speaker attribution is decided by overlap
    # with the diarization, so that would cost exactly what this tool is for.
    #
    # Whichever engine writes the text, wav2vec2 places the words. That is the
    # same alignment stage as before, and on the reference recording the pair
    # measured better than the pipeline it replaces: 0.223 s average word against
    # 0.282 s, and 221 s of silence recognised against 182 s.
    if s.backend == "apple":
        return _transcribe_apple(wav, s, progress=progress)

    device, compute_type = _asr_device(s)
    threads = _cpu_threads(s.threads)
    # "auto" is a scriba value, not a whisper one: by this point it must already be
    # resolved to an ISO code. Passing it through would make whisper look for a
    # language called "auto" and fail with an opaque error halfway through loading.
    language = None if s.language in ("", "auto", None) else s.language

    flash = _asr_flash(s, device, compute_type)

    if device == "mps":
        print(f"[scriba] transcription: {s.model} on Metal "
              f"({compute_type}{', FlashAttention' if flash else ''})")

    def load(with_flash: bool):
        with _quiet_ctranslate2(device):
            return _load_whisper(s, device, compute_type, language, threads,
                                 flash=with_flash)

    audio = whisperx.load_audio(str(wav))
    model, result = _run_whisper(load, audio, s, flash=flash, progress=progress)
    language = result.get("language", s.language)

    # Free the memory right away: large-v3 int8 takes ~1.6 GB, the alignment model
    # ~1.3 GB and pyannote another GB. On a 16 GB machine it is better not to keep
    # all three alive at once.
    _unload_whisper(model)
    del model
    import gc
    gc.collect()

    word_level = False
    if s.align:
        try:
            # The trailing colon matters: the app detects this phase from the
            # "alignment:" prefix, and the failure message below deliberately does
            # not carry it. Without that distinction the app would announce
            # "aligning" at the exact moment alignment gave up.
            print(f"[scriba] alignment: word-level timestamps ({language})")
            align_model, metadata = whisperx.load_align_model(
                language_code=language, device=device
            )
            result = whisperx.align(
                result["segments"], align_model, metadata, audio, device,
                return_char_alignments=False, print_progress=progress,
            )
            word_level = True
            del align_model
            gc.collect()
            _empty_mps_cache()
        except Exception as exc:  # pragma: no cover - depends on the network
            # Alignment is an improvement, not a requirement: without it the
            # timestamps stay whisper's (coarser) ones and diarization works
            # per segment instead of per word.
            print(f"[scriba] alignment failed ({exc}); continuing without word-level timestamps")

    return Transcript(segments=result["segments"], language=language, word_level=word_level)


def _load_whisper(s, device: str, compute_type: str, language: str | None,
                  threads: int, *, flash: bool):
    """The whisperX pipeline, around a model that has FlashAttention when asked.

    whisperx.load_model builds the faster-whisper model itself and has no argument
    that reaches ctranslate2. It does take a model somebody else built, and
    faster-whisper hands the keywords it does not know down to ctranslate2, so the
    model is built here, the way whisperX would have, with the one extra word.
    """
    import whisperx

    extra = {}
    if flash:
        from whisperx.asr import WhisperModel
        extra["model"] = WhisperModel(s.model, device=device, compute_type=compute_type,
                                      cpu_threads=threads, flash_attention=True)
    return whisperx.load_model(
        s.model,
        device=device,
        compute_type=compute_type,
        language=language,
        asr_options=build_asr_options(s),
        vad_options={"vad_onset": s.vad_onset, "vad_offset": s.vad_offset},
        threads=threads,
        **extra,
    )


def _run_whisper(load: Callable[[bool], Any], audio, s, *, flash: bool,
                 progress: bool) -> tuple[Any, dict[str, Any]]:
    """Transcribe, and do it once more without FlashAttention if the build refuses.

    `flash_available` reads a sign that the build has it, and a sign can be wrong.
    ctranslate2 refuses in two places: when the model loads, and at the first
    window it decodes. The releases up to 4.9.0 raise a RuntimeError there, the
    build of #2163 raises ValueError for the inputs it does not take, and both
    name FlashAttention. A recording must not be lost to a faster way of doing
    the same thing, so on "auto" the model is loaded again without it and the
    recording starts over. "on" asked for it by name and gets the error, with
    the setting that caused it.
    """
    def run(with_flash: bool):
        model = load(with_flash)
        try:
            return model, model.transcribe(audio, batch_size=s.batch_size,
                                           print_progress=progress)
        except BaseException:
            # The weights go back before anything else is loaded in their place.
            _unload_whisper(model)
            raise

    if not flash:
        return run(False)
    try:
        return run(True)
    except (RuntimeError, ValueError) as exc:
        if "FlashAttention" not in str(exc):
            raise
        if getattr(s, "asr_flash", "auto") == "on":
            raise RuntimeError(
                f"asr_flash is on and this ctranslate2 refused it: {exc}. Set "
                "asr_flash back to auto to transcribe without it.") from exc
        print("[scriba] transcription: this ctranslate2 refused FlashAttention "
              f"({exc}); starting again without")
    return run(False)


def _unload_whisper(model) -> None:
    """Hand the decoder's device memory back before the aligner asks for its own.

    `del model` only drops the Python reference. The weights go back when the C++
    model behind it is destroyed, and a reference still held somewhere, or a
    Metal buffer still in flight, delays that; this call asks for it outright.
    The process this runs in ends soon after (see stage.py), so it is not what
    rescues a long file. It lowers the peak between whisper and the aligner,
    which on a 16 GB Mac is where the two overlapped. Best effort: a version
    without the method, or a pipeline laid out differently, just skips it.
    """
    try:
        model.model.model.unload_model()
    except Exception:
        pass


def _empty_mps_cache() -> None:
    """Let torch return what its Metal allocator is caching, after the aligner."""
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def transcribe_to_file(wav: str, settings: dict[str, Any], out: str, *,
                       report: Callable[[str], None]) -> None:
    """The transcription stage as stage.call runs it: models in, transcript.json out.

    Arguments and result are plain data because they cross a process boundary.
    The words go to a file rather than back through a pipe: an hour of word-level
    segments is megabytes, and the parent has to read the file afterwards anyway.
    The device is worked out and reported here, not in the parent, so that the
    parent never asks CTranslate2 about Metal, let alone opens it.
    """
    s = Settings(**settings)
    # Say where it is actually running. This line used to hardcode "CPU",
    # which was true for as long as there was no alternative and became a lie
    # the moment there was one.
    device, compute = _asr_device(s)
    report(f"transcription: {s.model} in {s.language} "
           f"({'Metal' if device == 'mps' else 'CPU'}, {compute})")
    t = transcribe(Path(wav), s)
    write_atomic(Path(out), json.dumps(
        {"segments": t.segments, "language": t.language, "word_level": t.word_level},
        ensure_ascii=False,
    ))


def transcribe_many_to_files(items: list[dict[str, str]], settings: dict[str, Any], *,
                             report: Callable[[str], None]) -> None:
    """Several short recordings, each in its own language, in one stage process.

    For `scriba conversations`: a fair or a dinner moves between languages from one
    conversation to the next, and the file was transcribed in the one language that
    won the vote. Each item is `{"wav", "language", "out", "label"}`, and each
    gets transcript.json's shape in `out`. One process for all of them, for the
    same reason as the main stage: the Metal memory goes back when it exits.
    """
    for item in items:
        s = Settings(**{**settings, "language": item["language"]})
        report(f"transcription: {item.get('label', Path(item['wav']).stem)} "
               f"in {item['language']}")
        t = transcribe(Path(item["wav"]), s, progress=False)
        write_atomic(Path(item["out"]), json.dumps(
            {"segments": t.segments, "language": t.language, "word_level": t.word_level},
            ensure_ascii=False,
        ))


def _transcribe_apple(wav: Path, s: Settings, *, progress: bool = True) -> Transcript:
    import gc

    import whisperx

    from . import apple

    language = s.language if s.language not in ("", "auto", None) else "en"
    print(f"[scriba] transcription: Apple on-device model in {language} (Neural Engine)")
    segments = apple.transcribe(wav, language)
    if not segments:
        raise RuntimeError(
            f"the Apple model produced nothing for {wav.name}. Either the recording "
            "holds no speech it recognises, or the language is wrong."
        )

    word_level = False
    if s.align:
        try:
            print(f"[scriba] alignment: word-level timestamps ({language})")
            audio = whisperx.load_audio(str(wav))
            align_model, metadata = whisperx.load_align_model(
                language_code=language, device="cpu"
            )
            aligned = whisperx.align(
                [{k: v for k, v in seg.items() if k != "confidence"} for seg in segments],
                align_model, metadata, audio, "cpu",
                return_char_alignments=False, print_progress=progress,
            )
            # Carry the confidence across. The aligner knows nothing about it, and
            # it is the one thing this engine gives that whisper does not.
            by_start = {round(float(seg["start"]), 2): seg.get("confidence")
                        for seg in segments}
            for seg in aligned["segments"]:
                conf = by_start.get(round(float(seg.get("start", -1)), 2))
                if conf is not None:
                    seg["confidence"] = conf
            segments = aligned["segments"]
            word_level = True
            del align_model
            gc.collect()
        except Exception as exc:
            print(f"[scriba] alignment failed ({exc}); keeping the model's own "
                  "timings, which run word into word")

    return Transcript(segments=segments, language=language, word_level=word_level)
