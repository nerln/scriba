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
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from . import earlier, recipes
from .config import Settings, write_atomic

# The prompts scriba put in front of every window until 24 December 2026, to show
# whisper the punctuation and accents we wanted. They cost more than they gave: over a
# stretch with no speech whisper says the end of the prompt back, and asked for the times
# as well it does so in a loop, ten or fourteen times over. No first reading has them any
# more. They are for the second reading of a window that came out bare (`is_bare`), where
# there is speech and only the punctuation is taken, and for `asr_timestamps = false`,
# which reproduces what scriba did then, to measure against.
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


def initial_prompt_for(s: Settings) -> str | None:
    """What goes in front of every window: what the person wrote, or nothing."""
    if s.initial_prompt is not None:
        return s.initial_prompt or None
    return None if s.asr_timestamps else DEFAULT_INITIAL_PROMPTS.get(s.language)


def build_asr_options(s: Settings) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "beam_size": s.beam_size,
        "best_of": s.beam_size,
        # whisperX takes these and its batched decoder reads none of them: not the
        # temperatures, nor the log-prob and no-speech limits, nor best_of. They are
        # passed for the day it does. The compression limit is the exception, because
        # `_windows_model` reads it.
        "temperatures": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if s.temperature_fallback else [0.0],
        "compression_ratio_threshold": s.compression_ratio_threshold,
        "log_prob_threshold": s.log_prob_threshold,
        "no_speech_threshold": s.no_speech_threshold,
        # False: every window is independent. With True, whisper latches onto its
        # own previous output and falls into repetition loops during long pauses.
        # That is the classic failure on voice memos full of silences.
        "condition_on_previous_text": s.condition_on_previous_text,
        "initial_prompt": initial_prompt_for(s),
        "hotwords": ", ".join(s.hotwords) if s.hotwords else None,
        "suppress_numerals": False,
        # whisperX asks whisper for the words alone, with no times between them, and
        # in that mode large-v3 leaves sentences out: it writes the first stretch of
        # a window, jumps to one it likes better, or stops, and nothing in the output
        # says so. Asked to write the times as well it goes through the window in
        # order. The times themselves are thrown away: the aligner places the words.
        # Two things this does not cure. It can stop at the last phrase that ends
        # inside the window and leave the rest to a next pass whisperX never makes
        # (the last seconds, in windows cut in the middle of a sentence). And it loops
        # more, which `_windows_model` watches for.
        "without_timestamps": not s.asr_timestamps,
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
    # Never on Metal. Every sentence is a tensor of another length, Metal keeps a compiled
    # graph for each, and the memory only grows: on a meeting of 16 minutes it went from 3
    # GB to 10 in half a minute, and the five recordings of an hour or more had come out
    # without word times. The CPU takes as long (37 s for those 16 minutes) in 1.4 GB.
    if s.align:
        where, align_model = "cpu" if device == "mps" else device, None
        try:
            # The trailing colon matters: the app detects this phase from the
            # "alignment:" prefix, and the failure messages below deliberately do
            # not carry it. Without that distinction the app would announce
            # "aligning" at the exact moment alignment gave up.
            print(f"[scriba] alignment: word-level timestamps ({language})")
            align_model, metadata = whisperx.load_align_model(
                language_code=language, device=where
            )
            result = whisperx.align(
                result["segments"], align_model, metadata, audio, where,
                return_char_alignments=False, print_progress=progress,
            )
            word_level = True
        except Exception as exc:
            # Alignment is an improvement, not a requirement: without it the
            # timestamps stay whisper's (coarser) ones and diarization works
            # per segment instead of per word.
            print(f"[scriba] alignment failed ({exc}); continuing without word-level timestamps")
        finally:
            del align_model
            gc.collect()
            _empty_mps_cache()

    return Transcript(segments=result["segments"], language=language, word_level=word_level)


def compression_ratio(text: str) -> float:
    """How many times smaller the text gets when compressed, as whisper measures it.

    Speech stays under 2.4. A phrase said over and over goes far above it.
    """
    raw = text.encode()
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


# Words as they are said: "c'è" and "uh-huh" are one each.
_WORD = re.compile(r"\w+(?:['’-]\w+)*")
# A run is one phrase said this many times without a break, and long enough that a
# person saying it that often would be strange: "grazie" six times is a goodbye. A
# whole sentence of eight words or more needs fewer.
_TIMES, _TIMES_LONG, _LONG = 5, 3, 8
_RUN_WORDS, _RUN_CHARS = 10, 60
# How many sayings stay when a run is cut down: enough to read as a repetition.
_KEPT = 3


@dataclass(frozen=True)
class Run:
    said: str       # the phrase, lower case and without punctuation
    times: int
    words: int
    start: int      # where it starts, where its third saying ends, where it ends
    kept: int
    end: int


def runs(text: str) -> list[Run]:
    """The places where one phrase is said over and over, in order."""
    found = list(_WORD.finditer(text))
    words = [w.group().lower() for w in found]
    out: list[Run] = []
    i = 0
    while i < len(words):
        for size in range(1, (len(words) - i) // _TIMES_LONG + 1):
            phrase, times = words[i:i + size], 1
            while words[i + times * size:i + (times + 1) * size] == phrase:
                times += 1
            to = i + times * size
            enough = _TIMES if size < _LONG else _TIMES_LONG
            if times < enough or (times * size < _RUN_WORDS and
                                  found[to - 1].end() - found[i].start() < _RUN_CHARS):
                continue
            kept = found[i + _KEPT * size - 1].end()
            # A loop stops where the tokens run out, which is often half way through.
            if to < len(words) and words[to:] == phrase[:len(words) - to]:
                to = len(words)
            out.append(Run(" ".join(phrase), times, times * size, found[i].start(), kept,
                           found[to - 1].end()))
            i = to
            break
        else:
            i += 1
    # The same thing where there are no words to count: "hahaha" as one, a row of
    # notes or dots, scripts that put no space between words.
    for m in re.finditer(r"(.{1,60}?)\1{4,}", text, re.S):
        unit, whole = m.group(1), m.group()
        if (len(whole) < _RUN_CHARS or any(c.isdigit() for c in unit)
                or any(r.start < m.end() and m.start() < r.end for r in out)):
            continue
        times = len(whole) // len(unit)
        out.append(Run(unit.strip().lower(), times, times, m.start(),
                       m.start() + _KEPT * len(unit), m.end()))
    return sorted(out, key=lambda r: r.start)


def is_loop(text: str, limit: float) -> bool:
    """Whether a window is worth decoding twice, because it says one thing over and over.

    Whisper's own test is the compression ratio of the whole window, and it misses a
    short loop between good sentences: seventeen times the same word, in the place of
    something somebody said, still compressed under the limit. So a run counts too.

    It is a reason to look twice and nothing more. People repeat themselves, sing, count
    votes and laugh, and some scripts compress past the limit saying ordinary things.
    """
    return compression_ratio(text) > limit or bool(runs(text))


def _cut(text: str, which: list[Run], *, whole: bool = False) -> str:
    """The text with these runs brought down to three sayings, or taken out whole."""
    out, at = [], 0
    for r in which:
        out.append(text[at:r.start if whole else r.kept])
        at = r.end
    return "".join(out) + text[at:]


def best_reading(first: str, second: str) -> str:
    """Which of two readings of a window to keep, and with how much of its loop.

    `first` has the times and may loop. `second` is words alone, the way that skips: it
    can come back empty, or two words long. So the one kept is the one that says more
    outside its loops, `first` can never end up as nothing, and a window that is a loop
    and nothing else gives way to whatever the second reading heard.

    A run both readings have, with about the same number of sayings, was said: a count
    of hands, a breathing exercise. A decoder that is stuck stops where its tokens run
    out, not where the other one stopped. Those stay as they are; the rest are cut.
    """
    ones, twos = runs(first), runs(second)

    def said(r: Run, others: list[Run]) -> bool:
        return r.words <= 40 and any(
            r.said == o.said and abs(r.times - o.times) <= max(1, r.times // 5) for o in others)

    ones = [r for r in ones if not said(r, twos)]
    twos = [r for r in twos if not said(r, runs(first))]

    def content(text: str, loops: list[Run]) -> int:
        # Compressed length: repeating does not raise it, and it needs no word count,
        # which means nothing where words are not written apart.
        rest = _cut(text, loops, whole=True).strip(" .,;:!?¿¡…-♪")
        return len(zlib.compress(rest.encode())) if rest else 0

    if second.strip() and content(second, twos) >= content(first, ones):
        return _cut(second, twos)
    return _cut(first, ones)


_MARK = re.compile(r"[.,;:?!…¿¡。，、？！]")
# The longest stretch without a mark in seven recordings read with a prompt was 20 to 33
# words, and 50 in one.
_BARE_WORDS, _BARE_STRETCH = 12, 35


def is_bare(text: str) -> bool:
    """Whether a window came out as words in a row, without capitals or without marks.

    Without a prompt large-v3 falls into this now and then, for a whole window: in one
    recording it was four words out of ten. The words are right and nobody can read them.
    """
    if len(text.split()) < _BARE_WORDS or text.upper() == text.lower():
        return False
    return text == text.lower() or max(
        len(piece.split()) for piece in _MARK.split(text)) >= _BARE_STRETCH


def dressed(words: str, reading: str) -> str:
    """`words`, with the capitals and the marks that `reading` gives to the same ones.

    No word comes in and none goes out: the second reading has a prompt in front of it,
    and a prompt is what whisper says back when it hears nothing. Where the two disagree
    the first stays as it is, and a sign is part of the word: 50% is not 50, 3,5 is not
    35, -5 is not 5. Only the marks around a word are left out when two are compared.
    """
    from difflib import SequenceMatcher

    def plain(token: str) -> str:
        # What opens comes off the front and what closes off the end, so .5 keeps its
        # point. The apostrophe stays: po' and '90 have one.
        return token.replace("’", "'").lstrip('¿¡"«“([…').rstrip('.,;:?!…"»”)]').lower()

    ours, theirs = words.split(), reading.split()
    blocks = SequenceMatcher(None, [plain(w) for w in ours], [plain(w) for w in theirs],
                             autojunk=False).get_matching_blocks()
    for a, b, size in blocks:
        for i in range(size):
            if plain(ours[a + i]):
                ours[a + i] = theirs[b + i]
    lead = words[:len(words) - len(words.lstrip())]
    return lead + " ".join(ours)


def _windows_model():
    """whisperX's model, with the check for loops that whisperX leaves out.

    Whisper's own transcriber looks at every window it decodes and, when the text is
    too repetitive, decodes it again. whisperX decodes windows in batches and does not
    look, so `compression_ratio_threshold` reaches it and nothing happens. Writing the
    times is where large-v3 falls into loops, so a window that comes out as one is
    decoded once more the other way, words alone: that is the way that leaves things
    out, but it hardly ever loops. `best_reading` picks between the two.

    A window without punctuation is decoded once more too, with a prompt that has some,
    and gives its marks and capitals to the words there are (`dressed`).
    """
    from dataclasses import replace

    from whisperx.asr import WhisperModel

    class WindowsModel(WhisperModel):
        def generate_segment_batched(self, features, tokenizer, options, encoder_output=None):
            out = super().generate_segment_batched(features, tokenizer, options, encoder_output)
            limit = options.compression_ratio_threshold
            if options.without_timestamps or not limit:
                return out
            loops = [i for i, text in enumerate(out["text"]) if is_loop(text, limit)]
            if loops:
                try:
                    again = super().generate_segment_batched(
                        features[loops], tokenizer, replace(options, without_timestamps=True))
                except Exception as exc:
                    # `_run_whisper` starts over for this one. Any other, and there is
                    # a reading in hand: the recording is not lost for a second look.
                    if "FlashAttention" in str(exc):
                        raise
                    print("[scriba] transcription: the second look at a loop failed "
                          f"({exc}); keeping the first")
                    again = {"text": [""] * len(loops),
                             "avg_logprob": [out["avg_logprob"][i] for i in loops]}
                for i, text, score in zip(loops, again["text"], again["avg_logprob"]):
                    chosen = best_reading(out["text"][i], text)
                    if chosen == text:
                        out["avg_logprob"][i] = score
                    out["text"][i] = chosen
                print(f"[scriba] transcription: {len(loops)} "
                      f"{'window' if len(loops) == 1 else 'windows'} came out as a loop "
                      "and went through the decoder again")
            self._dress(out, features, tokenizer, options)
            return out

        def _dress(self, out, features, tokenizer, options) -> None:
            bare = [i for i, text in enumerate(out["text"]) if is_bare(text)]
            prompt = DEFAULT_INITIAL_PROMPTS.get(getattr(tokenizer, "language_code", ""))
            if not bare or options.initial_prompt or not prompt:
                return      # in another language there is no prompt that was measured
            try:
                again = super().generate_segment_batched(
                    features[bare], tokenizer, replace(options, initial_prompt=prompt))
            except Exception as exc:
                if "FlashAttention" in str(exc):
                    raise
                print("[scriba] transcription: the second look at the punctuation failed "
                      f"({exc}); keeping the words as they are")
                return
            for i, text in zip(bare, again["text"]):
                out["text"][i] = dressed(out["text"][i], text)
            print(f"[scriba] transcription: {len(bare)} "
                  f"{'window' if len(bare) == 1 else 'windows'} came out without "
                  "punctuation and took it from a second reading")

    return WindowsModel


def _load_whisper(s, device: str, compute_type: str, language: str | None,
                  threads: int, *, flash: bool):
    """The whisperX pipeline, around a model built here.

    whisperx.load_model builds the model itself, and takes one somebody else built.
    Building it here is what puts the check for loops in (`_windows_model`), and it is
    the only way to FlashAttention: load_model has no argument that reaches ctranslate2,
    and faster-whisper hands the keywords it does not know down to it.
    """
    import whisperx

    extra = {"flash_attention": True} if flash else {}
    model = _windows_model()(s.model, device=device, compute_type=compute_type,
                             cpu_threads=threads, **extra)
    return whisperx.load_model(
        s.model,
        device=device,
        compute_type=compute_type,
        language=language,
        asr_options=build_asr_options(s),
        vad_options={k: recipes.in_force(s, k) for k in ("vad_onset", "vad_offset")},
        threads=threads,
        model=model,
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
    # Here and not in the parent: this is the moment the old words go, and a run that
    # fails before it has replaced nothing.
    if recipes.on_disk(Path(out).parent) != recipes.fingerprint(s):
        earlier.keep_version(Path(out).parent, report)
    _write(t, s, Path(out))


def _write(t: Transcript, s: Settings, out: Path) -> None:
    write_atomic(out, json.dumps(
        {"segments": t.segments, "language": t.language, "word_level": t.word_level,
         "made_with": recipes.sign(s)},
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
        _write(transcribe(Path(item["wav"]), s, progress=False), s, Path(item["out"]))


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
