"""Diarization with pyannote, called directly instead of through whisperx.

pyannote computes one embedding per speaker anyway, since that is how it decides who is
who, and hands them back when asked: one centroid per speaker. Those are the vectors
that feed the voice registry in voices.py, and without them name attribution would start
from scratch on every recording.

Keeping them used to be the whole reason for the bypass, because whisperX 3.3.1 had no
way to ask. That stopped being true in 3.8.6, the version pyproject.toml pins as the
floor: `DiarizationPipeline.__call__` takes `return_embeddings=True` and returns the
centroids alongside the segmentation. It discards them only by default.

What still justifies the bypass is that whisperX's wrapper runs against pyannote 4 and
nothing else. It calls `Pipeline.from_pretrained(..., token=...)`, and on pyannote 3.3.2
that keyword is `use_auth_token`, so it raises TypeError before any audio is read. Past
that it reads `output.speaker_diarization`, which only the pyannote 4 dataclass has:
pyannote 3 returns a bare Annotation, or a 2-tuple once you ask for embeddings. `run`
below handles all three shapes, which is what lets a pyannote 3 environment and a
pyannote 4 one sit side by side here and be compared against each other. The wrapper
also reads only the first two fields of pyannote 4's result and drops
`exclusive_speaker_diarization`, with no flag to ask for it back. See `Diarization` for
what that is and why this file keeps it.

Not a reason: choosing the model. `DiarizationPipeline` takes `model_name` and falls
back to community-1 only when it is None, so `_default_model()` could be handed straight
to it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bundled

SAMPLE_RATE = 16_000


def _default_model() -> str:
    """community-1 under pyannote 4, 3.1 under pyannote 3.

    Measured on 6:45 of Spanish, two speakers, both models inside pyannote 4.0.7.
    They agree almost entirely: diarization error rate between the two segmentations
    is 0.047, and both land on the same two speakers when told there are two.

    The reason to prefer community-1 is what happens when nobody tells it. Asked to
    work the speaker count out on its own it finds two, which is right. 3.1 finds
    three, and the third is an artifact: 32 fragments, most under half a second,
    scattered across a stretch where one person is leafing through paperwork. That
    invented speaker is the defect this project keeps running into, and it matters
    because the whole point is that you should not have to know how many people were
    in the room before you can transcribe them.

    Speed is not the reason. Inside pyannote 4, 3.1 takes 211s and community-1 takes
    218s on this file. The jump from 372s came from pyannote 4 itself, running the
    same 3.1 model, not from the new one.
    """
    try:
        import pyannote.audio
        major = int(str(pyannote.audio.__version__).split(".")[0])
    except Exception:
        major = 3
    return bundled.MODEL if major >= 4 else "pyannote/speaker-diarization-3.1"


# A name on Hugging Face or a folder. The one scriba comes with keeps its Hugging Face name
# here, because this is what the fingerprint of a separation is made with; `run` turns it
# into the folder.
DIARIZATION_MODEL = os.environ.get("SCRIBA_DIARIZATION_MODEL") or _default_model()


def needs_token() -> bool:
    """Whether the model in use has to be asked of Hugging Face, which may want a token.

    Not the one scriba comes with, and not one in a folder on this Mac.
    """
    return DIARIZATION_MODEL != bundled.MODEL and not os.path.exists(DIARIZATION_MODEL)


def bundled_problem() -> str | None:
    """What is wrong with the model scriba comes with, when that is the one in use."""
    return bundled.problem() if DIARIZATION_MODEL == bundled.MODEL else None

# The telemetry opt-out lives in scriba/__init__.py, which runs before any import
# path can reach pyannote. Leaving it here as well would read as though this were
# the place that mattered, and it is not: pyannote checks the variable once, at
# import time.


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _merged(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The same time with every second in it once: sorted, and joined where it overlaps."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


@dataclass
class Diarization:
    turns: list[SpeakerTurn]
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)

    # pyannote 4 returns a second segmentation with the overlaps removed, built for
    # lining diarization up against a transcript. Empty on pyannote 3.
    #
    # It is kept and not used. Switching `assign` over to it moves 33 words out of
    # 680 on the reference file. Reading all 33: about fourteen get better, eight get
    # worse, the rest are arguable. It rescues the cases where the regular
    # segmentation drops one speaker's word into the middle of someone else's
    # sentence, and it invents new versions of the same mistake elsewhere.
    #
    # A 2% shuffle with no ground truth to score it against is not an improvement,
    # it is a coin flip. The data is here for whoever annotates a file by hand and
    # can settle it.
    exclusive_turns: list[SpeakerTurn] = field(default_factory=list)

    def speakers(self) -> list[str]:
        return sorted({t.speaker for t in self.turns})

    def speech_time(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for t in self.turns:
            out[t.speaker] = out.get(t.speaker, 0.0) + t.duration
        return out

    def speech_spans(self) -> list[tuple[float, float]]:
        """When somebody is speaking, whoever it is. Two people at once are one stretch.

        `gaps` and the total beside it used to go turn by turn, so a sentence two
        voices talked over and nobody transcribed was missing twice, out of a total
        that counted it twice as well.
        """
        return _merged([(t.start, t.end) for t in self.turns])

    def gaps(self, segments: list[dict], *, min_gap: float = 2.0) -> list[tuple[float, float]]:
        """Stretches the diarizer calls speech and the transcript leaves empty.

        The two engines look at the same audio and disagree about where the speech
        is. Whichever one writes the words has a gate in front of it deciding what
        is worth decoding, and when that gate is wrong nothing says so: the
        document simply does not contain what was said and reads perfectly well
        without it.

        `min_gap` is what makes the number mean anything. Every gap counts as
        missing speech at first sight, and on a real 405 s conversation that came
        to 81.8 s, a quarter of everything said. It was not: 212 of those gaps had
        a median length of 0.14 s and were breath and pauses inside a turn, which
        pyannote includes in its turns and no transcript ever writes down. What
        was left above two seconds came to 21.6 s in seven gaps, and four of the
        five longest, played back and read by a second engine, did contain speech,
        one of them a whole sentence with a figure in it. So: two seconds, and the
        gaps come back so a person can go and listen.
        """
        # A window whisper left empty comes back from the aligner as a segment with no
        # text and its whole span, and used to pass for thirty seconds of transcript.
        covered = _merged([(float(x["start"]), float(x["end"])) for x in segments
                           if (x.get("text") or "").strip()
                           and x.get("start") is not None and x.get("end") is not None])

        out: list[tuple[float, float]] = []
        for start, end in self.speech_spans():
            cursor = start
            for a, b in covered:
                if b <= start or a >= end:
                    continue
                if a > cursor:
                    out.append((cursor, min(a, end)))
                cursor = max(cursor, b)
                if cursor >= end:
                    break
            if cursor < end:
                out.append((cursor, end))
        return [(a, b) for a, b in out if b - a >= min_gap]

    def untranscribed(self, segments: list[dict], *, min_gap: float = 2.0) -> tuple[float, float]:
        """Seconds of speech the transcript never covered, and the total speech."""
        return (sum(b - a for a, b in self.gaps(segments, min_gap=min_gap)),
                sum(b - a for a, b in self.speech_spans()))

    def longest_turns(self, speaker: str, n: int = 3) -> list[SpeakerTurn]:
        turns = [t for t in self.turns if t.speaker == speaker]
        return sorted(turns, key=lambda t: t.duration, reverse=True)[:n]


class TokenRefused(RuntimeError):
    """There is a token and Hugging Face does not give the model for it.

    Said apart from the other failures because it says nothing about the recording: the
    words can be written without the voices, as they are with no token.
    """


def _refused(exc: Exception) -> bool:
    return bool(re.search(r"\b40[13]\b|Invalid user token", str(exc)))


def _explain_download_failure(exc: Exception, token: str | None) -> str:
    """One sentence about why the diarization model could not be fetched."""
    text = str(exc)
    first = (text.strip().splitlines() or [type(exc).__name__])[0]
    if not needs_token():       # it is on this Mac: a token has nothing to do with it
        return f"Could not load the model that separates the voices: {first[:200]}"
    where = ("Set a new one with `scriba token hf_...`; it is created at "
             "huggingface.co/settings/tokens.")
    if token is None:
        return ("No Hugging Face token is set, and the diarization model is gated "
                "behind one. " + where)
    if "401" in text or "Invalid user token" in text:
        return ("Hugging Face rejected the token in the Keychain: it is no longer "
                "valid, which is what happens when a token is revoked or regenerated "
                "on the website. " + where)
    if "403" in text:
        return (f"The token is valid but this account has not accepted the "
                f"conditions of {DIARIZATION_MODEL}. Open https://hf.co/{DIARIZATION_MODEL} "
                "with the account the token belongs to, accept them, and try again.")
    if "No such file or directory" in text or "Name or service not known" in text \
            or "Max retries" in text:
        return ("The diarization model is not on this Mac and could not be "
                "downloaded: " + first[:160])
    return f"Could not load the diarization model: {first[:200]}"


def run(
    wav: Path,
    *,
    hf_token: str | None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    device: str = "auto",
) -> Diarization:
    import torch
    import torchaudio
    from pyannote.audio import Pipeline

    device = _pick_device(device)

    if problem := bundled_problem():
        raise RuntimeError(problem)
    # From a folder pyannote reads everything there, with no request to anybody. A token
    # that is there for another model has no business in this one.
    source = str(bundled.FOLDER) if DIARIZATION_MODEL == bundled.MODEL else DIARIZATION_MODEL
    if not needs_token():
        hf_token = None

    # The keyword changed name between pyannote 3 and 4. Try the current one, fall
    # back to the old one, so the same code runs against either installed version.
    try:
        try:
            pipeline = Pipeline.from_pretrained(source, token=hf_token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(source, use_auth_token=hf_token)
    except Exception as exc:
        # pyannote answers a rejected token with "Please log in", and a person
        # who has a token in the Keychain reads that as scriba having lost it.
        # The Hub distinguishes the two cases and so should this: 401 is a token
        # the Hub does not recognise, revoked or regenerated; 403 is a token it
        # knows whose owner never accepted the model's conditions.
        kind = TokenRefused if hf_token and _refused(exc) else RuntimeError
        raise kind(_explain_download_failure(exc, hf_token)) from exc

    if pipeline is None:
        raise TokenRefused(
            f"pyannote did not return the '{DIARIZATION_MODEL}' pipeline. "
            "It is almost always the gating: accept the terms at "
            f"https://hf.co/{DIARIZATION_MODEL} and at "
            "https://hf.co/pyannote/segmentation-3.0 with the same account as the token."
        )
    pipeline.to(torch.device(device))

    # Loading into memory instead of passing the path keeps pyannote from decoding the
    # file a second time, and guarantees that ASR and diarization see exactly the same
    # audio. Once the two decodes diverge, the timestamps stop lining up.
    waveform, sr = torchaudio.load(str(wav))
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        sr = SAMPLE_RATE
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    audio = {"waveform": waveform, "sample_rate": sr}
    kwargs = {"min_speakers": min_speakers, "max_speakers": max_speakers}

    if _returns_dataclass(pipeline):
        result = pipeline(audio, **kwargs)
    else:
        # pyannote 3 hands the embeddings back only when asked, and hands them back
        # as the second half of a tuple.
        result = pipeline(audio, return_embeddings=True, **kwargs)

    annotation, centroids, exclusive = _unpack(result)

    turns = _to_turns(annotation)
    exclusive_turns = _to_turns(exclusive) if exclusive is not None else []

    embeddings: dict[str, np.ndarray] = {}
    if centroids is not None:
        for label, vec in zip(annotation.labels(), np.asarray(centroids)):
            # pyannote fills in a zero vector for any speaker it has no real centroid
            # for. That happens when the speaker count asked for is above the number
            # of clusters it found. A zero vector is not a voice print: drop it, or it
            # lands in the voice registry and from there poisons every future match.
            if np.all(np.isfinite(vec)) and float(np.linalg.norm(vec)) > 1e-6:
                embeddings[str(label)] = np.asarray(vec, dtype=np.float32)

    return Diarization(turns=turns, embeddings=embeddings,
                       exclusive_turns=exclusive_turns)


def _pick_device(requested: str) -> str:
    """Resolve "auto" into a real device, and refuse to fail quietly.

    Asking for Metal on a machine without it used to be an error thrown from deep
    inside torch. Here it falls back to the CPU and says so, because a diarization
    that runs slowly is a nuisance and one that does not run at all costs the whole
    job.
    """
    if requested not in ("auto", "mps"):
        return requested
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    if requested == "mps":
        print("[scriba] Metal was asked for and this machine has none. Using the CPU.")
    return "cpu"


def _returns_dataclass(pipeline) -> bool:
    """Does this pyannote return a DiarizeOutput, or the old Annotation and tuple?

    Asked of the object rather than of a version string. A version check would go
    stale at the next release; this goes stale only if pyannote renames the field,
    at which point the unpacking below has to change anyway.
    """
    import pyannote.audio
    return int(str(pyannote.audio.__version__).split(".")[0]) >= 4


def _unpack(result):
    """Flatten every shape pyannote has returned into (annotation, centroids, exclusive).

    Three shapes exist in the wild. pyannote 4 returns a DiarizeOutput dataclass.
    pyannote 3 with return_embeddings returns a two-tuple. pyannote 3 without it
    returns a bare Annotation. Handling all three keeps one code path working against
    whichever version is installed, which matters because the two live in separate
    conda environments here.
    """
    ann = getattr(result, "speaker_diarization", None)
    if ann is not None:
        return (ann,
                getattr(result, "speaker_embeddings", None),
                getattr(result, "exclusive_speaker_diarization", None))
    if isinstance(result, tuple):
        annotation, centroids = result
        return annotation, centroids, None
    return result, None, None


def _to_turns(annotation) -> list[SpeakerTurn]:
    turns = [
        SpeakerTurn(start=float(seg.start), end=float(seg.end), speaker=str(label))
        for seg, _, label in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t.start)
    return turns


# --------------------------------------------------------------------------- #
# Assigning speakers to words
# --------------------------------------------------------------------------- #

class _Voices:
    """How long each voice is heard between two moments, by the diarizer's turns."""

    def __init__(self, turns: list[SpeakerTurn]):
        self._starts = np.array([t.start for t in turns])
        self._ends = np.array([t.end for t in turns])
        self._labels = [t.speaker for t in turns]

    def heard(self, a: float, b: float) -> dict[str, float]:
        inter = np.minimum(self._ends, b) - np.maximum(self._starts, a)
        out: dict[str, float] = {}
        for i in np.nonzero(inter > 0)[0]:
            out[self._labels[i]] = out.get(self._labels[i], 0.0) + float(inter[i])
        return out

    def best(self, a: float, b: float) -> tuple[str | None, float]:
        totals = self.heard(a, b)
        if not totals:
            return None, 0.0
        label = max(totals, key=totals.get)
        return label, totals[label] / max(b - a, 1e-6)

    def share(self, label: str | None, a: float, b: float) -> float:
        return self.heard(a, b).get(label, 0.0) / max(b - a, 1e-6)


def assign(segments: list[dict], dia: Diarization, *, word_level: bool = True) -> list[dict]:
    """Attach a speaker to every word and to every segment.

    Compared to `whisperx.assign_word_speakers`: here a word that overlaps no turn is
    not handed to the "nearest" turn in absolute terms, which can be very far away.
    It inherits from the previous word when that word ended within half a second,
    and otherwise falls back to whoever owns the segment it sits in. Orphan words
    are the main reason diarized transcripts end up with one-word turns attributed
    to the wrong person.
    """
    if not dia.turns:
        return segments
    voices = _Voices(dia.turns)

    for seg in segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", s_start))
        label, conf = voices.best(s_start, s_end)
        seg["speaker"] = label
        seg["speaker_confidence"] = round(conf, 3)

        if word_level and seg.get("words"):
            last_label: str | None = None
            last_end: float | None = None
            for w in seg["words"]:
                if "start" not in w or "end" not in w:
                    # Words with no timestamp: happens with numbers and symbols the
                    # aligner cannot map. They inherit from the context.
                    w["speaker"] = last_label or label
                    continue
                wl, _ = voices.best(float(w["start"]), float(w["end"]))
                if wl is None:
                    gap = float(w["start"]) - last_end if last_end is not None else 99.0
                    wl = last_label if (last_label and gap <= 0.5) else label
                w["speaker"] = wl
                last_label, last_end = wl, float(w["end"])

    return segments


# --------------------------------------------------------------------------- #
# One line, one person
# --------------------------------------------------------------------------- #

# A segment is a stretch of audio, and a question and its answer often share one.
# `split` cuts it where the voice changes, and these numbers say what a change has to
# earn. The first three are seconds of speech given to the wrong person: a change is
# made where it saves more of them than it costs.
#
# It is cheap where a sentence ends, so a real "Sí." gets its line. Inside a sentence it
# takes about three seconds, because two people rarely share one. With a comma at half a
# second, 45 cuts read by hand said so: most of those after a full stop were right, and
# nearly all of those at a comma or a hesitation were pyannote's edge arriving late. The
# same prices move such an edge to the end of the sentence, and give back the single
# words an overlap flips.
CHANGE_AFTER_SENTENCE = 0.1
CHANGE_AT_PAUSE = 2.5
CHANGE_ANYWHERE = 3.5
# Silence between two words that counts as a pause.
PAUSE = 0.5
# What one word can weigh. The aligner gives a "no" a few hundredths of a second, and
# stretches a word over the silence after it.
WORD_AT_LEAST = 0.25
WORD_AT_MOST = 0.6
# A word counts against a voice only when another one covers this much more of it.
# Where both are talking the word says nothing about who said it.
CLEARLY = 0.5

_SENTENCE_END = tuple(".?!…。？！؟۔।")
_SOFT_BREAK = tuple(",;:、，；：،؛")
_CLOSING = " \t\n\"'»”’)]」』）"


def attribute(segments: list[dict], dia: Diarization, *, word_level: bool = True) -> list[dict]:
    """Who said what: `assign`, then one segment for each person in it.

    The one door for every caller, so that the turns, the subtitles and the words the
    app plays all come from the same segments and name the same person.
    """
    return split(assign(segments, dia, word_level=word_level), dia, word_level=word_level)


def split(segments: list[dict], dia: Diarization, *, word_level: bool = True) -> list[dict]:
    """Cut every segment where the person speaking changes. Text and order stay as they are.

    `assign` names every word, and a segment still went whole to whoever held most of
    it, so "¿Vienes? Sí." was one line under one name. The words of a segment come out
    with the name of their line: a word an overlap handed to somebody else goes back
    to the sentence it belongs to.

    Without times on the words there is nothing to cut by, and nothing is touched.
    """
    if not word_level or not dia.turns:
        return segments
    voices = _Voices(dia.turns)
    out: list[dict] = []
    for i, seg in enumerate(segments):
        # Whoever reads the pieces sorts them by when they start. One that starts
        # after the next segment does would land behind it, and the words with it.
        following = float(segments[i + 1].get("start", 0.0)) if i + 1 < len(segments) else None
        if following is not None and following < float(seg.get("start", 0.0)):
            following = None
        out.extend(_split_segment(seg, voices, following))
    return out


def _split_segment(seg: dict, voices: _Voices, following: float | None = None) -> list[dict]:
    words = seg.get("words") or []
    if not words:
        return [seg]
    text, who = seg.get("text") or "", seg.get("speaker")
    at = _places(text, words)
    # A segment whose text and words do not match is left whole: cut by guesswork, a
    # word would be lost or written twice.
    said = _who_said(text, at, words, voices, who) if at else [who] * len(words)

    edges = [0] + [i for i in range(1, len(words)) if said[i] != said[i - 1]] + [len(words)]
    if len(edges) == 2:
        return [{**seg, "words": [{**w, "speaker": who} for w in words]}]

    pieces: list[dict] = []
    clock = float(seg.get("start", 0.0))
    for i, j in zip(edges, edges[1:]):
        first, last = i == 0, j == len(words)
        starts = [float(w["start"]) for w in words[i:j] if "start" in w]
        ends = [float(w["end"]) for w in words[i:j] if "end" in w]
        start = clock if first or not starts else max(clock, starts[0])
        if following is not None:
            start = min(start, following)
        end = float(seg.get("end", start)) if last else (ends[-1] if ends else start)
        end = max(start, end)
        pieces.append({
            **seg,
            "start": start, "end": end,
            "text": text[0 if first else at[i]:len(text) if last else at[j]],
            "speaker": said[i],
            "speaker_confidence": round(voices.share(said[i], start, end), 3),
            "words": [{**w, "speaker": said[i]} for w in words[i:j]],
        })
        clock = end
    return pieces


def _places(text: str, words: list[dict]) -> list[int] | None:
    """Where each word begins in the text, or None when the two do not match.

    The text is cut at these places instead of being put together again from the
    words, which would write spaces into Japanese and lose the ones that were there.
    """
    places: list[int] = []
    cursor = 0
    for w in words:
        word = (w.get("word") or "").strip()
        i = text.find(word, cursor)
        if i < 0 or any(ch.isalnum() for ch in text[cursor:i]):
            return None
        places.append(i)
        cursor = i + len(word)
    return places


def _who_said(text: str, at: list[int], words: list[dict], voices: _Voices,
              who: str | None) -> list[str | None]:
    """One name per word, changing only where a change earns its price.

    The cheapest path through the words: a voice pays for the words that are clearly
    somebody else's, and a change of voice pays for the place it is made in.
    """
    spaced = any(text[i - 1].isspace() for i in at[1:] if i)
    against = [_against(w, voices, spaced) for w in words]
    heard = {label for prices in against for label in prices if label is not None}
    labels = [who] + sorted(heard - {who})
    if len(labels) == 1:
        return [who] * len(words)

    def price(i: int, label: str | None) -> float:
        return against[i].get(label, against[i].get(None, 0.0))

    # (cost, changes). Of two paths that cost the same the one with fewer changes
    # wins, then the one that stays longer with whoever was already speaking.
    best = {label: (price(0, label), 0) for label in labels}
    came_from: list[dict] = []
    for i in range(1, len(words)):
        change = _change_price(text, at[i], words, i)
        now, back = {}, {}
        for label in labels:
            cost, changes, _, prev = min(
                (round(best[p][0] + (change if p != label else 0.0), 6),
                 best[p][1] + (p != label), p == label, n)
                for n, p in enumerate(labels))
            now[label] = (round(cost + price(i, label), 6), changes)
            back[label] = labels[prev]
        best = now
        came_from.append(back)

    path = [min(labels, key=lambda p: (*best[p], labels.index(p)))]
    for back in reversed(came_from):
        path.append(back[path[-1]])
    return path[::-1]


def _against(word: dict, voices: _Voices, spaced: bool) -> dict[str | None, float]:
    """What it costs each voice to be given this word. None stands for any voice not heard.

    Empty when the word says nothing: it has no time, or nobody was heard there.
    """
    if "start" not in word or "end" not in word:
        return {}
    a, b = float(word["start"]), float(word["end"])
    heard = {label: min(1.0, seconds / max(b - a, 1e-6))
             for label, seconds in voices.heard(a, b).items()}
    if not heard:
        return {}
    # A language written without spaces comes one character per "word", and a floor
    # meant for a short word would count every character as one.
    weight = min(max(b - a, WORD_AT_LEAST if spaced else 0.0), WORD_AT_MOST)
    top = max(heard.values())
    return {label: weight * (top - share) if top - share >= CLEARLY else 0.0
            for label, share in [*heard.items(), (None, 0.0)]}


def _change_price(text: str, at: int, words: list[dict], i: int) -> float:
    """What a change of voice costs before word `i`, which begins at `at` in the text."""
    before, after = text[:at].rstrip(_CLOSING), text[at:at + 1]
    if before.endswith(("…", "...")):
        # Whisper writes the dots for a hesitation as well as for a sentence left
        # hanging. What follows tells them apart.
        return CHANGE_AT_PAUSE if after.islower() else CHANGE_AFTER_SENTENCE
    if before.endswith(_SENTENCE_END):
        return CHANGE_AFTER_SENTENCE
    if before.endswith(_SOFT_BREAK) or after in ("¿", "¡"):
        return CHANGE_AT_PAUSE
    if "end" in words[i - 1] and "start" in words[i] and \
            float(words[i]["start"]) - float(words[i - 1]["end"]) >= PAUSE:
        return CHANGE_AT_PAUSE
    return CHANGE_ANYWHERE


def word_track(segments: list[dict]) -> list[list]:
    """Every word with its time and its speaker: `[start, end, word, speaker]`.

    What the app needs to light up the word being played and to jump to a word
    that is clicked. The documents keep turns, which are too coarse for that, and
    the transcript keeps words without the speakers `attribute` gave them. A word the
    aligner could not place (a number, a symbol) takes the moment the previous one
    ended, so the track stays in order and the word is still there to click.
    """
    track: list[list] = []
    for seg in sorted(segments, key=lambda s: float(s.get("start", 0.0))):
        words = seg.get("words") or []
        seg_speaker = seg.get("speaker")
        last_end = float(seg.get("start", 0.0))
        if not words:
            text = (seg.get("text") or "").strip()
            if text:
                track.append([round(float(seg.get("start", 0.0)), 2),
                              round(float(seg.get("end", 0.0)), 2), text, seg_speaker])
            continue
        for w in words:
            text = (w.get("word") or "").strip()
            if not text:
                continue
            start = float(w["start"]) if "start" in w else last_end
            end = float(w["end"]) if "end" in w else start
            track.append([round(start, 2), round(end, 2), text,
                          w.get("speaker") or seg_speaker])
            last_end = end
    return track


# Somebody talking for ten minutes left one time to go back to. A run of speech is cut
# into lines of about this long, at the end of a sentence.
LINE_SECONDS = 90.0


def to_turns(segments: list[dict], *, max_gap: float = 2.0,
             line: float = LINE_SECONDS) -> list[dict]:
    """Recompose the segments into actual conversation turns.

    whisper cuts every ~30 s regardless of who is talking, so its "segments" are not
    turns. Here consecutive segments from the same speaker separated by less than
    `max_gap` seconds are merged: that is what makes the transcript readable by a
    human (and by an LLM) instead of a list of fragments. A turn much longer than
    `line` seconds comes back as several, all under the same name.
    """
    runs: list[list[dict]] = []
    # Sorted first, the way _to_turns already does it. Segments arrive in order
    # from the aligner today, and a caller that hands them over shuffled used to
    # get back a turn whose end came before its start, which every downstream
    # timestamp then inherits.
    for seg in sorted(segments, key=lambda x: float(x.get("start", 0.0))):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        before = runs[-1][-1] if runs else None
        goes_on = (before is not None and before["speaker"] == seg.get("speaker")
                   and start - before["end"] <= max_gap)
        part = {
            "speaker": seg.get("speaker"),
            "start": start,
            "end": float(seg.get("end", before["end"] if goes_on else 0.0)),
            "text": text,
            "confidence": float(seg.get("speaker_confidence", 1.0)),
        }
        if goes_on:
            runs[-1].append(part)
        else:
            runs.append([part])

    return [{
        "speaker": parts[0]["speaker"],
        "start": parts[0]["start"],
        "end": parts[-1]["end"],
        "text": " ".join(p["text"] for p in parts),
        # The weakest segment sets the confidence for the merged turn. Averaging
        # would let one solid minute bury the doubtful sentence inside it, and the
        # doubtful sentence is the whole reason for carrying the number.
        "confidence": min(p["confidence"] for p in parts),
    } for run in runs for parts in _lines(run, line)]


def _lines(run: list[dict], line: float) -> list[list[dict]]:
    """One person's run of speech, in lines of about `line` seconds each.

    Shared out evenly, so that a hundred seconds stay one line instead of becoming a
    long one and a crumb. Each cut goes to the nearest end of a sentence. Whisper
    sometimes writes minutes with no full stop in them, and there the edge of a
    segment is better than nothing to go back to.
    """
    begin, seconds = run[0]["start"], run[-1]["end"] - run[0]["start"]
    count = round(seconds / line)
    cuts = [0]
    for n in range(1, count):
        aim = begin + seconds * n / count
        near = [i for i in range(cuts[-1] + 1, len(run))
                if abs(run[i]["start"] - aim) <= line / 2]
        ended = [i for i in near
                 if run[i - 1]["text"].rstrip(_CLOSING).endswith(_SENTENCE_END)]
        if near:
            cuts.append(min(ended or near, key=lambda i: abs(run[i]["start"] - aim)))
    return [run[a:b] for a, b in zip(cuts, [*cuts[1:], len(run)])]
