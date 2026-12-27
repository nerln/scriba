"""How a transcript was made, so that a later version of scriba can tell.

The words depend on the settings and on what scriba does with them, and both end up
in one fingerprint. When scriba changes how it decodes, every fingerprint on disk
stops matching at once, and nothing in a hash says whether the person changed a
setting or scriba changed under them. Those two ask for different things: a changed
setting is somebody asking for other words, a new version is not.

So each way scriba has decoded is a row of RECIPES. A transcript made with today's
settings by an older row is still a good transcript of the recording: `made_by` finds
the row, and the pipeline decides whether it will do.

When the decoding changes again: give the row in use the day it was replaced, and
add one under it with a mark of its own, `{"recipe": "its name"}` if no setting
chooses it. When the default of a setting changes, write what it was before in every
row above, under `defaults`. Never touch the marks of a row that has been used, because
the fingerprints on disk were made with them. A new setting goes into the hash only
when it is not at its default, for the same reason.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .jobs import read_state

# The settings that decide the words, whatever the recipe. asr_flash and the marks of
# the recipe are added in `_payload`, which says when.
DECIDE = ("model", "compute_type",
          # Where it ran belongs here. float16 on the GPU and int8 on the CPU do not
          # produce the same numbers, and a cache that ignores that hands back the
          # other one while reporting the one you asked for.
          "asr_device",
          "beam_size", "align", "vad_onset", "vad_offset", "initial_prompt", "hotwords",
          "temperature_fallback", "condition_on_previous_text",
          # The last of these three decides which windows are decoded twice
          # (asr.is_loop). The other two are handed to whisperX, whose batched decoder
          # does not read them today. They are all here so that changing one never
          # prints "reusing the cache" over a transcript it would change.
          "no_speech_threshold", "log_prob_threshold", "compression_ratio_threshold")

# What the hash did not hold yet when some of the transcripts on disk were made. Not
# another recipe: the words were made the same way, and the hash said less about it.
_THRESHOLDS = ("no_speech_threshold", "log_prob_threshold", "compression_ratio_threshold")
_SHORTER_HASHES = (("backend",), ("backend", "asr_device"),
                   ("backend", "asr_device", *_THRESHOLDS))


@dataclass(frozen=True)
class Recipe:
    name: str
    backend: str
    # The settings that choose this one among the recipes of the same engine.
    chosen_by: dict[str, Any] = field(default_factory=dict)
    # What it adds to the hash.
    marks: dict[str, Any] = field(default_factory=dict)
    # What a setting nobody had touched stood at then, where it is something else now.
    defaults: dict[str, Any] = field(default_factory=dict)
    # The day another took its place, as a person reads it. Empty for one in use.
    replaced: str = ""


# The thresholds of the detector until 25 December 2026.
_DETECTOR_THEN = {"vad_onset": 0.5, "vad_offset": 0.363}

# Oldest first within an engine.
RECIPES = (
    Recipe("whisper, words alone after a prompt", "whisperx",
           chosen_by={"asr_timestamps": False}, replaced="24 December 2026",
           defaults=_DETECTOR_THEN),
    Recipe("whisper, words with their times", "whisperx",
           chosen_by={"asr_timestamps": True}, marks={"asr_timestamps": True}),
    # Its transcripts used to carry whisper's fingerprint, so switching engine and
    # running again gave back the words of the other one. The detector is not in this
    # engine, and its thresholds are in the hash all the same: they stay what they were,
    # or a default that means nothing here would have every transcript made again.
    Recipe("apple", "apple", marks={"backend": "apple"}, defaults=_DETECTOR_THEN),
)


def in_use(settings: Any) -> Recipe:
    """The recipe these settings are transcribed with today."""
    for recipe in reversed(RECIPES):
        if recipe.backend == settings.backend and all(
                getattr(settings, k) == v for k, v in recipe.chosen_by.items()):
            return recipe
    raise ValueError(f"no recipe for backend={settings.backend!r}")


def _with(recipe: Recipe, settings: Any, name: str) -> Any:
    """A setting as this recipe reads it.

    Somebody who left it alone changed nothing when its default did.
    """
    value = getattr(settings, name)
    untouched = value == Settings.__dataclass_fields__[name].default
    return recipe.defaults.get(name, value) if untouched else value


def in_force(settings: Any, name: str) -> Any:
    """A setting as the transcriber has to use it.

    Asking for an older way (`asr_timestamps = false`) gives all of it, with what its
    settings stood at then. The fingerprint says so, and the words have to agree with it.
    """
    return _with(in_use(settings), settings, name)


def _payload(settings: Any, recipe: Recipe, language: str | None) -> dict[str, Any]:
    payload = {k: _with(recipe, settings, k) for k in DECIDE}
    payload["hotwords"] = sorted(settings.hotwords)
    payload["language"] = language or settings.language
    # FlashAttention moves a few words per recording, the way a newer build of
    # ctranslate2 does, and a build is not in here either. On "auto" it is left out, so
    # that installing a build that has it does not redo every recording. Somebody who
    # writes on or off wants to see the difference, and "reusing the cache" would show
    # them the same transcript twice.
    if getattr(settings, "asr_flash", "auto") != "auto":
        payload["asr_flash"] = settings.asr_flash
    return {**payload, **recipe.marks}


def _hash(payload: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def fingerprint(settings: Any, language: str | None = None) -> str:
    """What a transcript made now with these settings is filed under."""
    return _hash(_payload(settings, in_use(settings), language))


def sign(settings: Any) -> dict[str, Any]:
    """What the process that transcribed writes beside the words, about itself.

    The process that asked cannot say it. A `scriba watch` left running across an
    update starts a child with the new code and still holds the old fingerprint, and
    it filed the new words under that one.
    """
    recipe = in_use(settings)
    return {"recipe": recipe.name, "fingerprint": fingerprint(settings),
            "settings": {**_payload(settings, recipe, None), "backend": settings.backend}}


def signature(transcript: dict[str, Any]) -> str | None:
    """The fingerprint a transcript carries, or None for one made before they did."""
    signed = transcript.get("made_with")
    return signed.get("fingerprint") if isinstance(signed, dict) else None


def on_disk(job_dir: Path) -> str | None:
    """The fingerprint of the transcript in a job folder, from it or from the state."""
    try:
        signed = signature(json.loads((job_dir / "transcript.json").read_text()))
    except (OSError, ValueError, AttributeError):
        signed = None
    return signed or read_state(job_dir).get("asr_fingerprint")


def made_by(transcript: dict[str, Any], filed: str | None, settings: Any,
            language: str | None = None) -> Recipe | None:
    """Which recipe made this transcript with these settings; None when they differ.

    `filed` is the fingerprint in the job's state, believed only when the transcript
    has none of its own.
    """
    today = in_use(settings)
    signed = signature(transcript)
    if signed is None and _engine_by_the_words(transcript) != today.backend:
        return None
    known = [r for r in RECIPES if r.backend == today.backend]
    if not (signed or filed):
        # From before there were fingerprints at all. The language is the one thing it
        # still says about itself, and the one that must not be mixed.
        same = transcript.get("language") == (language or settings.language)
        return known[0] if same and known[0] is not today else None
    for recipe in reversed(known[:known.index(today) + 1]):
        payload = _payload(settings, recipe, language)
        if (signed or filed) == _hash(payload):
            return recipe
        # Only the recipes from before the transcripts were signed have shorter ones.
        if signed is None and any(
                filed == _hash({k: v for k, v in payload.items() if k not in missing})
                for missing in _SHORTER_HASHES):
            return recipe
    return None


def _engine_by_the_words(transcript: dict[str, Any]) -> str:
    """Which engine wrote an unsigned transcript, since its fingerprint does not say.

    Apple's gives a confidence with each segment and whisper does not. The aligner can
    lose all of them, and then this answers whisper: Apple's transcript is made again,
    which takes seconds.
    """
    return "apple" if any("confidence" in s for s in transcript.get("segments") or []) \
        else "whisperx"
