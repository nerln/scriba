"""The model that separates the voices, which travels with scriba.

It used to come from Hugging Face, behind an account, a form and a token, and the day the
token expired the voices stopped. The model is CC BY 4.0 and 33 MB, so a copy is in the
package, with its authors and licence in ATTRIBUTION.md beside it.

Imports no model library, so that asking whether the files are sound costs nothing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

# The name it has on Hugging Face, and the one that goes in the fingerprint of every
# separation (jobs.diar_fingerprint). Written any other way, every recording there is
# would have its voices separated again for the same result.
MODEL = "pyannote/speaker-diarization-community-1"

FOLDER = Path(__file__).resolve().parent / "models" / "community-1"

# SHA-256 of what the pipeline loads, which is all there is, from revision
# 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee. Here and not in a file beside the model, where
# whatever damaged one could damage the other.
FILES = {
    "config.yaml": "5ce2bfa9a938dc132cec1172592d65173cbb8f444ea1e4133f10f9391de155be",
    "segmentation/pytorch_model.bin":
        "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    "embedding/pytorch_model.bin":
        "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    "plda/plda.npz": "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
    "plda/xvec_transform.npz":
        "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
}


def problem() -> str | None:
    """Why the copy in the package cannot be used, or None if it can.

    Asked before the files are loaded. pyannote unpickles two of them, and a truncated one
    comes out as a traceback about zip archives, or as voices that are quietly wrong.
    """
    for name, expected in FILES.items():
        try:
            found = hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
        except FileNotFoundError:
            return _sentence("is incomplete", f"{name} is missing")
        except OSError as exc:
            return _sentence("cannot be read", f"{name}: {exc.strerror or exc}")
        if found != expected:
            return _sentence("is damaged", f"{name} is not the file scriba came with")
    return None


def _sentence(what: str, which: str) -> str:
    return (f"The model that separates the voices {what}: {which}, in {FOLDER}. "
            "Install scriba again to put it back.")
