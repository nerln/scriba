"""A recording cut short by a crash, as the engine is handed it.

The app used to write the length of a recording into the header only at the end, so
a crash left a WAV that says it holds nothing. `prepare_audio` refuses a source of
zero seconds as one that "contains no audio", and the two together would have meant a
recording that is on disk and can never be transcribed. ffprobe takes a size of zero
to mean "to the end of the file" (read on ffprobe 8.1.2), so the engine takes it. This
is here to notice if that ever changes.
"""

import shutil
import struct

import pytest

from scriba import audio


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffprobe")
@pytest.mark.parametrize("said, seconds", [(0, 3.0), (2 * 96_000, 2.0)],
                         ids=["never written", "a second behind"])
def test_an_unfinished_header_still_has_a_length(tmp_path, said, seconds):
    header = (b"RIFF" + struct.pack("<I", 36 + said) + b"WAVE"
              + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 48_000, 96_000, 2, 16)
              + b"data" + struct.pack("<I", said))
    path = tmp_path / "Recording 2026-12-24 10-00-00.wav"
    path.write_bytes(header + b"\x10\x00" * (3 * 48_000))
    info = audio.probe(path)
    assert info.duration == pytest.approx(seconds, abs=0.05)
    assert (info.sample_rate, info.channels) == (48_000, 1)
