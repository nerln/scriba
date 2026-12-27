"""Audio preparation: whatever goes in, a clean 16 kHz mono WAV comes out.

Why it matters: whisper and pyannote both work at 16 kHz mono. Leave the conversion
to the library every time and you pay for decoding twice, with nowhere to normalize
the level. On voice memos recorded from across the room, that level gap is what hurts
diarization the most.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SAMPLE_RATE = 16_000

# .qta is what Voice Memos saves now: a QuickTime audio file (see layers).
AUDIO_EXTS = {
    ".wav", ".mp3", ".m4a", ".qta", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif",
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm",
    # The app queues whatever macOS calls audio or video, and these were queued and then
    # refused. ffmpeg reads them: phones and dictaphones write the first four.
    ".caf", ".amr", ".3gp", ".3g2", ".m4b", ".aifc", ".mpg", ".mpeg",
}


class FFmpegMissing(RuntimeError):
    pass


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FFmpegMissing("ffmpeg not found in PATH (brew install ffmpeg)")
    return exe


def _ffprobe() -> str | None:
    return shutil.which("ffprobe")


@dataclass
class AudioInfo:
    path: Path
    duration: float
    sample_rate: int
    channels: int
    codec: str
    # Voice Memos writes these into the container. They survive copying, which the
    # file's own timestamps do not: exporting a memo sets its modification time to
    # the moment of the copy, so a conversation from last week gets today's date.
    created: str = ""      # creation_time, ISO 8601
    memo_uuid: str = ""    # identifies the recording across renames and re-encodes
    device: str = ""       # the encoder tag names the phone or watch that recorded it


def _number(value, default: float) -> float:
    """ffprobe writes the string "N/A" where a value is missing.

    Raw ADTS and some streamed captures carry no duration at all, and a bare
    float() on that raised exactly the unreadable cast error the friendly
    messages in this module were written to replace.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# APFS marks a file whose contents a sync service has taken away. The name stays
# in the folder, the size is still reported, and a read either brings the bytes
# back or fails. Python's stat module has no name for the bit, so here it is.
SF_DATALESS = 0x40000000


def placeholder(path: Path) -> str | None:
    """Why this file's contents are not on this Mac, or None if they are.

    The name of a recording sitting in a folder is not the recording. iCloud, and
    any application that keeps this Mac's copy small, leave the name and take
    the bytes, and a copy made from that leaves a few kilobytes of header with
    nothing after them. ffprobe then says "moov atom not found", which is true
    and tells nobody what happened. Measured on one library: 103 recordings of
    176 were this, and 8 more were the header-only copies.

    Nothing here knows which application owns the file. The checks are the
    filesystem's flag, a size with no blocks behind it, and a container too
    small to hold a second of audio.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    if getattr(st, "st_flags", 0) & SF_DATALESS:
        return (f"{path.name} is a placeholder: its contents are held by a cloud "
                "service and are not on this Mac. Open it in the application it "
                "belongs to so it is downloaded, then try again.")
    if st.st_size > 0 and getattr(st, "st_blocks", 1) == 0:
        return (f"{path.name} reports a size and holds no data: a cloud service has "
                "its contents. Open it in the application it belongs to, then try again.")
    if 0 < st.st_size < 64 * 1024:
        # A real recording of any length is bigger than this. What fits in
        # sixty-four kilobytes is the header of a file whose body never arrived.
        return (f"{path.name} is {st.st_size // 1024} KB, which is a header with no "
                "audio behind it: the copy was made before the recording had been "
                "downloaded to this Mac. Download it where it lives and copy it again.")
    return None


def is_digital_silence(wav: Path) -> bool:
    """Whether every sample of a PCM WAV is zero.

    Not a quiet room, which always has some noise: zero, the value a recorder
    writes when nothing reaches it. A Mac app that has the microphone permission
    but was built without the audio-input entitlement records exactly this, and
    two of the recordings made in Scriba in August were it. The rest of the
    pipeline took them for conversations: the language guess answered English
    and Nynorsk, each with the warning an unsure but real file gets, and the
    documents came out with nothing in them.

    The first block with a non-zero byte ends the read, so a real recording
    costs one block. Only a silent file is read to the end. A file this cannot
    read as PCM WAV is not called silence: that is for the stages that read it
    to say.
    """
    try:
        with wave.open(str(wav), "rb") as w:
            while block := w.readframes(1 << 16):
                if block.strip(b"\0"):
                    return False
    except (wave.Error, EOFError):
        return False
    return True


def probe(path: Path) -> AudioInfo:
    probe_exe = _ffprobe()
    if not probe_exe:
        return AudioInfo(path, 0.0, 0, 0, "?")
    out = subprocess.run(
        [probe_exe, "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        # Say the human thing first, when there is one. A placeholder or a
        # header-only copy is the common case behind an unreadable recording, and
        # "moov atom not found" is true of it without being any use.
        why = placeholder(path)
        if why:
            raise RuntimeError(why)
        # Otherwise: an empty file, a .m4a that is really something else. ffprobe
        # knows what is wrong and says so on stderr, and that sentence is more
        # useful than the CalledProcessError that used to surface.
        detail = (out.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"cannot read {path.name} as audio: "
            f"{detail[-1] if detail else 'ffprobe gave no reason'}"
        )
    data = json.loads(out.stdout)
    fmt = data.get("format", {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return AudioInfo(
        path=path,
        duration=_number(fmt.get("duration"), 0.0),
        sample_rate=int(_number(stream.get("sample_rate"), 0)),
        channels=int(stream.get("channels", 0) or 0),
        codec=str(stream.get("codec_name", "?")),
        created=str(tags.get("creation_time", "")),
        memo_uuid=str(tags.get("voice_memo_uuid", "")),
        device=_recorder(str(tags.get("encoder", ""))),
    )


def _recorder(encoder: str) -> str:
    """The encoder tag, when it names a recording device rather than a converter.

    Voice Memos writes something like "com.apple.VoiceMemos (iPhone Version 18.2)",
    which is worth carrying into the document. Anything transcoded through ffmpeg
    carries "Lavf62.3.100" instead, which describes the last tool that touched the
    file and says nothing about where the conversation happened.
    """
    if not encoder or encoder.lower().startswith(("lavf", "lavc", "libav")):
        return ""
    return encoder


def recorded_at(info: AudioInfo) -> tuple[datetime | None, str]:
    """When the recording was made, and how confident we are about it.

    Three sources, worst case last. The container's `creation_time` is written by
    Voice Memos and travels with the file. The filesystem birth time survives a copy
    on the same machine and not much else. The modification time is the moment the
    file was last written, which for an exported memo is the export, and can sit days
    away from the conversation.

    Returning the source alongside the date matters: a document that states a date is
    making a claim, and the reader should be able to tell a recorded timestamp from a
    filesystem guess.

    A converter writes `creation_time` too. `afconvert`, and whatever else exports
    through Apple's frameworks, puts the moment of the conversion there, so a copy made
    tonight of a conversation from July said tonight, with nothing to doubt it by.
    """
    if info.created:
        try:
            raw = info.created.replace("Z", "+00:00")
            when = datetime.fromisoformat(raw)
            if when.tzinfo is not None:
                when = when.astimezone().replace(tzinfo=None)
            return when, "file converted" if _stamped_by_a_converter(info, when) else "recorded"
        except ValueError:
            pass
    try:
        st = info.path.stat()
        birth = getattr(st, "st_birthtime", None)
        if birth:
            return datetime.fromtimestamp(birth), "file created"
        return datetime.fromtimestamp(st.st_mtime), "file modified"
    except OSError:
        return None, ""


def _stamped_by_a_converter(info: AudioInfo, when: datetime) -> bool:
    """Whether the file was finished too soon after `when` to have been recorded from then.

    A recording that started at `when` cannot be complete before it has lasted its own
    length; a conversion takes seconds. Half the length leaves room for clocks. What a
    recorder signed (the phone's name, the memo's id) is believed as it is: a transfer
    may set the file's times to anything.
    """
    if info.device or info.memo_uuid:
        return False
    try:
        written = datetime.fromtimestamp(info.path.stat().st_mtime)
    except OSError:
        return False
    return 0 <= (written - when).total_seconds() < info.duration / 2


def layers(src: Path) -> list[int]:
    """The audio tracks of a Voice Memos `.qta` worth hearing, by audio index.

    A `.qta` comes in two shapes. One made with Spatial Audio holds the recording
    twice: AAC in stereo, and four channels of Apple's positional audio (tagged
    `apac`), which ffmpeg 8 cannot decode and spatial.py renders instead. Left to
    choose, ffmpeg passes over a track it cannot decode and otherwise prefers the
    one with more channels, so a build that learned to decode it would fold four
    ambisonic channels into one; the positional track is never on this list. A
    layered recording holds two takes, the second made while the first played,
    and both belong in the transcript. An empty list leaves the choice to ffmpeg.
    """
    probe_exe = _ffprobe()
    if not probe_exe:
        return []
    out = subprocess.run(
        [probe_exe, "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_tag_string", "-of", "json", str(src)],
        capture_output=True, text=True,
    )
    try:
        streams = json.loads(out.stdout).get("streams", []) if out.returncode == 0 else []
    except ValueError:
        return []
    return [i for i, s in enumerate(streams) if s.get("codec_tag_string") != "apac"]


def prepare(
    src: Path,
    dest: Path,
    *,
    normalize: bool = True,
    highpass: int = 60,
    layer_mix: float = 0.5,
) -> Path:
    """Convert to 16 kHz mono PCM WAV.

    normalize: single-pass EBU R128 loudnorm. Not the two-pass version, which is more
        accurate and takes twice as long. For ASR that extra accuracy never reaches
        the text. What counts is closing the level gap between whoever sits next to
        the microphone and whoever sits across the room.
    highpass: cuts background noise below 60 Hz (traffic, fans, phone handling). The
        voice starts around 85 Hz, so it comes through untouched.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    if highpass:
        filters.append(f"highpass=f={highpass}")
    if normalize:
        filters.append("loudnorm=I=-18:TP=-2:LRA=11")

    # Convert to a scratch name and rename once ffmpeg is done. Interrupt the
    # conversion halfway and what is left behind is a shorter WAV that opens fine,
    # decodes fine, and is nine tenths of the recording. Every stage downstream then
    # reuses it without a word, and the transcript is missing the end of the
    # conversation with nothing to show that anything went wrong. The rename is
    # atomic, so a job either has the whole audio or none of it.
    partial = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        _ffmpeg(), "-y", "-nostdin", "-loglevel", "error",
        "-i", str(src),
    ]
    tracks = layers(src) if src.suffix.lower() == ".qta" else []
    if len(tracks) > 1:
        # A layered recording, mixed as Voice Memos' Layer Mix slider does: 0 the
        # first layer alone, 1 the second. A third layer, if one ever comes, gets
        # the second's weight.
        weights = [1 - layer_mix] + [layer_mix] * (len(tracks) - 1)
        graph = "".join(f"[0:a:{i}]" for i in tracks)
        graph += (f"amix=inputs={len(tracks)}:duration=longest:"
                  f"weights={' '.join(f'{w:g}' for w in weights)}")
        graph += "".join("," + f for f in filters) + "[mixed]"
        cmd += ["-filter_complex", graph, "-map", "[mixed]",
                "-ac", "1", "-ar", str(SAMPLE_RATE)]
    else:
        if tracks:
            cmd += ["-map", f"0:a:{tracks[0]}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE)]
        if filters:
            cmd += ["-af", ",".join(filters)]
    # State the container. ffmpeg picks the output format from the file extension, and
    # the scratch file ends in .part, which means nothing to it.
    cmd += ["-c:a", "pcm_s16le", "-f", "wav", str(partial)]

    try:
        subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        partial.unlink(missing_ok=True)
        detail = (exc.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"ffmpeg could not read {src.name}: "
            f"{detail[-1] if detail else f'exit code {exc.returncode}'}"
        ) from exc
    except BaseException:       # Ctrl-C: the half conversion is of no use to anybody
        partial.unlink(missing_ok=True)
        raise

    partial.replace(dest)
    return dest


def slice_wav(src: Path, dest: Path, start: float, end: float) -> Path:
    """Extract a snippet. Used for the confirmation playback when you assign a name."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_ffmpeg(), "-y", "-nostdin", "-loglevel", "error",
         "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(src),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)],
        check=True,
    )
    return dest


def is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTS and not path.name.startswith(".")
