"""The measure that says how much of what was said has no words over it.

It is the number a change to the transcription is judged by, so it must not be easy to
please: stretching a word over a hole, or counting two people talking at once twice,
would both make a transcript look more complete than it is.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from scriba import asr
from scriba.config import Settings

TOOL = Path(__file__).resolve().parent.parent / "tools" / "speech-coverage.py"
spec = importlib.util.spec_from_file_location("speech_coverage", TOOL)
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)


def turn(a: float, b: float, who: str = "SPEAKER_00") -> dict:
    return {"start": a, "end": b, "speaker": who}


def said(*words: tuple[float, float]) -> dict:
    return {"start": words[0][0], "end": words[-1][1], "text": " ".join("x" for _ in words),
            "words": [{"word": "x", "start": a, "end": b} for a, b in words]}


def test_words_all_along_the_speech_leave_nothing_uncovered():
    m = cov.measure([turn(0, 5)], [said(*[(i / 2, i / 2 + 0.4) for i in range(10)])])
    assert m["word_missing"] == 0 and m["doc_missing"] == 0
    assert m["words"] == 10 and m["words_per_min"] == 120


def test_a_sentence_missing_inside_a_segment_is_seen():
    """The document's own figure looks between sentences and cannot see this one."""
    m = cov.measure([turn(0, 20)], [said((0, 0.5), (0.6, 1), (15, 15.5), (15.6, 20))],
                    max_word=5)
    assert m["doc_missing"] == 0
    assert m["gaps"] == [[1, 15]]


def test_a_word_stretched_over_a_hole_does_not_cover_it():
    m = cov.measure([turn(0, 10)], [said((0, 9.5), (9.5, 10))], max_word=1.0)
    assert m["gaps"] == [[1, 9.5]]


def test_two_people_at_once_are_one_stretch_of_speech():
    m = cov.measure([turn(0, 10), turn(4, 8, "SPEAKER_01")], [])
    assert m["speech"] == 10 and m["word_share"] == 1


def test_a_pause_shorter_than_the_limit_is_not_missing_speech():
    m = cov.measure([turn(0, 3)], [said((0, 1), (1.9, 3))], max_word=2)
    assert m["word_missing"] == 0


def test_a_sentence_the_aligner_gave_up_on_counts_where_it_stands():
    m = cov.measure([turn(0, 6)], [{"start": 0, "end": 6, "text": "a b c d e f", "words": []}])
    assert m["word_missing"] == 0


def test_silence_measures_as_nothing():
    m = cov.measure([], [])
    assert m["word_share"] == 0 and m["words_per_min"] == 0


def test_whisper_is_asked_for_the_times():
    """Without them large-v3 leaves sentences out of a window and says nothing."""
    assert asr.build_asr_options(Settings())["without_timestamps"] is False
    assert asr.build_asr_options(Settings(asr_timestamps=False))["without_timestamps"] is True


def test_the_setting_is_a_yes_or_a_no():
    with pytest.raises(ValueError, match="asr_timestamps"):
        Settings(asr_timestamps="yes").validate()


@pytest.mark.parametrize("bad", ["2.4", True, 0, -1.0, 0.9])
def test_the_loop_limit_is_a_number(bad):
    """It is read in the middle of the decoding, long after a typing mistake can be named."""
    with pytest.raises(ValueError, match="compression_ratio_threshold"):
        Settings(compression_ratio_threshold=bad).validate()


def test_the_loop_limit_can_be_turned_off():
    Settings(compression_ratio_threshold=None).validate()


@pytest.mark.parametrize("word, stored", [("on", True), ("true", True), ("sì", True),
                                          ("off", False), ("False", False), ("maybe", None)])
def test_the_command_line_takes_on_and_off_and_refuses_the_rest(word, stored, tmp_path,
                                                                monkeypatch):
    from typer.testing import CliRunner

    from scriba import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    done = CliRunner().invoke(cli.app, ["settings", "--no-show", "--set",
                                        f"asr_timestamps={word}"])
    if stored is None:
        assert done.exit_code == 1 and not (tmp_path / "settings.json").exists()
    else:
        assert done.exit_code == 0, done.output
        assert Settings.load().asr_timestamps is stored


def test_a_window_left_empty_covers_nothing():
    """The aligner gives it back as a segment with no text and its whole span."""
    m = cov.measure([turn(0, 60)], [said(*[(i, i + 1) for i in range(30)]),
                                    {"start": 30, "end": 60, "text": "", "words": []}])
    assert m["doc_missing"] == 30 and m["word_missing"] == 30


def test_three_words_with_no_times_do_not_cover_half_a_minute():
    m = cov.measure([turn(0, 30)], [{"start": 0, "end": 30, "text": "uno due tre"}])
    assert m["gaps"] == [[3, 30]]
