"""One line, one person: ``diarize.split``, ``attribute`` and the long lines of ``to_turns``.

``assign`` always named every word, and then a segment went whole to whoever held most
of it. A question and its answer came out as one line under one name, and nothing in
the document said so. These tests are about where a line is cut and, as much, where it
is not: a diarizer is a few tenths of a second off and flips single words where two
people talk at once, and a cut for each of those is a page nobody can read.

Every sentence and every name here is invented.
"""

from __future__ import annotations

import random

import pytest

from scriba import diarize, export


# --------------------------------------------------------------------------- #
# building a scene
# --------------------------------------------------------------------------- #

def dia(*specs: tuple[float, float, str]) -> diarize.Diarization:
    return diarize.Diarization(
        turns=[diarize.SpeakerTurn(start=a, end=b, speaker=who) for a, b, who in specs])


def scene(*parts: tuple[str, str], word: float = 0.3, gap: float = 0.05,
          start: float = 1.0) -> tuple[dict, diarize.Diarization]:
    """One segment, and a diarization that gives each part of it to its speaker."""
    clock, words, turns = start, [], []
    for who, text in parts:
        begin = clock
        for token in text.split():
            words.append({"word": token, "start": round(clock, 3), "end": round(clock + word, 3)})
            clock += word + gap
        turns.append((round(begin, 3), round(clock - gap, 3), who))
    return ({"start": words[0]["start"], "end": words[-1]["end"],
             "text": " " + " ".join(text for _, text in parts), "words": words}, dia(*turns))


def lines(segments: list[dict]) -> list[tuple[str | None, str]]:
    return [(s["speaker"], s["text"].strip()) for s in segments]


def told(*parts: tuple[str, str], **kw) -> list[tuple[str | None, str]]:
    seg, voices = scene(*parts, **kw)
    return lines(diarize.attribute([seg], voices))


# --------------------------------------------------------------------------- #
# where a line is cut
# --------------------------------------------------------------------------- #

def test_a_question_and_its_answer_are_two_lines():
    seg, voices = scene(("ADA", "¿Vienes a cenar mañana?"), ("BRUNO", "Sí."))
    question, answer = diarize.attribute([seg], voices)

    assert lines([question, answer]) == [("ADA", "¿Vienes a cenar mañana?"), ("BRUNO", "Sí.")]
    # Each with its own time, which is what somebody clicks to go and listen.
    assert (question["start"], question["end"]) == (1.0, 2.35)
    assert (answer["start"], answer["end"]) == (2.4, 2.7)
    assert question["speaker_confidence"] == answer["speaker_confidence"] == 1.0


@pytest.mark.parametrize("seconds", [0.08, 0.3, 0.9])
def test_a_short_answer_between_two_sentences_gets_its_line(seconds):
    """Whatever length the aligner gives the word: a "no" can come back as 0.08 s."""
    assert told(("ADA", "¿Traigo el pan?"), ("BRUNO", "No."), ("ADA", "Pues lo compro yo."),
                word=seconds) == [
        ("ADA", "¿Traigo el pan?"), ("BRUNO", "No."), ("ADA", "Pues lo compro yo.")]


def test_three_voices_in_one_segment():
    parts = [("ADA", "¿Quién conduce?"), ("BRUNO", "Yo no puedo."),
             ("CLEO", "Entonces conduzco yo.")]
    assert told(*parts) == parts


def test_a_real_change_with_no_punctuation_is_still_a_change():
    """Whisper does not always write the full stop. Four seconds each are enough."""
    parts = [("ADA", "la barca sale del puerto a las nueve y vuelve cuando se hace de noche"),
             ("BRUNO", "nosotros llegamos en tren un poco más tarde porque el niño tiene clase")]
    assert told(*parts) == parts


def test_an_edge_that_comes_late_moves_back_to_the_end_of_the_sentence():
    """The diarizer hears Bruno two words after he began to answer."""
    assert told(("ADA", "¿A qué hora sale el tren? A las"),
                ("BRUNO", "ocho y media de la mañana.")) == [
        ("ADA", "¿A qué hora sale el tren?"), ("BRUNO", "A las ocho y media de la mañana.")]


def test_an_edge_that_comes_early_moves_on_to_the_end_of_the_sentence():
    assert told(("ADA", "¿A qué hora sale"),
                ("BRUNO", "el tren? A las ocho y media de la mañana.")) == [
        ("ADA", "¿A qué hora sale el tren?"), ("BRUNO", "A las ocho y media de la mañana.")]


def test_an_edge_moves_to_a_pause_when_there_is_no_full_stop_near():
    seg, voices = scene(("ADA", "vamos a ver el faro antes de comer y luego la playa bueno"),
                        ("BRUNO", "yo prefiero el mercado porque abre temprano y hay pescado fresco"))
    for w in seg["words"][12:]:                     # a silence before "bueno"
        w["start"], w["end"] = w["start"] + 0.8, w["end"] + 0.8
    voices.turns[0].end += 0.8
    voices.turns[1].start, voices.turns[1].end = (voices.turns[1].start + 0.8,
                                                  voices.turns[1].end + 0.8)
    seg["end"] += 0.8
    assert lines(diarize.attribute([seg], voices)) == [
        ("ADA", "vamos a ver el faro antes de comer y luego la playa"),
        ("BRUNO", "bueno yo prefiero el mercado porque abre temprano y hay pescado fresco")]


def test_a_number_the_aligner_could_not_place_goes_with_its_sentence():
    seg, voices = scene(("ADA", "¿Cuántos huevos hacen falta?"), ("BRUNO", "12 huevos."))
    twelve = next(w for w in seg["words"] if w["word"] == "12")
    del twelve["start"], twelve["end"]
    assert lines(diarize.attribute([seg], voices)) == [
        ("ADA", "¿Cuántos huevos hacen falta?"), ("BRUNO", "12 huevos.")]


def test_a_sentence_left_hanging_ends_where_the_dots_are():
    assert told(("ADA", "Me gusta si no llueve o..."), ("BRUNO", "¿Llevas paraguas?")) == [
        ("ADA", "Me gusta si no llueve o..."), ("BRUNO", "¿Llevas paraguas?")]


# --------------------------------------------------------------------------- #
# where it is not
# --------------------------------------------------------------------------- #

def test_a_word_stolen_in_mid_sentence_goes_back_to_it():
    """A preposition under another name, because somebody coughed over it."""
    seg, voices = scene(("ADA", "La casa"), ("BRUNO", "de"), ("ADA", "mi abuela está lejos."))
    only, = diarize.attribute([seg], voices)
    assert (only["speaker"], only["text"].strip()) == ("ADA", "La casa de mi abuela está lejos.")
    # The player reads the words, and has to say what the document says.
    assert {w["speaker"] for w in only["words"]} == {"ADA"}


def test_a_sentence_is_not_shared_out_at_a_comma():
    """The commonest wrong cut on real recordings, and the most tiring to read."""
    assert told(("ADA", "Con esa entrada se visita el castillo,"),
                ("BRUNO", "que tiene un jardín."), ("ADA", "Creo que incluye el museo.")) == [
        ("ADA", "Con esa entrada se visita el castillo, que tiene un jardín. "
                "Creo que incluye el museo.")]


def test_a_sentence_goes_whole_to_whoever_said_most_of_it():
    assert told(("ADA", "Y podríamos"), ("BRUNO", "preguntarles si abren también el lunes.")) == [
        ("BRUNO", "Y podríamos preguntarles si abren también el lunes.")]


def test_dots_of_hesitation_are_not_the_end_of_a_sentence():
    assert told(("ADA", "Pues yo..."), ("BRUNO", "no"), ("ADA", "sé qué decir.")) == [
        ("ADA", "Pues yo... no sé qué decir.")]


def test_two_people_at_once_say_nothing_about_who_said_the_words():
    """Ada talks without stopping and Bruno laughs over half of it."""
    seg, voices = scene(("ADA", "El perro se comió la tarta. Y luego pidió más. Qué risa."))
    voices.turns.append(diarize.SpeakerTurn(start=2.0, end=4.0, speaker="BRUNO"))
    assert lines(diarize.attribute([seg], voices)) == [
        ("ADA", "El perro se comió la tarta. Y luego pidió más. Qué risa.")]


def test_a_text_that_does_not_match_its_words_is_left_whole():
    seg, voices = scene(("ADA", "¿Vienes a cenar?"), ("BRUNO", "Sí, claro."))
    seg["text"] = "¿Vienes hoy a cenar? Sí, claro."
    assert len(diarize.attribute([seg], voices)) == 1


# --------------------------------------------------------------------------- #
# nothing to cut by
# --------------------------------------------------------------------------- #

def test_without_word_times_nothing_changes():
    voices = dia((0.0, 3.0, "ADA"), (3.0, 4.0, "BRUNO"))
    whole = {"start": 0.0, "end": 4.0, "text": "¿Vienes? Sí."}
    assert diarize.attribute([dict(whole)], voices) == diarize.assign([dict(whole)], voices)
    assert diarize.attribute([dict(whole, words=[])], voices) == \
        diarize.assign([dict(whole, words=[])], voices)

    untimed = dict(whole, words=[{"word": "¿Vienes?"}, {"word": "Sí."}])
    only, = diarize.attribute([untimed], voices)
    assert (only["text"], only["speaker"]) == ("¿Vienes? Sí.", "ADA")


def test_with_alignment_off_the_words_are_not_looked_at():
    seg, voices = scene(("ADA", "¿Vienes?"), ("BRUNO", "Sí."))
    segments = [seg]
    assert diarize.split(segments, voices, word_level=False) is segments


def test_a_recording_with_nobody_in_it_is_handed_back():
    seg, _ = scene(("ADA", "¿Vienes?"))
    segments = [seg]
    assert diarize.attribute(segments, dia()) is segments
    assert diarize.attribute([], dia((0.0, 1.0, "ADA"))) == []


@pytest.mark.parametrize("empty", [
    {"start": 1.0, "end": 2.0, "text": "", "words": []},
    {"start": 1.0, "end": 2.0, "text": "   "},
    {"start": 1.0, "end": 2.0, "text": None, "words": None},
    {"start": 1.0, "end": 2.0, "words": [{"word": "", "start": 1.0, "end": 1.2}]},
])
def test_an_empty_segment_passes_through(empty):
    out = diarize.attribute([dict(empty)], dia((0.0, 9.0, "ADA")))
    assert len(out) == 1
    assert diarize.to_turns(out) == []


# --------------------------------------------------------------------------- #
# a language without spaces
# --------------------------------------------------------------------------- #

def test_a_language_without_spaces_is_cut_and_not_broken():
    """The aligner gives one "word" per character there, and no time to the marks."""
    text, clock, words, spans = "明日は来ますか。はい、行きます。", 1.0, [], []
    for ch in text:
        if ch in "。、":
            words.append({"word": ch})
            continue
        words.append({"word": ch, "start": round(clock, 2), "end": round(clock + 0.12, 2)})
        clock += 0.12
    half = next(w["start"] for w in words if w["word"] == "い")
    spans = [(1.0, half - 0.12, "ADA"), (half - 0.12, clock, "BRUNO")]
    out = diarize.attribute([{"start": 1.0, "end": clock, "text": text, "words": words}],
                            dia(*spans))
    assert [(s["speaker"], s["text"]) for s in out] == [
        ("ADA", "明日は来ますか。"), ("BRUNO", "はい、行きます。")]


def test_one_stolen_character_does_not_cut_a_word_in_two():
    text = "駅前の新しい店に行きました。"
    words = [{"word": ch, "start": round(1 + i * 0.12, 2), "end": round(1.12 + i * 0.12, 2)}
             for i, ch in enumerate(text)]
    voices = dia((1.0, 1.36, "ADA"), (1.36, 1.6, "BRUNO"), (1.6, 3.0, "ADA"))
    out = diarize.attribute([{"start": 1.0, "end": 2.68, "text": text, "words": words}], voices)
    assert [(s["speaker"], s["text"]) for s in out] == [("ADA", text)]


# --------------------------------------------------------------------------- #
# what must hold whatever is said
# --------------------------------------------------------------------------- #

def a_muddle(seed: int) -> tuple[list[dict], diarize.Diarization]:
    """Segments and voices with no sense in them: overlaps, holes, words with no time."""
    rng = random.Random(seed)
    segments, clock = [], 0.0
    for _ in range(6):
        words = []
        for _ in range(rng.randint(1, 25)):
            token = rng.choice(["sol", "mar", "¿y", "pan", "3", "no", "río", "a"]) \
                + rng.choice(["", "", "", ",", ".", "?", "...", "!"])
            w = {"word": token}
            length = rng.choice([0.0, 0.05, 0.2, 0.4, 2.0])
            if rng.random() > 0.1:
                w.update(start=round(clock, 3), end=round(clock + length, 3))
            words.append(w)
            clock += length + rng.choice([0.0, 0.02, 0.7])
        timed = [w for w in words if "start" in w] or [{"start": clock, "end": clock}]
        segments.append({"start": timed[0]["start"], "end": timed[-1]["end"],
                         "text": rng.choice(["", " "]) + " ".join(w["word"] for w in words),
                         "words": words})
    turns, at = [], 0.0
    while at < clock:
        length = rng.choice([0.2, 0.6, 1.5, 4.0])
        turns.append((at, at + length, rng.choice("ABC")))
        at += rng.choice([0.1, length, length + 0.5])
    return segments, dia(*turns)


def test_the_words_that_go_in_are_the_words_that_come_out():
    for seed in range(60):
        the_words_survive(*a_muddle(seed))


def the_words_survive(segments: list[dict], voices: diarize.Diarization) -> None:
    text = "".join(s["text"] for s in segments)
    spoken = [(w["word"], w.get("start"), w.get("end")) for s in segments for w in s["words"]]

    out = diarize.attribute(segments, voices)

    assert "".join(s["text"] for s in out) == text
    assert [(w["word"], w.get("start"), w.get("end")) for s in out for w in s["words"]] == spoken
    assert " ".join(t["text"] for t in diarize.to_turns(out)).split() == [w for w, *_ in spoken]
    for s in out:
        assert s["start"] <= s["end"]
        assert s["text"].split() == [w["word"] for w in s["words"]]
        assert {w["speaker"] for w in s["words"]} == {s["speaker"]}
    assert [s["start"] for s in out] == sorted(s["start"] for s in out)


def test_cutting_again_cuts_nothing_more():
    for seed in range(60):
        segments, voices = a_muddle(seed)
        once = diarize.attribute(segments, voices)
        assert diarize.split(once, voices) == once, seed


def test_the_segments_handed_in_are_not_changed():
    seg, voices = scene(("ADA", "¿Vienes?"), ("BRUNO", "Sí."))
    named = diarize.assign([seg], voices)
    before = [dict(s, words=[dict(w) for w in s["words"]]) for s in named]
    diarize.split(named, voices)
    assert named == before


def test_a_piece_does_not_jump_over_the_segment_after_it():
    """Two segments that overlap in time. The turns are sorted by when they start."""
    first, voices = scene(("ADA", "¿Queda pan en casa?"), ("BRUNO", "No queda nada."))
    after = {"start": first["words"][3]["start"], "end": first["end"] + 2.0, "text": "Voy yo.",
             "words": [{"word": "Voy", "start": 5.0, "end": 5.2},
                       {"word": "yo.", "start": 5.2, "end": 5.4}]}
    voices.turns.append(diarize.SpeakerTurn(start=4.0, end=6.0, speaker="CLEO"))
    out = diarize.attribute([first, after], voices)
    assert " ".join(t["text"] for t in diarize.to_turns(out)) == \
        "¿Queda pan en casa? No queda nada. Voy yo."


def test_document_subtitles_and_player_say_the_same():
    seg, voices = scene(("ADA", "¿Traigo el pan?"), ("BRUNO", "No."), ("ADA", "Vale, gracias."))
    segments = diarize.attribute([seg], voices)

    turns = [(t["speaker"], t["text"]) for t in diarize.to_turns(segments)]
    assert turns == [("ADA", "¿Traigo el pan?"), ("BRUNO", "No."), ("ADA", "Vale, gracias.")]

    spoken: list[tuple[str, str]] = []
    for _, _, word, who in diarize.word_track(segments):
        if spoken and spoken[-1][0] == who:
            spoken[-1] = (who, f"{spoken[-1][1]} {word}")
        else:
            spoken.append((who, word))
    assert spoken == turns

    srt = export.srt(segments)
    vtt = export.vtt(segments)
    for who, text in turns:
        assert f"[{who}] {text}\n" in srt
        assert f"<v {who}>{text}\n" in vtt


# --------------------------------------------------------------------------- #
# somebody who talks for minutes
# --------------------------------------------------------------------------- #

def monologue(count: int, seconds: float = 10.0, end: str = ".") -> list[dict]:
    return [{"speaker": "ADA", "start": i * seconds, "end": (i + 1) * seconds - 0.5,
             "text": f"Frase número {i}{end}", "speaker_confidence": 0.9} for i in range(count)]


def test_a_long_monologue_leaves_a_time_every_minute_and_a_half():
    segments = monologue(60)                                    # ten minutes
    turns = diarize.to_turns(segments)
    assert {t["speaker"] for t in turns} == {"ADA"}
    assert len(turns) == 7
    assert all(70 <= t["end"] - t["start"] <= 110 for t in turns)
    assert " ".join(t["text"] for t in turns) == " ".join(s["text"] for s in segments)
    assert all(t["text"].endswith(".") for t in turns)


def test_a_line_a_little_over_the_length_stays_one():
    """Cut at ninety seconds it would leave a crumb of ten under the same name."""
    assert len(diarize.to_turns(monologue(10))) == 1


def test_a_long_line_is_cut_where_a_sentence_ends():
    segments = monologue(20)                                    # aims at 100 s
    for s in segments[8:12]:
        s["text"] = s["text"].rstrip(".")
    turns = diarize.to_turns(segments)
    assert [t["start"] for t in turns] == [0.0, 80.0]
    assert turns[0]["text"].endswith("7.")


def test_minutes_without_a_full_stop_are_cut_all_the_same():
    turns = diarize.to_turns(monologue(20, end=""))
    assert [t["start"] for t in turns] == [0.0, 100.0]


def test_the_doubt_stays_on_the_line_it_belongs_to():
    segments = monologue(20)
    segments[15]["speaker_confidence"] = 0.2
    assert [t["confidence"] for t in diarize.to_turns(segments)] == [0.9, 0.2]
