"""What whisper is asked for each window, and what happens when it answers in a loop."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import pytest

from scriba import asr
from scriba.config import Settings

LOOP = "¿Cómo lo hacemos? " * 14
SPEECH = "Pues mira, yo creo que lo de las fichas lo vas a hacer muy bien, porque ya lo has hecho."


def test_the_times_are_asked_for_and_nothing_goes_in_front():
    for language in ("es", "it", "en", "auto"):
        o = asr.build_asr_options(Settings(language=language))
        assert o["without_timestamps"] is False
        assert o["initial_prompt"] is None


def test_a_prompt_somebody_wrote_is_used_and_an_empty_one_is_none():
    assert asr.initial_prompt_for(Settings(initial_prompt="Riunione.")) == "Riunione."
    # whisperX puts a space in front of what it gets, so "" would still be a prompt.
    assert asr.initial_prompt_for(Settings(initial_prompt="")) is None


def test_the_old_way_is_still_there_whole_to_measure_against():
    o = asr.build_asr_options(Settings(language="es", asr_timestamps=False))
    assert o["without_timestamps"] is True
    assert o["initial_prompt"] == asr.DEFAULT_INITIAL_PROMPTS["es"]


def test_speech_is_under_the_limit_and_a_loop_is_far_over_it():
    limit = Settings().compression_ratio_threshold
    assert asr.compression_ratio("") == 0.0
    assert asr.compression_ratio(SPEECH) < limit < asr.compression_ratio(LOOP) / 2


def test_a_short_loop_between_good_sentences_is_still_a_loop():
    limit = Settings().compression_ratio_threshold
    stuck = SPEECH + " " + "Mamma, " * 17 + SPEECH[::-1] + " Grazie per la chiamata, ragazzi."
    assert asr.compression_ratio(stuck) < limit
    assert asr.is_loop(stuck, limit)
    assert asr.is_loop(SPEECH + " " + "no lo sé " * 5, limit)


@pytest.mark.parametrize("said", [
    "", SPEECH, "No, no, no, no, no, no. Eso no.", "Sì sì sì, sì sì, ho capito.",
    "No lo sé, no lo sé, no lo sé, no lo sé. Ya veremos.",
    "Uno, due, tre, prova. Uno, due, tre, prova. Dai, si sente?",
])
def test_people_repeat_themselves_and_that_is_not_a_loop(said):
    assert not asr.is_loop(said, Settings().compression_ratio_threshold)


@dataclass(frozen=True)
class Options:
    without_timestamps: bool = False
    compression_ratio_threshold: float | None = 2.4
    initial_prompt: str | None = None


class Windows(list):
    """Stands for the batch of features: indexed with a list, like a tensor."""
    def __getitem__(self, i):
        return Windows(list.__getitem__(self, k) for k in i) if isinstance(i, list) else \
            super().__getitem__(i)


@pytest.fixture
def model(monkeypatch):
    """The real check around a whisperX that answers by table: (with times, words alone)."""
    calls = []

    class WhisperModel:
        def generate_segment_batched(self, features, tokenizer, options, encoder_output=None):
            calls.append((list(features), options.without_timestamps))
            side = 2 if options.initial_prompt else 1 if options.without_timestamps else 0
            return {"text": [f[side] for f in features],
                    "avg_logprob": [-0.1 - side for _ in features]}

    module = types.ModuleType("whisperx.asr")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "whisperx", types.ModuleType("whisperx"))
    monkeypatch.setitem(sys.modules, "whisperx.asr", module)
    m = asr._windows_model()()
    m.calls = calls
    return m


def test_only_the_window_that_loops_is_decoded_again(model):
    batch = Windows([(SPEECH, "a"), (LOOP, "lo que había"), ("Vale.", "c")])
    out = model.generate_segment_batched(batch, None, Options())
    assert out["text"] == [SPEECH, "lo que había", "Vale."]
    assert out["avg_logprob"] == [-0.1, -1.1, -0.1]
    assert [(len(f), words_only) for f, words_only in model.calls] == [(3, False), (1, True)]


LAUGH = SPEECH + " " + "Ja, " * 10 + "qué bueno."


@pytest.mark.parametrize("second", ["", "Pues mira.", "Ja, " * 30])
def test_the_good_text_around_a_loop_is_never_lost(model, second):
    """The second reading is the way that skips. A laugh must not cost the sentence before it."""
    out = model.generate_segment_batched(Windows([(LAUGH, second)]), None, Options())
    assert out["text"] == [SPEECH + " Ja, Ja, Ja, qué bueno."]
    assert out["avg_logprob"] == [-0.1]


SENTENCE = "Allora il contratto scade a marzo, quindi va disdetto entro gennaio."
# Everything here goes over the compression limit, and people say all of it.
REAL = {
    "goodbye": "Grazie, " * 6 + "ciao.",
    "agreeing": "Vale, " * 7,
    "calling": "Mamma! " * 7,
    "song": "Tanti auguri a te, tanti auguri a te, tanti auguri a Lucia, tanti auguri a te. " * 2,
    "litany": " ".join(f"{who}, prega per noi." for who in (
        "Maria", "Giuseppe", "Pietro", "Paolo", "Andrea", "Marco", "Luca", "Anna", "Rita", "Chiara")),
}


@pytest.mark.parametrize("said", REAL.values(), ids=REAL)
@pytest.mark.parametrize("second", ["", "Allora."])
def test_people_who_repeat_themselves_are_not_erased(said, second):
    assert asr.best_reading(said, second) == said


@pytest.mark.parametrize("noise", ["A" + "hah" * 50, "♪ " * 60, "... " * 50, "- " * 70,
                                   "谢谢大家" * 20, "ありがとうございました。" * 9])
def test_a_loop_without_words_to_count_keeps_the_sentence_too(noise):
    kept = asr.best_reading(f"{SENTENCE} {noise}", "")
    assert kept.startswith(SENTENCE) and len(kept) < len(SENTENCE) + len(noise) / 2


@pytest.mark.parametrize("said", [
    "Chi è favorevole? " + "Favorevole. " * 12 + "Contrari? Nessuno.",
    "Risultati: " + "0, " * 10 + "1, 0.",
    "Inspira, espira. " * 5,
])
def test_what_both_readings_count_the_same_was_said(said):
    """A vote cut down to three hands is a false document."""
    assert asr.best_reading(said, said) == said


def test_two_readings_stuck_on_the_same_thing_do_not_vouch_for_each_other():
    """The tokens run out at about the same place for both, far past what a person says."""
    kept = asr.best_reading(LOOP * 4, LOOP * 4)
    assert kept.count("hacemos") == 3


def test_when_there_is_only_a_loop_whatever_the_second_heard_is_better():
    credits = "Sottotitoli creati dalla comunità Amara.org. " * 8
    assert asr.best_reading(credits, "Sì.") == "Sì."


def test_the_looped_sentence_does_not_count_as_having_heard_more():
    first = "Ieri sono andato dal medico. " + (
        "e poi mi ha detto che dovevo tornare la settimana dopo per vedere come andava la cosa, ") * 4
    second = ("Ieri sono andato dal medico. Mi ha dato le pastiglie, due al giorno, e ha chiesto "
              "le analisi.")
    assert asr.best_reading(first, second) == second


def test_a_loop_cut_by_the_end_of_the_tokens_leaves_no_stub():
    kept = asr.best_reading(SENTENCE + " " + "grazie per la cena, " * 9 + "grazie per la", "")
    assert kept == SENTENCE + " " + "grazie per la cena, " * 2 + "grazie per la cena"


def test_two_loops_in_one_batch_go_back_to_their_own_places(model):
    batch = Windows([(LOOP, "la primera frase"), (SPEECH, "x"), (LOOP, "la segunda frase")])
    out = model.generate_segment_batched(batch, None, Options())
    assert out["text"] == ["la primera frase", SPEECH, "la segunda frase"]


@pytest.mark.parametrize("error, lost", [("MPS backend out of memory", False),
                                         ("MPS FlashAttention not implemented", True)])
def test_a_second_look_that_fails_does_not_cost_the_recording(model, monkeypatch, error, lost):
    base = sys.modules["whisperx.asr"].WhisperModel
    first = base.generate_segment_batched

    def decode(self, features, tokenizer, options, encoder_output=None):
        if options.without_timestamps:
            raise RuntimeError(error)
        return first(self, features, tokenizer, options, encoder_output)

    monkeypatch.setattr(base, "generate_segment_batched", decode)
    batch = Windows([(LAUGH, "x"), (SPEECH, "y")])
    if lost:        # _run_whisper starts the recording over without FlashAttention
        with pytest.raises(RuntimeError, match="FlashAttention"):
            model.generate_segment_batched(batch, None, Options())
    else:
        out = model.generate_segment_batched(batch, None, Options())
        assert out["text"] == [SPEECH + " Ja, Ja, Ja, qué bueno.", SPEECH]


def test_a_window_decoded_twice_is_said(model, capsys):
    model.generate_segment_batched(Windows([(LOOP, "algo")]), None, Options())
    assert "1 window came out as a loop" in capsys.readouterr().out


def test_the_second_reading_wins_when_it_heard_what_the_loop_stood_over(model):
    stuck = "Puoi monetizzarci. " + "Mamma, " * 17 + "Grazie per la chiamata."
    heard = "Puoi monetizzarci. Mamma, perché io ho paura. Grazie per la chiamata."
    out = model.generate_segment_batched(Windows([(stuck, heard)]), None, Options())
    assert out["text"] == [heard] and out["avg_logprob"] == [-1.1]


def test_a_window_that_only_loops_comes_down_to_three_sayings(model):
    out = model.generate_segment_batched(Windows([(LOOP, LOOP * 2)]), None, Options())
    assert out["text"][0].strip() == " ".join(["¿Cómo lo hacemos?"] * 3)


@pytest.mark.parametrize("text, found", [
    ("", []), (SPEECH, []),
    ("No, no, no, no. Eso no.", []),
    ("C'è, c'è, c'è, c'è, c'è, l'ho visto io.", []),
    ("non firmare quel foglio, " * 3, []),
    ("1.000.000.000.000", []),
    ("Uno " + "dos tres " * 5 + "fin", [("dos tres", 5)]),
    ("ja " * 12, [("ja", 12)]),
    ("primero " + "ja " * 12 + "y luego " + "no lo sé " * 6, [("ja", 12), ("no lo sé", 6)]),
])
def test_what_counts_as_a_run(text, found):
    assert [(r.said, r.times) for r in asr.runs(text)] == found


def test_the_ratio_alone_is_enough_for_a_second_look():
    """Repetition with small changes makes no run, and whisper does loop that way."""
    counted = " ".join(f"{n}. Grazie." for n in range(1, 45))
    assert asr.runs(counted) == [] and asr.is_loop(counted, 2.4)


def test_the_model_scriba_loads_is_the_one_that_watches_for_loops(monkeypatch, model):
    """Without this, everything above passes with the check wired to nothing."""
    sys.modules["whisperx"].load_model = lambda name, **kwargs: kwargs["model"]
    base = sys.modules["whisperx.asr"].WhisperModel
    monkeypatch.setattr(base, "__init__", lambda self, name, **kwargs: None)
    loaded = asr._load_whisper(Settings(), "cpu", "int8", "es", 4, flash=False)
    batch = Windows([(LOOP, "lo que había de verdad")])
    out = loaded.generate_segment_batched(batch, None, Options())
    assert out["text"] == ["lo que había de verdad"]


def test_speech_is_decoded_once(model):
    model.generate_segment_batched(Windows([(SPEECH, "a"), ("", "b")]), None, Options())
    assert len(model.calls) == 1


@pytest.mark.parametrize("options", [Options(without_timestamps=True),
                                     Options(compression_ratio_threshold=None)])
def test_the_old_way_and_no_limit_leave_the_answer_alone(model, options):
    batch = Windows([(LOOP, LOOP)])
    assert model.generate_segment_batched(batch, None, options)["text"] == [LOOP]
    assert len(model.calls) == 1


# --------------------------------------------------------------------------- #
# words without punctuation
# --------------------------------------------------------------------------- #

BARE = (" nora it is me from the tower you left your scarf up here i hung it on the minute hand "
        "so it will be at its lowest in about twenty minutes")
READ = (" Nora, it is me, from the tower. You left your scarf up here. I hung it on the minute "
        "hand, so it will be at its lowest in about twenty minutes.")
ENGLISH = types.SimpleNamespace(language_code="en")


@pytest.mark.parametrize("text, bare", [
    (BARE, True), (READ, False), (SPEECH, False), (SPEECH.lower(), True),
    ("sì sì va bene", False),                                       # too short to say
    ("Allora " + "e poi ci siamo visti " * 8, True),                # one capital, no marks
    ("今天我们讨论一下 " * 14, False)])                                 # no capitals to miss
def test_words_in_a_row_without_a_mark_are_recognised(text, bare):
    assert asr.is_bare(text) is bare


def test_a_window_without_punctuation_takes_it_from_a_second_reading(model):
    batch = Windows([(SPEECH, "a", "x"), (BARE, "b", READ)])
    out = model.generate_segment_batched(batch, ENGLISH, Options())
    assert out["text"] == [SPEECH, READ]
    assert [(len(f), words_only) for f, words_only in model.calls] == [(2, False), (1, False)]


@pytest.mark.parametrize("second", [
    "", "So, right, the way I see it is: why not?",
    "Nora, it is me. Faithful transcription with punctuation and capitalisation.",
    READ + " Thank you for watching.", "You left your scarf up here."])
def test_the_second_reading_adds_no_word_and_takes_none_away(model, second):
    out = model.generate_segment_batched(Windows([(BARE, "b", second)]), ENGLISH, Options())
    plain = [w.strip(".,;:!?").lower() for w in out["text"][0].split()]
    assert plain == BARE.split()


def test_where_the_two_disagree_the_first_reading_stays():
    assert asr.dressed("vengo con ana mañana por la tarde", "Vengo con Ada. Mañana, por la tarde.") \
        == "Vengo con ana Mañana, por la tarde."
    assert asr.dressed("cómo lo hacemos vale", "¿Cómo lo hacemos? Vale.") == "¿Cómo lo hacemos? Vale."


@pytest.mark.parametrize("first, second, kept", [
    ("il 50% di quelli", "Il 50 per cento di quelli.", "Il 50% di quelli."),
    ("costa 20€ al mese", "Costa 20 euro al mese.", "Costa 20€ al mese."),
    ("it costs 20 dollars a month", "It costs $20 a month.", "It costs 20 dollars a month."),
    ("prendi 3,5 milligrammi", "Prendi 35 milligrammi.", "Prendi 3,5 milligrammi."),
    ("sono 1.000 persone", "Sono 1000 persone.", "Sono 1.000 persone."),
    ("ne ho fatti 1/2 ieri", "Ne ho fatti 12, ieri.", "Ne ho fatti 1/2 ieri."),
    ("fa -5 gradi", "Fa 5 gradi.", "Fa -5 gradi."),
    ("a dose of .5 today", "A dose of 5 today.", "A dose of .5 today."),
    ("alle 3:30 in punto", "Alle 330, in punto.", "Alle 3:30 in punto."),
    ("un po' di anni '90", "Un po di anni 90.", "Un po' di anni '90"),
    ("il 50% e 3,5 mg", "(Il 50%, e 3,5 mg.)", "(Il 50%, e 3,5 mg.)"),
    ("l'ho visto", "«L’ho visto?»", "«L’ho visto?»")])
def test_a_figure_and_its_sign_are_never_changed_by_the_second_reading(first, second, kept):
    assert asr.dressed(first, second) == kept


def test_a_language_with_no_prompt_and_a_prompt_of_ones_own_are_left_alone(model):
    batch = Windows([(BARE, "b", READ)])
    other = types.SimpleNamespace(language_code="fi")
    assert model.generate_segment_batched(batch, other, Options())["text"] == [BARE]
    assert model.generate_segment_batched(batch, None, Options())["text"] == [BARE]
    assert len(model.calls) == 2


def test_a_second_look_that_fails_does_not_cost_the_recording(model, monkeypatch, capsys):
    base = type(model).__mro__[1]
    real = base.generate_segment_batched

    def broken(self, features, tokenizer, options, encoder_output=None):
        if options.initial_prompt:
            raise RuntimeError("out of memory")
        return real(self, features, tokenizer, options, encoder_output)
    monkeypatch.setattr(base, "generate_segment_batched", broken)
    out = model.generate_segment_batched(Windows([(BARE, "b", READ)]), ENGLISH, Options())
    assert out["text"] == [BARE] and "keeping the words" in capsys.readouterr().out
