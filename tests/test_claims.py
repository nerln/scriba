"""Tests for holding what the model says against what was said.

Everything here is invented. Ada (SPEAKER_00) made the recording; at a boat fair she
met Rafiq (SPEAKER_01), Lucía (SPEAKER_02) and Tom (SPEAKER_03).
"""

from __future__ import annotations

import pytest

from scriba import claims

ADA, RAFIQ, LUCIA = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"
CALLED = {None: "?", ADA: "Ada", RAFIQ: "P2", LUCIA: "P3"}


def said(a, b, who, text, **more):
    return {"start": a, "end": b, "speaker": who, "text": text, **more}


FAIR = claims.sentences([
    said(600, 610, ADA, "Hi, I'm Ada. I work on harbour maps at the University of Lake City."),
    said(610, 640, RAFIQ, "Hello. I'm Rafiq, I'm the CTO of Lake Boats. We build ferries for "
                          "small towns."),
    said(640, 650, ADA, "How long does one take?"),
    said(650, 700, RAFIQ, "About a year. The Santa Fe port, imagine, has five ferries of ours."),
    said(800, 806, RAFIQ, "I'll send you the drawings on Monday."),
    said(806, 810, ADA, "Great, thank you."),
    said(810, 815, RAFIQ, "Thank you, have a nice day."),
])


def item(what, quote, who="P2", minute="13:20"):
    return {"what": what, "quote": quote, "who": who, "minute": minute}


def check(answer, lines=FAIR, **more):
    return claims.check({"summary": "", "people": [], "agreements": [], "next_step": None,
                         **answer}, lines, owner=ADA, called=CALLED, **more)


# ------------------------------------------------------------------- the lines

def test_a_turn_becomes_sentences_that_share_its_time():
    lines = claims.sentences([said(100, 200, RAFIQ, "One two three four. Five six seven eight.")])
    assert [ln.text for ln in lines] == ["One two three four.", "Five six seven eight."]
    assert lines[0].start == 100 and lines[1].end == 200
    assert 140 < lines[1].start < 160


def test_dots_and_empty_turns_are_nobody_speaking():
    assert claims.sentences([said(0, 5, None, ". . . ."), said(5, 9, None, "  ")]) == []


def test_voices_have_labels_that_are_no_word_of_any_language():
    # "Voce 4" came back as somebody who works for a company called Voce.
    called = claims.labels([ADA, RAFIQ, None], {ADA: "Ada"})
    assert called == {None: "?", ADA: "Ada", RAFIQ: "P2"}


def test_two_voices_with_one_name_keep_two_labels():
    called = claims.labels([ADA, RAFIQ], {ADA: "Ada", RAFIQ: "Ada"})
    assert len(set(called.values())) == 3


def test_every_line_the_model_reads_has_its_time_and_its_voice():
    text = claims.transcript(FAIR, CALLED)
    assert "[10:00] Ada: Hi, I'm Ada." in text
    assert "[13:20] P2: I'll send you the drawings on Monday." in text


def test_a_long_transcript_is_cut_between_lines():
    text = "\n".join(f"[00:{n:02d}] P2: {'word ' * 20}{n}" for n in range(60))
    short = claims.shorten(text, 2000)
    assert len(short) <= 2010 and "[...]" in short
    assert all(row == "[...]" or row in text.split("\n") for row in short.split("\n"))


@pytest.mark.parametrize("written,seconds", [
    ("13:20", 800), ("[13:20]", 800), ("01:02:03", 3723), (13, 780), ("13", 780),
    ("", None), (None, None), ("soon", None)])
def test_the_minute_is_read_however_it_is_written(written, seconds):
    assert claims.seconds(written) == seconds


# ------------------------------------------------------------------- a quotation

def test_a_promise_with_its_line_is_kept_with_who_and_when():
    out = check({"agreements": [item("send the drawings", "I'll send you the drawings")]})
    kept, = out["agreements"]
    assert kept["what"] == "send the drawings" and kept["by"] == RAFIQ
    assert kept["voice"] == RAFIQ and kept["at"] == 800
    assert kept["line"] == "I'll send you the drawings on Monday."
    assert out["proposed"] == 1 and out["dropped"] == {}


def test_case_accents_and_punctuation_do_not_matter():
    lines = claims.sentences([said(60, 66, LUCIA, "Mañana te envío el catálogo, ¿vale?")])
    out = check({"agreements": [item("mandare il catalogo", "manana TE ENVIO el catalogo",
                                     "P3", "01:00")]}, lines)
    assert len(out["agreements"]) + len(out["mentioned"]) == 1


@pytest.mark.parametrize("quote", [
    "I'll send you the contract on Monday",           # one word nobody said
    "I'll send the drawings on Monday",               # one word left out
    "send you the drawings ... have a nice day",      # two places sewn together
])
def test_an_invented_word_is_not_a_quotation(quote):
    out = check({"agreements": [item("send the drawings", quote)]})
    assert out["agreements"] == out["mentioned"] == []
    assert out["dropped"] == {claims.NOT_SAID: 1}


@pytest.mark.parametrize("quote", ["", None, "Monday", " ".join(["word"] * 80)])
def test_no_quotation_and_a_page_of_it_are_both_refused(quote):
    out = check({"agreements": [item("send the drawings", quote)]})
    assert out["agreements"] == [] and out["dropped"] == {claims.NO_QUOTE: 1}


def test_a_quotation_across_two_voices_is_nobodys():
    out = check({"agreements": [item("send", "drawings on Monday great thank you")]})
    assert out["dropped"] == {claims.NOT_SAID: 1}


def test_a_true_quotation_at_the_wrong_minute_is_refused():
    out = check({"agreements": [item("send the drawings", "I'll send you the drawings",
                                     minute="10:00")]})
    assert out["agreements"] == [] and out["dropped"] == {claims.WRONG_MINUTE: 1}


def test_a_quotation_given_to_the_other_voice_is_refused():
    out = check({"agreements": [item("send the drawings", "I'll send you the drawings", "Ada")]})
    assert out["agreements"] == [] and out["dropped"] == {claims.WRONG_VOICE: 1}


def test_a_line_copied_with_its_stamp_and_label_is_still_that_line():
    out = check({"agreements": [item("send the drawings",
                                     "[13:20] P2: I'll send you the drawings on Monday.")]})
    assert len(out["agreements"]) == 1


# ------------------------------------------------------------------- does it commit anybody

@pytest.mark.parametrize("line", [
    "I'll send you the drawings.", "We will send you the drawings.", "Te mando los planos.",
    "Te voy a mandar los planos.", "Te lo envío mañana.", "Ti scrivo la settimana prossima.",
    "Te lo giro stasera.", "Ci penso io.", "Me encargo de los planos."])
def test_words_that_commit_whoever_says_them(line):
    lines = claims.sentences([said(0, 5, RAFIQ, line)])
    found = claims.commitment(lines, 0)
    assert found and found.kind == "promise"


@pytest.mark.parametrize("line", [
    "Send me the drawings.", "Mándame los planos.", "Manda también un correo.",
    "Scrivimi quando torni.", "Fammi sapere.", "Let me know."])
def test_words_that_ask_the_other_one(line):
    lines = claims.sentences([said(0, 5, RAFIQ, line)])
    assert claims.commitment(lines, 0).kind == "request"


@pytest.mark.parametrize("line", [
    "Let us meet on Monday.", "Quedamos el jueves.", "Nos vemos mañana a las cinco.",
    "Ci vediamo lunedì.", "Let's have lunch."])
def test_words_that_commit_both(line):
    lines = claims.sentences([said(0, 5, RAFIQ, line)])
    assert claims.commitment(lines, 0).kind == "mutual"


@pytest.mark.parametrize("line", [
    "Ci vediamo, ciao.", "Nos vemos, hasta luego.", "See you soon.",       # goodbyes
    "Vamos a imprimir lo que se necesite.", "We will never know the date.",
    "Nosotros nos encargamos de imprimirlo.", "Okay, let's do it.",
    "No te mando nada.", "Non ti scrivo più.", "¿Te mandó los planos?", "I won't send it.",
    "The ferry leaves on Monday.", "Thank you, have a nice day."])
def test_words_that_commit_nobody(line):
    lines = claims.sentences([said(0, 5, RAFIQ, line)])
    assert claims.commitment(lines, 0) is None


def test_an_offer_is_agreed_only_when_it_is_taken():
    offer = said(60, 66, LUCIA, "Si quieres te puedo dar mi tarjeta.")
    taken = claims.sentences([offer, said(66, 68, ADA, "Vale, sí.")])
    ignored = claims.sentences([offer, said(66, 70, ADA, "¿Y los planos de quién son?")])
    answer = {"agreements": [item("dare il biglietto", "te puedo dar mi tarjeta", "P3", "01:00")]}
    assert len(check(answer, taken)["agreements"]) == 1
    out = check(answer, ignored)
    assert out["agreements"] == [] and len(out["mentioned"]) == 1


def test_if_you_want_after_an_offer_is_not_a_yes():
    # "Si" opens both a yes and a condition; only the accent tells them apart.
    lines = claims.sentences([said(60, 66, LUCIA, "Te puedo dar mi tarjeta. Si buscas un barco "
                                                  "está en la web.")])
    assert claims.commitment(lines, 0) is None


def test_the_yes_next_to_a_promise_is_a_good_quotation_for_it():
    out = check({"agreements": [item("send the drawings", "Great, thank you", "Ada", "13:26")]})
    assert out["agreements"][0]["by"] == RAFIQ


def test_what_was_only_talked_about_is_not_called_agreed():
    out = check({"agreements": [item("ferries for Santa Fe", "has five ferries of ours",
                                     minute="11:00")]})
    assert out["agreements"] == [] and out["dropped"] == {}
    assert out["mentioned"][0]["line"].startswith("The Santa Fe port")


# ------------------------------------------------------------------- the model talking

STOCK = ["connettersi su LinkedIn", "inviare un'email", "un'introduzione", "un incontro",
         "un'offerta"]


def test_the_examples_of_a_prompt_are_nobodys_agreements():
    old_shape = check({"agreements": STOCK, "next_step": "Contattare Rafiq su LinkedIn."})
    assert old_shape["agreements"] == old_shape["mentioned"] == []
    assert old_shape["next_step"] is None
    assert old_shape["proposed"] == 6 and old_shape["dropped"] == {claims.NO_QUOTE: 6}


def test_a_true_line_about_something_else_does_not_carry_a_stock_agreement():
    out = check({"agreements": [item(what, "I'll send you the drawings") for what in STOCK]})
    assert out["agreements"] == out["mentioned"] == []
    assert out["dropped"] == {claims.OTHER_SUBJECT: 5}


def test_linkedin_is_kept_where_somebody_said_it():
    lines = claims.sentences([said(60, 66, LUCIA, "Te doy mi LinkedIn."), said(66, 68, ADA, "Vale.")])
    out = check({"agreements": [item("connettersi su LinkedIn", "te doy mi LinkedIn", "P3",
                                     "01:00")]}, lines)
    assert len(out["agreements"]) == 1


def test_a_name_never_said_takes_its_agreement_with_it():
    out = check({"agreements": [item("send the drawings to HarbourWorks",
                                     "I'll send you the drawings")]})
    assert out["agreements"] == [] and out["dropped"] == {claims.UNSAID_NAME: 1}


def test_a_quotation_from_another_conversation_is_refused():
    other = claims.sentences([said(900, 905, LUCIA, "Te mando el catálogo mañana.")])
    out = check({"agreements": [item("mandare il catalogo", "te mando el catálogo", "P3",
                                     "15:00")]}, FAIR)
    assert out["dropped"] == {claims.NOT_SAID: 1}
    assert len(check({"agreements": [item("mandare il catalogo", "te mando el catálogo", "P3",
                                          "15:00")]}, other)["agreements"]) == 1


def test_the_same_agreement_everywhere_needs_a_line_only_that_conversation_has():
    def talk(start, extra):
        return claims.sentences([said(start, start + 5, RAFIQ, f"I'll write to you. {extra}")])

    talks = [talk(60, "The blue ferry."), talk(600, "The red one."), talk(1200, "I'll send you "
                                                                             "the map of the bay.")]
    answers = [item("write to Ada", "I'll write to you", minute="01:00"),
               item("write to her", "I'll write to you", minute="10:00"),
               item("write and send the map", "I'll send you the map of the bay",
                    minute="20:00")]
    done = [check({"agreements": [a]}, lines) for a, lines in zip(answers, talks)]
    assert [len(d["agreements"]) for d in done] == [1, 1, 1]
    claims.drop_repeated(list(zip(talks, done)), CALLED)
    assert [len(d["agreements"]) for d in done] == [0, 0, 1]
    assert done[0]["dropped"] == {claims.REPEATED: 1}


def test_the_same_agreement_twice_with_two_lines_of_their_own_stays():
    talks = [claims.sentences([said(60, 65, RAFIQ, "I'll send you the map of the bay.")]),
             claims.sentences([said(600, 605, LUCIA, "I'll send you the map of the old port.")])]
    done = [check({"agreements": [item("send the map", "send you the map of the bay",
                                       minute="01:00")]}, talks[0]),
            check({"agreements": [item("send the map", "send you the map of the old port", "P3",
                                       "10:00")]}, talks[1])]
    claims.drop_repeated(list(zip(talks, done)), CALLED)
    assert [len(d["agreements"]) for d in done] == [1, 1]


# ------------------------------------------------------------------- owner and guest

def test_an_agreement_that_swaps_the_two_is_refused():
    out = check({"agreements": [item("Ada sends the drawings", "I'll send you the drawings")]})
    assert out["agreements"] == [] and out["dropped"] == {claims.SWAPPED: 1}


def test_the_next_step_is_something_the_owner_has_to_do():
    out = check({"next_step": item("send the drawings", "I'll send you the drawings")})
    assert out["next_step"] is None and out["dropped"] == {claims.NOT_OWNERS: 1}


@pytest.mark.parametrize("who,label,line", [
    (LUCIA, "P3", "Mándame un correo con los planos."),
    (ADA, "Ada", "I'll send you the harbour maps."),
    (LUCIA, "P3", "You can check the website every week."),
    (LUCIA, "P3", "Quedamos el jueves en el puerto.")])
def test_a_request_a_promise_and_a_piece_of_advice_are_next_steps(who, label, line):
    lines = claims.sentences([said(60, 66, who, line)])
    out = check({"next_step": item("do it", line, label, "01:00")}, lines)
    assert out["next_step"]["by"] in (ADA, "both")


def test_advice_is_not_an_agreement():
    lines = claims.sentences([said(60, 66, LUCIA, "You can check the website every week.")])
    out = check({"agreements": [item("check it", "you can check the website", "P3", "01:00")]},
                lines)
    assert out["agreements"] == [] and len(out["mentioned"]) == 1


def test_a_next_step_nobody_is_committed_to_is_only_talked_about():
    out = check({"next_step": item("ask about Santa Fe", "has five ferries of ours",
                                   minute="11:00")})
    assert out["next_step"] is None and len(out["mentioned"]) == 1


def test_a_voice_the_diarizer_was_not_sure_of_says_so():
    lines = claims.sentences([said(60, 66, RAFIQ, "I'll send you the map.", confidence=0.4)])
    out = check({"agreements": [item("send the map", "I'll send you the map", minute="01:00")]},
                lines)
    assert out["agreements"][0]["sure"] is False


# ------------------------------------------------------------------- who they are

def person(quote, who="P2", minute="10:10", **fields):
    return {"name": "", "company": "", "role": "", **fields, "quote": quote, "who": who,
            "minute": minute}


def test_somebody_who_introduces_themselves():
    out = check({"people": [person("I'm Rafiq, I'm the CTO of Lake Boats", name="Rafiq",
                                   company="Lake Boats", role="CTO")]})
    found, = out["people"]
    assert (found["name"], found["company"], found["role"]) == ("Rafiq", "Lake Boats", "CTO")
    assert found["voice"] == RAFIQ and found["said"][0]["at"] < 640


def test_a_company_from_an_example_is_nobodys_company():
    out = check({"people": [person("The Santa Fe port, imagine, has five ferries",
                                   minute="11:00", company="Santa Fe port", role="CTO")]})
    assert out["people"] == [] and out["dropped"] == {claims.NO_INTRODUCTION: 1}


def test_what_the_introduction_does_not_say_is_left_empty():
    out = check({"people": [person("I'm Rafiq, I'm the CTO of Lake Boats", name="Rafiq",
                                   company="HarbourWorks", role="Founder")]})
    found, = out["people"]
    assert (found["name"], found["company"], found["role"]) == ("Rafiq", "", "")


def test_a_company_is_matched_on_whole_words():
    lines = claims.sentences([said(60, 66, RAFIQ, "I work for Marina Orvalle.")])
    out = check({"people": [person("I work for Marina Orvalle", minute="01:00", company="ORVA")]},
                lines)
    assert out["people"] == []


def test_the_owner_is_not_one_of_the_guests():
    out = check({"people": [person("Hi, I'm Ada", "Ada", "10:00", name="Ada")]})
    assert out["people"] == [] and out["dropped"] == {claims.THE_OWNER: 1}


def test_what_the_owner_says_of_herself_is_not_given_to_a_guest():
    # One turn often holds both voices, and the owner's words come under the guest's label.
    lines = claims.sentences([said(60, 70, LUCIA, "I work at the University of Lake City.")])
    answer = {"people": [person("I work at the University of Lake City", "P3", "01:00",
                                company="University of Lake City")]}
    assert len(check(answer, lines)["people"]) == 1
    out = check(answer, lines, about_owner=claims.introductions(FAIR, ADA))
    assert out["people"] == [] and out["dropped"] == {claims.THE_OWNER: 1}


def test_somebody_introduced_by_another_needs_a_name():
    lines = claims.sentences([said(60, 70, RAFIQ, "This is my colleague Lucía, our engineer. "
                                                  "This is our stand.")])
    out = check({"people": [person("This is my colleague Lucía", minute="01:00", name="Lucía",
                                   role="engineer"),
                            person("This is our stand", minute="01:05", role="stand")]}, lines)
    found, = out["people"]
    assert found["name"] == "Lucía" and found["voice"] is None
    assert out["dropped"] == {claims.NO_INTRODUCTION: 1}


def test_a_common_word_is_not_a_name():
    lines = claims.sentences([said(60, 66, LUCIA, "Hola, soy estudiante.")])
    out = check({"people": [person("soy estudiante", "P3", "01:00", name="Estudiante")]}, lines)
    assert out["people"] == []


def test_two_sentences_of_one_voice_make_one_person():
    lines = claims.sentences([said(60, 70, LUCIA, "Hola, soy Lucía. Hoy hace calor. Trabajo en "
                                                  "Barcos Naranja.")])
    out = check({"people": [person("soy Lucía", "P3", "01:00", name="Lucía"),
                            person("Trabajo en Barcos Naranja", "P3", "01:05",
                                   company="Barcos Naranja")]}, lines)
    found, = out["people"]
    assert (found["name"], found["company"]) == ("Lucía", "Barcos Naranja")
    assert len(found["said"]) == 2


def test_a_guest_whose_voice_is_known_is_there_without_a_word_from_the_model():
    out = check({}, known={RAFIQ: "Rafiq"})
    assert [(p["name"], p["voice"]) for p in out["people"]] == [("Rafiq", RAFIQ)]
    assert out["proposed"] == 0


# ------------------------------------------------------------------- the summary, and odd answers

def test_a_name_never_said_does_not_stay_in_the_summary():
    out = check({"summary": "P2 of Lake Boats, KTL and Ferrybox.io, about APIs."},
                unheard_as="[not said]", show={RAFIQ: "Voice 2"}.get)
    assert out["summary"] == "Voice 2 of Lake Boats, [not said] and [not said], about APIs."
    assert out["unverified"] == ["KTL", "Ferrybox.io"]


def test_the_summary_does_not_bring_back_an_agreement_that_was_dropped():
    prose = "They talked about ferries. Hanno concordato di sentirsi via email."
    assert check({"summary": prose})["summary"] == "They talked about ferries."
    kept = check({"summary": prose,
                  "agreements": [item("send the drawings", "I'll send you the drawings")]})
    assert kept["summary"] == prose


@pytest.mark.parametrize("answer", [
    {"people": "nobody", "agreements": None, "next_step": []},
    {"people": [None, 3, {}], "agreements": [{}, 7, ""], "next_step": {}},
    {"summary": None}, {"agreements": {"what": "x"}}])
def test_an_answer_of_the_wrong_shape_is_an_empty_one(answer):
    out = check(answer)
    assert out["people"] == out["agreements"] == out["mentioned"] == []
    assert out["next_step"] is None and out["summary"] == ""


def test_words_said_over_and_over_are_not_counted():
    lines = claims.sentences([said(0, 9, None, "What? What? What? The blue ferry is in.")])
    assert claims.told(lines) == 5
    assert claims.told(claims.sentences([said(0, 9, None, "What? What? What?")])) == 0
