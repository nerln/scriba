"""Output formats. The one that really matters is `source`.

A source is the document you hand to something else: a colleague, a notes app, a
model with a context window. Whatever reads it reads prose, not a data structure,
so anything that is not readable text is noise. No JSON, no millisecond timestamps,
no one block per sentence. The header carries the metadata (who is there, when, how
long it runs) because that is what anyone asks about first. Then come real
conversation turns, with the name up front.

The other formats exist for tools that want them: subtitles for a video editor,
JSON for a script, plain text for grep.

The words scriba adds around what was said (headings, labels, the voice names) are in
the language of the recording, for the three languages it was written for.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import diarize
from .voices import name_key

# What the job state keeps, under "voices_missing", for a transcript whose voices could
# not be separated (Job._settle_the_missing_token). The app shows the pane that says how
# to get them for either. Until 25 December 2026 every separation took a token, so most of
# these are about the model that now comes with scriba.
NO_TOKEN, TOKEN_REFUSED = "no token", "token refused"

# --------------------------------------------------------------------------- #
# helper
# --------------------------------------------------------------------------- #

def _how_to_get_the_voices(missing: str, w: dict[str, str]) -> str:
    """Why nobody is separated in a document, and what gets the voices today.

    By the model a run would use now, and not by the reason alone: the recording was
    turned away for want of a token, and the model scriba comes with takes none.
    """
    refused = missing == TOKEN_REFUSED
    if not diarize.needs_token():
        return w["voices_run_again"].format(
            why=w["token_was_refused" if refused else "token_was_missing"])
    model = diarize.DIARIZATION_MODEL
    return w["voices_token_refused" if refused else "voices_no_token"].format(
        model=model, terms=f"https://hf.co/{model}")


def hhmmss(seconds: float, *, always_hours: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h or always_hours:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def srt_time(seconds: float) -> str:
    # Round to milliseconds first, then split. Rounding the fraction on its own
    # lets 0.9996 come out as "00:00:00,1000", a four-digit field that strict
    # subtitle parsers reject outright.
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    ms = total_ms % 1000
    h, rem = divmod(total_ms // 1000, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def vtt_time(seconds: float) -> str:
    return srt_time(seconds).replace(",", ".")


# --------------------------------------------------------------------------- #
# the words scriba writes itself
# --------------------------------------------------------------------------- #

# Headings, labels, markers and the few sentences of the source document, per
# language. What the recording said stays as it was said, so an Italian recording
# came out under "Overview" and "Participants", which read as though the document
# were in another language than its own text. Italian, Spanish and English are the
# three this was written and checked for; any other language gets English, because
# a table nobody has read in that language would be worse than a plain fallback.
#
# What is not in here on purpose: the file names (the app looks for
# "<stem> (source).md"), the JSON keys, the SRT and VTT structure, and the language
# code in the header, which is the value another program reads.
#
# A sentence is written whole in each language rather than assembled from English
# fragments, because the order of the clauses and the agreement of "is" and "are"
# differ between them. The {braces} are the only parts that vary.
_WORDS: dict[str, dict[str, str]] = {
    "en": {
        "unattributed": "Unattributed",
        "voice": "Voice {n}",
        "unidentified": "(unidentified)",
        "uncertain": "(uncertain)",
        "overview": "Overview",
        "transcript": "Transcript",
        "to_check": "Turns to check",
        "date": "Date",
        "duration": "Duration",
        "language": "Language",
        "source_file": "Source file",
        "recorded_with": "Recorded with",
        "participants": "Participants",
        "unidentified_voices": "Unidentified voices",
        "attribution": "Attribution",
        "not_transcribed": "Not transcribed",
        "note": "Note",
        "of_speech": "{name} ({share} of speech)",
        "date_from": "(from the file's {kind} time, which may not be when the "
                     "conversation happened)",
        "kind_created": "creation",
        "kind_modified": "modification",
        "kind_converted": "conversion",
        "date_from_other": "(date taken from: {source}; it may not be when the "
                           "conversation happened)",
        "unresolved_one": "A distinct person. Their name is never spoken in the "
                          "recording. Do not guess who they are.",
        "unresolved_many": "Distinct people. Their names are never spoken in the "
                           "recording. Do not guess who they are.",
        "attribution_one": "{n} of {total} turns is marked *{marker}*.",
        "attribution_many": "{n} of {total} turns are marked *{marker}*.",
        "attribution_rest": "The words are transcribed; which of the speakers said "
                            "them is a guess, usually where two people talk over each "
                            "other. Do not attribute a quote from those turns to a "
                            "named person.",
        "missing": "{missing} of the {speech} of speech in this recording produced "
                   "no text. Do not read the absence of a topic as evidence it was "
                   "never raised.",
        "missing_where": "Listen to it at {where}.",
        "missing_where_longest": "The longest, in time order: {where}. The transcript "
                                 "marks every one of {floor} or more.",
        "gap": "somebody speaks, nothing was transcribed",
        "no_word_times": "The words have no times of their own in this transcript, so "
                         "speech left out inside a line is not counted.",
        "not_counted": "Whether speech was left out is not known here: counting it "
                       "takes the separation of the voices.",
        "older_recipe": "This transcript was made by an earlier version of scriba, "
                        "which left out more speech than the current one.",
        "again": "Transcribe the recording again.",
        "not_separated": "the voices were not separated, so nothing here says who is "
                         "speaking. To know, run the recording again with the "
                         "separation of voices on.",
        "attribution_crowded": "{n} of {total} turns are marked *{marker}*, too many for "
                               "the mark to mean much. The words are transcribed; before "
                               "quoting anybody, check in the audio who said them. The "
                               "{shown} most worth hearing are listed at the end.",
        "voices": "Voices",
        "voices_run_again": "not separated. When this recording was transcribed that took a "
                            "Hugging Face token, and {why}, so no line says who is "
                            "speaking. scriba no longer needs one: run the recording again "
                            "and the voices are separated. There is nothing to set up, and "
                            "the words are not transcribed a second time.",
        "token_was_missing": "there was none",
        "token_was_refused": "Hugging Face refused it",
        "voices_no_token": "not separated. The model chosen for the voices, {model}, needs a "
                           "Hugging Face token and there was none, so no line says who is "
                           "speaking. To get the voices, add the token (in a terminal: "
                           "`scriba token hf_...`) and run the recording again. The words "
                           "are not transcribed a second time.",
        "voices_token_refused": "not separated. Hugging Face refused the token for the model "
                                "chosen for the voices, so no line says who is speaking. "
                                "Either the token is no longer valid, or its account has not "
                                "accepted the terms at {terms}. Accept them, or set a new "
                                "token (in a terminal: `scriba token hf_...`), and run the "
                                "recording again. The words are not transcribed a second "
                                "time.",
        "names_not_carried": "Names without a voice",
        "names_not_carried_one": "{names}. A name given to a voice of an earlier run, and "
                                 "not clearly that of any voice here. To put it back, give "
                                 "it to the right voice.",
        "names_not_carried_many": "{names}. Names given to the voices of an earlier run, "
                                  "and not clearly those of any voice here. To put one "
                                  "back, give it to the right voice.",
        "whole_lines": "Each line went whole to the voice that speaks most in it, and "
                       "may hold more than one person.",
        "language_doubt": "(not sure, the model was guessing. If it is wrong, so are "
                          "the words: transcribe the recording again and say which "
                          "language it is)",
        "language_doubt_or": "(not sure, it could be {others}. If it is wrong, so are "
                             "the words: transcribe the recording again and say which "
                             "language it is)",
        "language_parts": "(with stretches in another language, {codes}: the "
                          "transcript says where)",
        "foreign": "{start} to {end}: this stretch was said in another language "
                   "({code}) and what follows is a translation",
        "foreign_file": "the words as they were said are in {file}",
        "note_text": "this is automatic speech recognition. Figures, dates and proper "
                     "names are the parts it gets wrong most often, and they are "
                     "worth checking against the audio before relying on them.",
        "to_check_intro": "Speaker attribution is weakest here. The timestamps are "
                          "for going back to the audio.",
        "to_check_worst": "The {shown} most worth hearing of the {n} marked turns. The "
                          "timestamps are for going back to the audio.",
    },
    "it": {
        "unattributed": "Non attribuito",
        "voice": "Voce {n}",
        "unidentified": "(non identificata)",
        "uncertain": "(attribuzione incerta)",
        "overview": "Panoramica",
        "transcript": "Trascrizione",
        "to_check": "Turni da verificare",
        "date": "Data",
        "duration": "Durata",
        "language": "Lingua",
        "source_file": "File di origine",
        "recorded_with": "Registrato con",
        "participants": "Partecipanti",
        "unidentified_voices": "Voci non identificate",
        "attribution": "Attribuzione",
        "not_transcribed": "Non trascritto",
        "note": "Nota",
        "of_speech": "{name} ({share} di parlato)",
        "date_from": "(dall'ora di {kind} del file, che può non coincidere con il "
                     "momento della conversazione)",
        "kind_created": "creazione",
        "kind_modified": "modifica",
        "kind_converted": "conversione",
        "date_from_other": "(data ricavata da: {source}; può non coincidere con il "
                           "momento della conversazione)",
        "unresolved_one": "Una persona distinta. Il suo nome non viene mai pronunciato "
                          "nella registrazione. Non indovinare chi sia.",
        "unresolved_many": "Persone distinte. I loro nomi non vengono mai pronunciati "
                           "nella registrazione. Non indovinare chi siano.",
        "attribution_one": "{n} turno su {total} è segnato come *{marker}*.",
        "attribution_many": "{n} turni su {total} sono segnati come *{marker}*.",
        "attribution_rest": "Le parole sono trascritte; chi le abbia dette è un'ipotesi, "
                            "di solito dove due persone parlano una sopra l'altra. Non "
                            "attribuire una citazione di quei turni a una persona con "
                            "nome.",
        "missing": "{missing} dei {speech} di parlato di questa registrazione non "
                   "hanno prodotto testo. Non leggere l'assenza di un argomento come "
                   "prova che non sia mai stato affrontato.",
        "missing_where": "Da riascoltare a {where}.",
        "missing_where_longest": "I più lunghi, in ordine di tempo: {where}. La "
                                 "trascrizione segna tutti quelli da {floor} in su.",
        "gap": "qualcuno parla, non è stato trascritto nulla",
        "no_word_times": "In questa trascrizione le parole non hanno un orario proprio, "
                         "quindi il parlato lasciato fuori dentro una riga non è "
                         "contato.",
        "not_counted": "Qui non si sa se sia rimasto fuori del parlato: per contarlo "
                       "serve la separazione delle voci.",
        "older_recipe": "Questa trascrizione è stata fatta da una versione precedente "
                        "di scriba, che lasciava fuori più parlato di quella attuale.",
        "again": "Conviene ritrascrivere la registrazione.",
        "not_separated": "le voci non sono state separate, quindi qui niente dice chi "
                         "parla. Per saperlo, rilancia la registrazione con la "
                         "separazione delle voci attiva.",
        "attribution_crowded": "{n} turni su {total} sono segnati come *{marker}*, troppi "
                               "perché il segno voglia dire molto. Le parole sono "
                               "trascritte; prima di citare qualcuno, controlla "
                               "sull'audio chi le ha dette. I {shown} che più conviene "
                               "riascoltare sono in fondo.",
        "voices": "Voci",
        "voices_run_again": "non separate. Quando la registrazione è stata trascritta "
                            "serviva un token di Hugging Face, che {why}, quindi nessuna "
                            "riga dice chi parla. Adesso non serve più: lancia di nuovo la "
                            "registrazione e le voci vengono separate. Non c'è niente da "
                            "configurare, e le parole non vengono trascritte una seconda "
                            "volta.",
        "token_was_missing": "mancava",
        "token_was_refused": "Hugging Face ha rifiutato",
        "voices_no_token": "non separate. Il modello scelto per le voci, {model}, chiede un "
                           "token di Hugging Face, che mancava, quindi nessuna riga dice chi "
                           "parla. Per avere le voci, aggiungi il token (da terminale: "
                           "`scriba token hf_...`) e lancia di nuovo la registrazione. Le "
                           "parole non vengono trascritte una seconda volta.",
        "voices_token_refused": "non separate. Hugging Face ha rifiutato il token per il "
                                "modello scelto per le voci, quindi nessuna riga dice chi "
                                "parla. O il token non è più valido, o il suo account non ha "
                                "accettato le condizioni su {terms}. Accettale, o imposta un "
                                "token nuovo (da terminale: `scriba token hf_...`), e lancia "
                                "di nuovo la registrazione. Le parole non vengono trascritte "
                                "una seconda volta.",
        "names_not_carried": "Nomi senza una voce",
        "names_not_carried_one": "{names}. Un nome dato a una voce della trascrizione "
                                 "precedente, e che ora non è con certezza di nessuna delle "
                                 "voci. Per rimetterlo, scrivilo sulla voce giusta.",
        "names_not_carried_many": "{names}. Nomi dati alle voci della trascrizione "
                                  "precedente, e che ora non sono con certezza di nessuna delle "
                                  "voci. Per rimetterne uno, scrivilo sulla voce giusta.",
        "whole_lines": "Ogni riga è andata intera alla voce che vi parla di più, e può "
                       "contenere più di una persona.",
        "language_doubt": "(non è sicura, il modello tirava a indovinare. Se è "
                          "sbagliata lo sono anche le parole: ritrascrivi la "
                          "registrazione indicando la lingua)",
        "language_doubt_or": "(non è sicura, potrebbe essere {others}. Se è sbagliata "
                             "lo sono anche le parole: ritrascrivi la registrazione "
                             "indicando la lingua)",
        "language_parts": "(con tratti in un'altra lingua, {codes}: la trascrizione "
                          "dice dove)",
        "foreign": "da {start} a {end}: questo tratto è stato detto in un'altra lingua "
                   "({code}) e quella che segue è una traduzione",
        "foreign_file": "le parole come sono state dette sono in {file}",
        "note_text": "questo è riconoscimento vocale automatico. Cifre, date e nomi "
                     "propri sono le parti che sbaglia più spesso, e conviene "
                     "controllarli sull'audio prima di fidarsene.",
        "to_check_intro": "L'attribuzione dei parlanti è più debole qui. I timestamp "
                          "servono per tornare all'audio.",
        "to_check_worst": "I {shown} che più conviene riascoltare dei {n} turni "
                          "segnati. I timestamp servono per tornare all'audio.",
    },
    "es": {
        "unattributed": "Sin atribuir",
        "voice": "Voz {n}",
        "unidentified": "(no identificada)",
        "uncertain": "(atribución incierta)",
        "overview": "Visión general",
        "transcript": "Transcripción",
        "to_check": "Turnos por revisar",
        "date": "Fecha",
        "duration": "Duración",
        "language": "Idioma",
        "source_file": "Archivo de origen",
        "recorded_with": "Grabado con",
        "participants": "Participantes",
        "unidentified_voices": "Voces no identificadas",
        "attribution": "Atribución",
        "not_transcribed": "No transcrito",
        "note": "Nota",
        "of_speech": "{name} ({share} de habla)",
        "date_from": "(de la hora de {kind} del archivo, que puede no coincidir con "
                     "el momento de la conversación)",
        "kind_created": "creación",
        "kind_modified": "modificación",
        "kind_converted": "conversión",
        "date_from_other": "(fecha obtenida de: {source}; puede no coincidir con el "
                           "momento de la conversación)",
        "unresolved_one": "Una persona distinta. Su nombre no se dice nunca en la "
                          "grabación. No adivines quién es.",
        "unresolved_many": "Personas distintas. Sus nombres no se dicen nunca en la "
                           "grabación. No adivines quiénes son.",
        "attribution_one": "{n} turno de {total} está marcado como *{marker}*.",
        "attribution_many": "{n} turnos de {total} están marcados como *{marker}*.",
        "attribution_rest": "Las palabras están transcritas; quién las dijo es una "
                            "conjetura, normalmente donde dos personas hablan a la "
                            "vez. No atribuyas una cita de esos turnos a una persona "
                            "con nombre.",
        "missing": "{missing} de los {speech} de habla de esta grabación no "
                   "produjeron texto. No interpretes la ausencia de un tema como "
                   "prueba de que nunca se planteó.",
        "missing_where": "Conviene escuchar en {where}.",
        "missing_where_longest": "Los más largos, en orden de tiempo: {where}. La "
                                 "transcripción marca todos los de {floor} o más.",
        "gap": "alguien habla, no se transcribió nada",
        "no_word_times": "En esta transcripción las palabras no tienen hora propia, así "
                         "que el habla que quedó fuera dentro de una línea no se "
                         "cuenta.",
        "not_counted": "Aquí no se sabe si quedó habla fuera: para contarla hace falta "
                       "la separación de voces.",
        "older_recipe": "Esta transcripción la hizo una versión anterior de scriba, que "
                        "dejaba fuera más habla que la actual.",
        "again": "Conviene volver a transcribir la grabación.",
        "not_separated": "las voces no se separaron, así que aquí nada dice quién "
                         "habla. Para saberlo, vuelve a procesar la grabación con la "
                         "separación de voces activada.",
        "attribution_crowded": "{n} turnos de {total} están marcados como *{marker}*, "
                               "demasiados para que la marca diga mucho. Las palabras "
                               "están transcritas; antes de citar a alguien, comprueba en "
                               "el audio quién las dijo. Los {shown} que más conviene "
                               "escuchar están al final.",
        "voices": "Voces",
        "voices_run_again": "sin separar. Cuando se transcribió la grabación hacía falta un "
                            "token de Hugging Face, que {why}, así que ninguna línea dice "
                            "quién habla. Ahora ya no hace falta: vuelve a lanzar la "
                            "grabación y las voces se separan. No hay nada que configurar, "
                            "y las palabras no se transcriben otra vez.",
        "token_was_missing": "faltaba",
        "token_was_refused": "Hugging Face rechazó",
        "voices_no_token": "sin separar. El modelo elegido para las voces, {model}, pide un "
                           "token de Hugging Face, que faltaba, así que ninguna línea dice "
                           "quién habla. Para tener las voces, añade el token (en un "
                           "terminal: `scriba token hf_...`) y vuelve a lanzar la grabación. "
                           "Las palabras no se transcriben otra vez.",
        "voices_token_refused": "sin separar. Hugging Face rechazó el token para el modelo "
                                "elegido para las voces, así que ninguna línea dice quién "
                                "habla. O el token ya no es válido, o su cuenta no ha "
                                "aceptado las condiciones en {terms}. Acéptalas, o pon un "
                                "token nuevo (en un terminal: `scriba token hf_...`), y "
                                "vuelve a lanzar la grabación. Las palabras no se "
                                "transcriben otra vez.",
        "names_not_carried": "Nombres sin una voz",
        "names_not_carried_one": "{names}. Un nombre dado a una voz de la transcripción "
                                 "anterior, y que ahora no es con certeza el de ninguna. Para "
                                 "recuperarlo, escríbelo en la voz correcta.",
        "names_not_carried_many": "{names}. Nombres dados a las voces de la transcripción "
                                  "anterior, y que ahora no son con certeza los de ninguna. "
                                  "Para recuperar uno, escríbelo en la voz correcta.",
        "whole_lines": "Cada línea fue entera a la voz que más habla en ella, y puede "
                       "contener a más de una persona.",
        "language_doubt": "(no es seguro, el modelo iba a ciegas. Si está mal, también "
                          "lo están las palabras: vuelve a transcribir la grabación "
                          "indicando el idioma)",
        "language_doubt_or": "(no es seguro, podría ser {others}. Si está mal, también "
                             "lo están las palabras: vuelve a transcribir la grabación "
                             "indicando el idioma)",
        "language_parts": "(con tramos en otro idioma, {codes}: la transcripción dice "
                          "dónde)",
        "foreign": "de {start} a {end}: este tramo se dijo en otro idioma ({code}) y lo "
                   "que sigue es una traducción",
        "foreign_file": "las palabras tal como se dijeron están en {file}",
        "note_text": "esto es reconocimiento automático del habla. Las cifras, las "
                     "fechas y los nombres propios son lo que más suele fallar, y "
                     "conviene comprobarlos con el audio antes de fiarse de ellos.",
        "to_check_intro": "La atribución de hablantes es más débil aquí. Las marcas "
                          "de tiempo sirven para volver al audio.",
        "to_check_worst": "Los {shown} que más conviene escuchar de los {n} turnos "
                          "marcados. Las marcas de tiempo sirven para volver al audio.",
    },
}

# The values the job state keeps for where the date came from (audio.recorded_at),
# mapped to the words that say it. "recorded" is the recorder's own stamp and never
# reaches this: only what may be the date of a copy is explained.
FILE_TIME_KINDS = {"file created": "kind_created", "file modified": "kind_modified",
                   "file converted": "kind_converted"}


def words(language: str | None) -> dict[str, str]:
    """The table for a language: Italian, Spanish or English, English for any other.

    Reads what the job state holds and what a person types: case is ignored and a
    region is dropped, so "IT" and "es-MX" find their table. "auto" and an empty
    string are not languages and fall to English like any unknown code.
    """
    code = (language or "").strip().lower().replace("_", "-").split("-")[0]
    return _WORDS.get(code, _WORDS["en"])


def display(speaker: str | None, names: dict[str, str] | None,
            language: str = "en") -> str:
    w = words(language)
    if speaker is None:
        return w["unattributed"]
    if names and speaker in names:
        return names[speaker]
    # SPEAKER_00 -> "Voice 1". pyannote counts from zero and pads with a leading
    # zero. Nobody reading a document needs either, so we count from one.
    if speaker.startswith("SPEAKER_"):
        try:
            return w["voice"].format(n=int(speaker.removeprefix("SPEAKER_")) + 1)
        except ValueError:
            pass
    return speaker


# --------------------------------------------------------------------------- #
# source
# --------------------------------------------------------------------------- #

# Seconds of missing speech below which the page says nothing about it.
MISSING_FROM = 5.0
# A missing place this long gets a line of its own in the transcript, where it is.
#
# Measured on the 41 jobs of one library, most of them read by a second engine too. Under
# three seconds it heard two words or more in 71% of the places, about four words each.
# From five seconds up it heard them in 92% and more, nine words and up, which is a
# sentence. Those places are half of all and hold four fifths of the missing seconds.
MARK_FROM = 5
# Missing stretches with a pause this long between them, and no words, are one place.
SAME_PLACE = 10.0
# How many places or turns the page lists for somebody to go and hear. Longer lists
# were copies of the document, and nobody opened the audio for any of it.
SHOWN = 10


def length(seconds: float) -> str:
    """A stretch of time as it is said: "18 s", "2 min 5 s". Reads the same in all three."""
    total = int(round(max(0.0, float(seconds))))
    if total < 60:
        return f"{total} s"
    return f"{total // 60} min {total % 60} s" if total % 60 else f"{total // 60} min"


def missing_places(gaps: Iterable[Iterable[float]] | None,
                   turns: list[dict]) -> list[tuple[float, float]]:
    """Where speech is missing from the transcript, as (start, seconds of speech), in order.

    The diarizer cuts at every breath, so a minute nobody transcribed arrives as a
    handful of gaps. With only a pause between them and no words they are one place to
    go and listen to, and one line in the transcript.
    """
    spoken = [(float(t["start"]), float(t.get("end", t["start"]))) for t in turns]
    places: list[list[float]] = []              # start, end, seconds of speech
    for a, b in sorted((float(a), float(b)) for a, b in gaps or []):
        if (places and a - places[-1][1] <= SAME_PLACE
                and not any(s < a and e > places[-1][1] for s, e in spoken)):
            places[-1][1] = b
            places[-1][2] += b - a
        else:
            places.append([a, b, b - a])
    return [(a, seconds) for a, _, seconds in places]


def _worth_hearing(turns: list[dict]) -> list[dict]:
    """The turns to hear first, in the order they were said: the most speech in doubt.

    By confidence alone the first ten were a "Gracias" each. A turn that already says it
    is nobody's comes last: there is no name on it to be wrong.
    """
    def in_doubt(t: dict) -> tuple[bool, float]:
        seconds = float(t.get("end", t["start"])) - float(t["start"])
        return bool(t.get("speaker")), (1.0 - float(t.get("confidence", 1.0))) * seconds

    return sorted(sorted(turns, key=in_doubt, reverse=True)[:SHOWN],
                  key=lambda t: float(t["start"]))


def source_doc(
    turns: list[dict],
    *,
    title: str,
    names: dict[str, str] | None = None,
    recorded: datetime | None = None,
    duration: float = 0.0,
    language: str = "en",
    source_file: str = "",
    speaker_stats: dict[str, float] | None = None,
    unresolved: list[str] | None = None,
    recorded_source: str = "",
    device: str = "",
    untranscribed_seconds: float = 0.0,
    speech_seconds: float = 0.0,
    untranscribed_gaps: list[list[float]] | None = None,
    uncertain_below: float = 0.8,
    language_doubt: list[str] | None = None,
    other_languages: list[dict[str, Any]] | None = None,
    word_level: bool | None = None,
    older_recipe: bool = False,
    voices_missing: str = "",
    names_not_carried: list[str] | None = None,
) -> str:
    names = names or {}
    # `language` is both the value the header shows and the language the document
    # is written in, and one nobody gave is English like any other the table does not
    # know. `unresolved` arrives already rendered by display(), in the same language,
    # so the voices it lists read the way the transcript below names them.
    w = words(language)
    lines: list[str] = []

    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"## {w['overview']}")
    lines.append("")
    if recorded:
        stamp = recorded.strftime("%Y-%m-%d %H:%M")
        # Say where the date came from. Only "recorded" is the time the recorder
        # wrote down; the others are the filesystem's guess, and an exported voice
        # memo carries the timestamp of the export rather than of the conversation.
        if recorded_source and recorded_source != "recorded":
            # The state keeps "file created" and "file modified", which already say
            # "file": put into "the file's {kind} time" they read "the file's file
            # created time". The table has the one word that fits the sentence. A
            # source this module has no word for is written as it came, in a
            # sentence of its own, since no kind of "time" can be assumed for it.
            if recorded_source in FILE_TIME_KINDS:
                sentence = w["date_from"].format(
                    kind=w[FILE_TIME_KINDS[recorded_source]])
            else:
                sentence = w["date_from_other"].format(source=recorded_source)
            lines.append(f"- **{w['date']}**: {stamp} " + sentence)
        else:
            lines.append(f"- **{w['date']}**: {stamp}")
    lines.append(f"- **{w['duration']}**: {hhmmss(duration, always_hours=True)}")
    spoken = language
    if other_languages:
        # The whole recording was put to one vote and then heard piece by piece, which
        # answers the doubt the vote left.
        codes = ", ".join(dict.fromkeys(s["language"] for s in other_languages))
        spoken += " " + w["language_parts"].format(codes=codes)
    elif language_doubt:
        spoken += " " + w["language_doubt_or"].format(others=", ".join(language_doubt))
    elif language_doubt is not None:
        spoken += " " + w["language_doubt"]
    lines.append(f"- **{w['language']}**: {spoken}")
    if source_file:
        lines.append(f"- **{w['source_file']}**: {source_file}")
    if device:
        lines.append(f"- **{w['recorded_with']}**: {device}")

    # By name and not by label: one person the diarizer split in two was listed twice,
    # each time with part of what they said. "Jose" on one voice and "José" on the other
    # are one person too, under the first spelling.
    shares: dict[str, float | None] = {}
    spelled: dict[str, str] = {}
    for spk in sorted({t["speaker"] for t in turns if t.get("speaker")}):
        nome = display(spk, names, language)
        nome = spelled.setdefault(name_key(nome), nome)
        share = (speaker_stats or {}).get(spk)
        known = shares.setdefault(nome, None)
        if share is not None:
            shares[nome] = (known or 0.0) + float(share)
    partecipanti = [nome if share is None else
                    w["of_speech"].format(name=nome, share=hhmmss(share))
                    for nome, share in shares.items()]
    if partecipanti:
        lines.append(f"- **{w['participants']}**: {', '.join(partecipanti)}")
    if unresolved:
        # Stating the uncertainty inside the source is the whole point: leave it out
        # and whatever reads the file treats "Voice 2" as an identified person.
        chi = ", ".join(sorted(unresolved))
        sentence = w["unresolved_many" if len(unresolved) > 1 else "unresolved_one"]
        lines.append(f"- **{w['unidentified_voices']}**: {chi}. {sentence}")
    if names_not_carried:
        sentence = w["names_not_carried_many" if len(names_not_carried) > 1 else
                     "names_not_carried_one"].format(names=", ".join(names_not_carried))
        lines.append(f"- **{w['names_not_carried']}**: {sentence}")
    if voices_missing:
        lines.append(f"- **{w['voices']}**: {_how_to_get_the_voices(voices_missing, w)}")
    shaky = [t for t in turns if float(t.get("confidence", 1.0)) < uncertain_below]
    # Past a quarter of the turns the mark stops picking anything out, and the list at the
    # end was most of the document over again. What is left to say is said once. It does
    # not say that the voices were separated badly: pauses and overlaps lower the figure
    # too, and on three recordings with a third to a half of the turns marked, two
    # different diarizations disagreed on 1 to 6 turns in a hundred.
    crowded = len(shaky) > SHOWN and len(shaky) * 4 > len(turns)
    separated = not turns or any(t.get("speaker") for t in turns)
    who_said = []
    if not separated:
        if not voices_missing:      # said above, with the reason and what to do
            who_said.append(w["not_separated"])
    elif crowded:
        who_said.append(w["attribution_crowded"].format(
            n=len(shaky), total=len(turns), marker=w["uncertain"], shown=SHOWN))
    elif shaky:
        who_said.append(w["attribution_many" if len(shaky) != 1 else "attribution_one"].format(
            n=len(shaky), total=len(turns), marker=w["uncertain"]) + " " + w["attribution_rest"])
    if separated and turns and word_level is False:
        who_said.append(w["whole_lines"])
    if who_said:
        lines.append(f"- **{w['attribution']}**: {' '.join(who_said)}")

    # Say what is not here, and say where. A transcript reads as complete whatever it
    # leaves out, and somebody reading it a month later has no way to tell. The
    # timestamps are the point: they turn "something is missing" into a place to go and
    # listen.
    missing, speech = float(untranscribed_seconds or 0.0), float(speech_seconds or 0.0)
    places = missing_places(untranscribed_gaps, turns)
    left_out = []
    if missing >= MISSING_FROM:
        left_out.append(w["missing"].format(missing=hhmmss(missing), speech=hhmmss(speech)))
        longest = sorted(sorted(places, key=lambda p: -p[1])[:SHOWN])
        if longest:
            where = ", ".join(f"{hhmmss(a)} ({length(s)})" for a, s in longest)
            left_out.append(w["missing_where_longest" if len(places) > SHOWN else "missing_where"]
                            .format(where=where, floor=length(MARK_FROM)))
    if turns and not separated and speech <= 0:
        left_out.append(w["not_counted"])
    if turns and word_level is False:
        left_out.append(w["no_word_times"])
    # Only beside a reason to do it again: a short memo with nothing missing is as good
    # as it was the day it was made, whatever made it.
    if older_recipe and turns and (left_out or speech <= 0):
        left_out.append(w["older_recipe"])
    if turns and (word_level is False or w["older_recipe"] in left_out):
        left_out.append(w["again"])
    if left_out:
        lines.append(f"- **{w['not_transcribed']}**: {' '.join(left_out)}")
    lines.append(f"- **{w['note']}**: {w['note_text']}")
    lines.append("")
    lines.append(f"## {w['transcript']}")
    lines.append("")

    # What the transcript cannot say for itself, each at its place: where speech is
    # missing, and where another language was translated. A second of slack for the
    # languages, because the turns of a stretch may start a breath before it.
    notes = [(a, f"{hhmmss(a)}, {length(s)}: {w['gap']}") for a, s in places
             if missing >= MISSING_FROM and round(s) >= MARK_FROM]
    for part in other_languages or []:
        text = w["foreign"].format(start=hhmmss(part["start"]), end=hhmmss(part["end"]),
                                   code=part["language"])
        if part.get("file"):
            text += "; " + w["foreign_file"].format(file=part["file"])
        notes.append((float(part["start"]) - 1.0, text))
    notes.sort()

    # Every block has a blank line before it. Without one, Markdown runs two lines of the
    # same speaker into one paragraph, and the second time stamp lands mid-sentence.
    for t in turns:
        while notes and notes[0][0] <= float(t["start"]):
            lines += ["", f"*[{notes.pop(0)[1]}]*"]
        nome = display(t.get("speaker"), names, language)
        stamp = hhmmss(t["start"])
        # Repeat the caveat on the line itself. The header says which voices went
        # unidentified, and by the middle of a long document that header is far away.
        # A model quoting a line reads the line, not the preamble.
        if t.get("speaker") and t["speaker"] not in names:
            nome = f"{nome} {w['unidentified']}"
        if float(t.get("confidence", 1.0)) < uncertain_below:
            nome = f"{nome} {w['uncertain']}"
        lines += ["", f"**{nome}** [{stamp}]: {t['text'].strip()}"]
    for _, text in notes:
        lines += ["", f"*[{text}]*"]

    if shaky:
        lines.append("")
        lines.append(f"## {w['to_check']}")
        lines.append("")
        lines.append(w["to_check_worst"].format(shown=SHOWN, n=len(shaky)) if crowded
                     else w["to_check_intro"])
        lines.append("")
        for t in _worth_hearing(shaky) if crowded else shaky:
            who = display(t.get("speaker"), names, language)
            # Same rule as the transcript. A quote lifted from this list without
            # the marker reads as though "Voice 2" were somebody identified.
            if t.get("speaker") and t["speaker"] not in names:
                who = f"{who} {w['unidentified']}"
            snippet = t["text"].strip()
            if len(snippet) > 90:
                snippet = snippet[:90].rstrip() + "…"
            lines.append(f"- [{hhmmss(t['start'])}] {who}: {snippet}")

    lines.append("")
    return "\n".join(lines).replace("\n\n\n", "\n\n")


# --------------------------------------------------------------------------- #
# other formats
# --------------------------------------------------------------------------- #

def markdown(turns: list[dict], *, names: dict[str, str] | None = None,
             language: str = "en") -> str:
    return "\n\n".join(
        f"**{display(t.get('speaker'), names, language)}** [{hhmmss(t['start'])}]  \n"
        f"{t['text'].strip()}"
        for t in turns
    ) + "\n"


def plain(turns: list[dict], *, names: dict[str, str] | None = None,
          language: str = "en") -> str:
    return "\n".join(
        f"{display(t.get('speaker'), names, language)}: {t['text'].strip()}"
        for t in turns
    ) + "\n"


def _voiced(segments: list[dict]) -> bool:
    """Whether any subtitle has somebody to name.

    When none has, the voices were not separated, and "Unattributed" in front of every
    line of a film says nothing and takes the room of the words. One line that is
    nobody's among others that are somebody's is another matter, and says so.
    """
    return any(seg.get("speaker") for seg in segments)


def srt(segments: list[dict], *, names: dict[str, str] | None = None,
        language: str = "en") -> str:
    out = []
    voiced = _voiced(segments)
    # Counted over what is written, not over what was offered. Numbering the
    # source segments and then skipping the empty ones leaves holes in the
    # sequence, which strict parsers treat as a damaged file.
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        who = f"[{display(seg.get('speaker'), names, language)}] " if voiced else ""
        out.append(f"{len(out) + 1}\n{srt_time(seg['start'])} --> "
                   f"{srt_time(seg['end'])}\n{who}{text}\n")
    return "\n".join(out)


def vtt(segments: list[dict], *, names: dict[str, str] | None = None,
        language: str = "en") -> str:
    out = ["WEBVTT", ""]
    voiced = _voiced(segments)
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        who = f"<v {display(seg.get('speaker'), names, language)}>" if voiced else ""
        out.append(f"{vtt_time(seg['start'])} --> {vtt_time(seg['end'])}")
        out.append(f"{who}{text}")
        out.append("")
    return "\n".join(out)


def payload_json(
    *,
    meta: dict[str, Any],
    segments: list[dict],
    turns: list[dict],
    names: dict[str, str],
    matches: list[dict],
) -> str:
    return json.dumps(
        {"meta": meta, "names": names, "speaker_matches": matches,
         "turns": turns, "segments": segments},
        indent=2, ensure_ascii=False,
    )


# Every file this module writes, in one place. _sweep needs to know what a stale
# output looks like, and a second list would drift from the first.
FILENAMES = {
    "source": "{stem} (source).md",
    "md": "{stem}.md",
    "txt": "{stem}.txt",
    "srt": "{stem}.srt",
    "vtt": "{stem}.vtt",
    "json": "{stem}.json",
}


def _sweep(outdir: Path, stem: str, formats: Iterable[str]) -> None:
    """Delete outputs for this recording that no longer correspond to a format.

    Only files this module could have written are considered, and only for this
    stem: the output folder belongs to one job, but people do drop things in it.
    """
    wanted = {FILENAMES[f].format(stem=stem) for f in formats if f in FILENAMES}
    # Every name this module could have written for this stem, minus the ones it
    # is about to write. Matching on the suffix instead was close enough to work
    # and wrong: with a stem like "Nota vocale 2026-03-04" it also matched the
    # user's own "Nota vocale 2026-03-04 appunti.md" and deleted it. Globbing was
    # the same mistake from the other side, since a stem containing [ or ] reads
    # as a character class and quietly matches nothing at all.
    for pattern in FILENAMES.values():
        name = pattern.format(stem=stem)
        if name in wanted:
            continue
        stale = outdir / name
        if stale.is_file():
            stale.unlink()


def write_all(
    outdir: Path,
    stem: str,
    formats: Iterable[str],
    *,
    turns: list[dict],
    segments: list[dict],
    names: dict[str, str],
    meta: dict[str, Any],
    matches: list[dict],
) -> list[Path]:
    # Check the names before touching the folder. This used to sweep, write what
    # it understood and raise afterwards, which left a half-updated folder and
    # deleted the previous file for the format that was misspelled, after the
    # transcription had already been paid for.
    formats = list(formats)
    unknown = [f for f in formats if f not in FILENAMES]
    if unknown:
        raise ValueError(
            f"unknown output format {unknown[0]!r}. A typo here used to cost one "
            "file with no warning, after the transcription had already run.")

    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    # One language for every file of the job, so the same voice carries the same
    # label in the document, the subtitles and the plain text.
    language = meta.get("language", "it")

    # write_all only ever writes. If the name of a format ever changes again, the
    # old file stays in the folder next to the new one and there is no telling the
    # stale copy from the fresh one. Sweep anything matching this stem that we are
    # not about to write.
    _sweep(outdir, stem, formats)

    for fmt in formats:
        if fmt == "source":
            path = outdir / FILENAMES["source"].format(stem=stem)
            path.write_text(source_doc(
                turns,
                title=meta.get("title", stem),
                names=names,
                recorded=meta.get("recorded"),
                duration=meta.get("duration", 0.0),
                language=language,
                source_file=meta.get("source_file", ""),
                speaker_stats=meta.get("speaker_stats"),
                unresolved=meta.get("unresolved"),
                recorded_source=meta.get("recorded_source", ""),
                device=meta.get("device", ""),
                untranscribed_seconds=meta.get("untranscribed_seconds", 0.0),
                speech_seconds=meta.get("speech_seconds", 0.0),
                untranscribed_gaps=meta.get("untranscribed_gaps"),
                language_doubt=meta.get("language_doubt"),
                other_languages=meta.get("other_languages"),
                word_level=meta.get("word_level"),
                older_recipe=bool(meta.get("older_recipe")),
                voices_missing=meta.get("voices_missing") or "",
                names_not_carried=meta.get("names_not_carried"),
            ))
        elif fmt == "md":
            path = outdir / FILENAMES["md"].format(stem=stem)
            path.write_text(markdown(turns, names=names, language=language))
        elif fmt == "txt":
            path = outdir / FILENAMES["txt"].format(stem=stem)
            path.write_text(plain(turns, names=names, language=language))
        elif fmt == "srt":
            path = outdir / FILENAMES["srt"].format(stem=stem)
            path.write_text(srt(segments, names=names, language=language))
        elif fmt == "vtt":
            path = outdir / FILENAMES["vtt"].format(stem=stem)
            path.write_text(vtt(segments, names=names, language=language))
        elif fmt == "json":
            path = outdir / FILENAMES["json"].format(stem=stem)
            path.write_text(payload_json(meta={k: (v.isoformat() if isinstance(v, datetime) else v)
                                                for k, v in meta.items()},
                                         segments=segments, turns=turns,
                                         names=names, matches=matches))
        written.append(path)
    return written
