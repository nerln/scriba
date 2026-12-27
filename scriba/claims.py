"""What a model says came of a conversation, held against the words that were said.

A small local model asked for the agreements of a conversation finds some whether there
were any or not. The first prompt named five of them as examples, and on the first long
recording most conversations came back with those five, in that order, about people who
had never said any of it. Somebody who reads that the next morning acts on it.

So the model is asked for the line each claim rests on, and this module looks for that
line. An agreement, a next step, a name, a company or a role is kept when its quotation
is in this conversation word for word, at the minute given and in the mouth of the voice
given. What is not found is dropped, and how many were dropped is counted. A conversation
in which nothing was agreed is the usual one, and the page says so.

Nothing here loads a model or knows how the answer was obtained.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from typing import Any, Callable, Iterable

from .export import hhmmss

# How far from the minute given a quotation may sit. A sentence inside a long turn is
# placed by its share of the text, and "14" is as good an answer as "14:41".
MINUTE_SLACK = 60.0
# Fewer words than this are in every conversation ("vale", "thank you") and prove nothing.
MIN_QUOTE = 3
# "Soy Lucía" is the whole of an introduction.
MIN_INTRODUCTION = 2
# A page given as a quotation contains a promise somewhere, whatever the claim is.
MAX_QUOTE = 40
# Two sentences further apart than this are not next to each other.
NEXT_TO = 10.0
# The share of a turn its voice has to cover for the documents not to call it uncertain.
SURE = 0.8
# Whisper fills noise with one sentence said over and over. This many times is noise.
LOOP = 3

NO_QUOTE = "no short quotation"
NOT_SAID = "quotation not in this conversation"
WRONG_MINUTE = "quotation at another minute"
WRONG_VOICE = "quotation of another voice"
OTHER_SUBJECT = "quotation about something else"
UNSAID_NAME = "a name nobody said"
SWAPPED = "the wrong one of the two"
NOT_OWNERS = "a step for somebody else"
REPEATED = "the same in several conversations"
NO_INTRODUCTION = "not an introduction"
NOT_IN_LINE = "not in the words of the introduction"
THE_OWNER = "the owner, not a guest"


# --------------------------------------------------------------------- the lines

@dataclass(frozen=True)
class Line:
    """One sentence, the voice it was given to, and about when it was said."""
    turn: int
    start: float
    end: float
    who: str | None
    sure: bool
    text: str
    plain: str  # no case, no accents, no punctuation: what a quotation is compared on
    low: str    # accents kept, because "te mando" and "te mandó" are two people


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def plain(text: str) -> str:
    bare = unicodedata.normalize("NFKD", text)
    return _words("".join(ch for ch in bare if not unicodedata.combining(ch)))


def _split(text: str) -> list[str]:
    return re.split(r"(?<=[.!?…])\s+", text)


def sentences(turns: Iterable[dict]) -> list[Line]:
    """The turns as sentences. A turn can run for minutes and hold both voices.

    A turn has one start and one end, so a sentence inside it is placed by how much of
    the text comes before it.
    """
    out: list[Line] = []
    for n, t in enumerate(turns):
        text = unicodedata.normalize("NFC", " ".join(str(t.get("text") or "").split()))
        start, end = float(t["start"]), float(t["end"])
        sure = float(t.get("confidence", 1.0)) >= SURE
        at = 0
        for piece in _split(text):
            a = start + (end - start) * at / max(1, len(text))
            at = min(len(text), at + len(piece) + 1)
            b = start + (end - start) * at / max(1, len(text))
            if plain(piece):
                out.append(Line(n, a, b, t.get("speaker"), sure, piece, plain(piece),
                                _words(piece)))
    return out


def told(lines: list[Line]) -> int:
    """Words in a conversation, leaving out the sentences that only come back."""
    times = Counter(ln.plain for ln in lines)
    return sum(len(ln.plain.split()) for ln in lines if times[ln.plain] < LOOP)


def labels(whos: Iterable[str | None], names: dict[str, str]) -> dict[str | None, str]:
    """What each voice is called in front of the model, the same one everywhere.

    A name where it is known, otherwise P5 for what the documents call "Voce 5". Given
    "Voce 5" itself, the model wrote that the person worked for a company called Voce.
    """
    out: dict[str | None, str] = {None: "?"}
    for who in sorted({w for w in whos if w}):
        number = re.fullmatch(r"SPEAKER_(\d+)", who)
        code = f"P{int(number[1]) + 1}" if number else who
        name = names.get(who)
        out[who] = name if name and name not in out.values() else code
    return out


def transcript(lines: list[Line], called: dict[str | None, str], width: int = 200) -> str:
    """The conversation as the model reads it: a time and a voice in front of every line.

    A long turn is given in several lines, each with its own time, or the minute of a
    sentence in it could not be told from the minute the turn began.
    """
    rows: list[list[Line]] = []
    for ln in lines:
        row = rows[-1] if rows else None
        if row and row[0].turn == ln.turn and sum(len(x.text) for x in row) + len(ln.text) < width:
            row.append(ln)
        else:
            rows.append([ln])
    return "\n".join(f"[{hhmmss(r[0].start)}] {called.get(r[0].who, '?')}: "
                     + " ".join(x.text for x in r) for r in rows)


def shorten(text: str, limit: int = 14000) -> str:
    """The start says who and why, the end says what was agreed: the middle is what goes.

    Whole lines, where there are lines: half of one has lost its time or its last words.
    """
    if len(text) <= limit:
        return text
    head, tail = text[:limit // 2], text[-(limit // 2):]
    if "\n" in head and "\n" in tail:
        head, tail = head[:head.rfind("\n")], tail[tail.find("\n") + 1:]
    return f"{head}\n[...]\n{tail}"


# --------------------------------------------------------------------- the quotation

@dataclass(frozen=True)
class Found:
    first: int
    last: int
    quote: str


def seconds(minute: Any) -> float | None:
    """Read "01:02:50", "[14:41]" or 14 as seconds. A number alone is a minute."""
    match = re.search(r"\d+(?::\d{1,2}){0,2}", "" if minute is None else str(minute))
    if not match:
        return None
    parts = [int(x) for x in match[0].split(":")]
    if len(parts) == 1:
        return parts[0] * 60.0
    total = 0
    for part in parts:
        total = total * 60 + part
    return float(total)


def find(quote: str, lines: list[Line]) -> list[tuple[int, int]]:
    """Every place the words stand in a row, as the first and last sentence they touch.

    Inside one turn only: words that begin in one mouth and end in another are nobody's.
    """
    wanted = plain(quote).split()
    out = []
    for _, turn in groupby(enumerate(lines), key=lambda pair: pair[1].turn):
        words = [(w, i) for i, ln in turn for w in ln.plain.split()]
        for k in range(len(words) - len(wanted) + 1):
            if wanted and all(words[k + j][0] == w for j, w in enumerate(wanted)):
                out.append((words[k][1], words[k + len(wanted) - 1][1]))
    return out


def _bare(quote: Any, called: dict[str | None, str]) -> str:
    """The quotation without the time and the label the model copied along with it."""
    text = re.sub(r"^\W*\d+(?::\d{2}){1,2}\W*", "", str(quote or "").strip())
    for label in called.values():
        if text.casefold().startswith(f"{label.casefold()}:"):
            return text[len(label) + 1:].strip()
    return text


def locate(item: dict, lines: list[Line], called: dict[str | None, str],
           least: int = MIN_QUOTE) -> Found | str:
    """Where the quotation of a claim is, or the reason it does not count."""
    quote = _bare(item.get("quote"), called)
    if not least <= len(plain(quote).split()) <= MAX_QUOTE:
        return NO_QUOTE
    places = find(quote, lines)
    if not places:
        return NOT_SAID
    at = seconds(item.get("minute"))
    places = [(a, b) for a, b in places if at is not None
              and lines[a].start - MINUTE_SLACK <= at <= lines[b].end + MINUTE_SLACK]
    if not places:
        return WRONG_MINUTE
    voice = plain(str(item.get("who") or ""))
    places = [(a, b) for a, b in places if plain(called.get(lines[a].who, "?")) == voice]
    if not places:
        return WRONG_VOICE
    return Found(*places[0], quote)


# --------------------------------------------------------------------- does it commit anybody

def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")


# Matched on Line.low: lower case, accents kept, punctuation gone ("I'll" is "i ll").
_ES_NOW = ("mando|mandamos|env[ií]o|enviamos|paso|pasamos|escribo|escribimos|llamo|llamamos|aviso|"
           "avisamos|informo|informamos|contacto|contactamos|doy(?! las gracias| la raz)|damos|dejo|"
           "dejamos|presento|presentamos|añado|añadimos|agrego|agregamos|confirmo|confirmamos|"
           "traigo|traemos|llevo|llevamos|preparo|preparamos|reservo|reservamos")
_ES_TO = ("(?:mand[aá]|envi[aá]|pas[aá]|escrib[ií]|llam[aá]|avis[aá]|inform[aá]|contact[aá]|d[aá]|"
          "dej[aá]|present[aá]|añad[ií]|agreg[aá]|confirm[aá]|tra[eé]|llev[aá]|busc[aá]|prepar[aá]|"
          "reserv[aá])r")
_ES_YOU = "(?:te|os|(?:te|os|se) l[oa]s?)"
_ES_TAIL = "(?:te|os|(?:te|os|se)l[oa]s?)"
_IT_NOW = ("mando|mandiamo|invio|inviamo|scrivo|scriviamo|chiamo|chiamiamo|passo|passiamo|giro|"
           "giriamo|presento|presentiamo|aggiungo|aggiungiamo|contatto|contattiamo|avviso|avvisiamo|"
           "confermo|confermiamo|do(?! ragione| atto)|diamo|lascio|lasciamo|porto|portiamo|preparo|"
           "prepariamo|faccio (?:sapere|avere)|facciamo (?:sapere|avere)|far(?:ò|emo) (?:sapere|avere)|"
           "dar(?:ò|emo)|(?:mand|invi|scriv|chiam|pass|gir|present|aggiung|contatt|avvis|conferm|lasc|"
           "port|prepar)er(?:ò|emo)")
_IT_TO = ("(?:mandar|inviar|scriver|chiamar|passar|girar|presentar|aggiunger|contattar|avvisar|"
          "confermar|dar|lasciar|portar|preparar|far)")
_IT_YOU = "(?:ti|vi|le|te l[oaie]|ve l[oaie]|te ne|ve ne)"
_EN_DO = ("send|e ?mail|mail|write|call|text|message|ping|introduce|forward|share|get back|follow up|"
          "reach out|let you know|give you|put you|drop you|pass you|add you|come back to you|contact|"
          "bring|prepare|finish|take care|handle|book|pay|sign|review|look into|do (?:it|that)|connect|"
          "set up|arrange|schedule|draft|deliver")
_DAY = ("(?:(?:el|la|las|este|esta|il|lo|alle|on|at|next|this|en|a|para|por|in|per|entonces|pues|allora)"
        " ){0,3}(?:lunes|martes|miércoles|jueves|viernes|sábado|domingo|mañana|semana|próxim[oa]|"
        "luned[iì]|marted[iì]|mercoled[iì]|gioved[iì]|venerd[iì]|sabato|domenica|domani|dopodomani|"
        "settimana|prossim[oa]|monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|week|"
        r"(?:las|alle|at) \d{1,2})")

# What each kind of sentence does, and the order they are looked for in. Written against
# a recording in three languages: "vamos a imprimir" and "nos encargamos" describe a
# trade, so a verb in the future is not enough and what counts is a verb said to the
# other one. A bare "nos vemos" is a goodbye, and takes a day to be an appointment.
COMMITS: list[tuple[str, re.Pattern[str]]] = [
    ("promise", _rx(
        f"{_ES_YOU} (?:{_ES_NOW})", f"{_ES_YOU} {_ES_TO}(?:é|emos)",
        f"{_ES_YOU} (?:voy|vamos) a {_ES_TO}", f"(?:voy|vamos) a {_ES_TO}{_ES_TAIL}",
        "(?:me encargo|me ocupo|lo hago yo)",
        f"{_IT_YOU} (?:{_IT_NOW})", f"gliel[oaie] (?!present)(?:{_IT_NOW})",
        "(?:ci penso io|ci pensiamo noi|me ne occupo|(?:lo )?faccio io|mi impegno a|"
        "ci impegniamo a|mi faccio (?:vivo|viva|sentire))",
        "(?:i|we) (?:ll|will|shall|am going to|m going to|are going to|re going to) "
        rf"(?:(?!never\b|not\b)\w+ ){{0,2}}?(?:{_EN_DO})",
        "let me (?:send|give|share|write|introduce|add|e ?mail)")),
    ("mutual", _rx(
        "(?:quedamos|nos vemos|nos reunimos|nos llamamos|hablamos|comemos|ci vediamo|ci sentiamo|"
        f"ci troviamo|ci incontriamo|ci aggiorniamo|facciamo|see you) {_DAY}",
        "quedamos (?:así|en que|en llamarnos|en vernos|en hablar)",
        rf"{_DAY} (?:\w+ )?(?:ci vediamo|ci sentiamo|ci troviamo|nos vemos|quedamos)",
        r"let (?:s|us) (?:\w+ )?(?:meet|talk|call|schedule|set up|arrange|catch up|connect|"
        "have (?:a (?:call|chat|coffee|drink|meeting)|coffee|lunch|dinner))",
        f"we (?:ll |will )?(?:meet|talk|speak) {_DAY}",
        "(?:it s|that s|we have) a deal", "affare fatto", "trato hecho",
        "(?:restiamo|rimaniamo|siamo rimasti) (?:d accordo )?(?:che|così)")),
    ("request", _rx(
        "(?:m[aá]nda|env[ií]a|escr[ií]be|p[aá]sa|ll[aá]ma|av[ií]sa|p[aá]ga|añ[aá]de|agr[eé]ga|"
        "cont[aá]cta|d[eé]ja)(?:me|nos|mel[oa]s?|nosl[oa]s?)",
        r"(?:manda|env[ií]a|escribe|mandad|enviad) (?:\w+ ){0,4}?(?:correo|mail|email|mensaje)",
        "(?:me|nos) (?:mandas|env[ií]as|escribes|pasas|llamas|avisas|mande|env[ií]e|escriba|avise)",
        "(?:manda|invia|scrivi|passa|chiama|gira|avvisa|aggiungi|contatta|porta)"
        "(?:mi|ci|mel[oaie]|cel[oaie])",
        "(?:fammi|facci|fatemi|fateci) (?:sapere|avere)",
        "mi (?:mandi|invii|scrivi|scriva|chiami|passi(?! per)|giri|fai sapere|fai avere|faccia sapere)",
        "(?:send|e ?mail|call|text|message|ping|contact|add|pay|write|write to|get back to|remind) "
        "(?:me|us)",
        "let (?:me|us) know", "drop (?:me|us) a", "give (?:me|us) a (?:call|ring)")),
    ("offer", _rx(
        f"{_ES_YOU} (?:puedo|podemos|podría|podríamos) {_ES_TO}",
        f"(?:puedo|podemos|podría|podríamos) {_ES_TO}{_ES_TAIL}",
        f"(?:ti|vi|le) (?:posso|possiamo|potrei|potremmo) (?:{_IT_TO}e|far (?:sapere|avere))",
        f"(?:posso|possiamo|potrei|potremmo) {_IT_TO}(?:ti|vi|le|tel[oaie]|vel[oaie])",
        rf"(?:i|we) (?:can|could|d be happy to|would be happy to) (?:\w+ )?(?:{_EN_DO})")),
]
# Telling somebody what they could do agrees nothing, and is often the next step.
ADVICE = _rx(
    "(?:puedes|podrías|tienes que|deberías|te recomiendo|te aconsejo|te animo a|lo mejor es) "
    r"(?:\w+ ){0,3}?(?:(?:buscar|mirar|consultar|apuntar|inscribir|registrar|presentar|escribir|"
    r"contactar|comentar|pedir|solicitar)\w*|vengas|sigas|mires|escribas|apuntes|inscribas|busques)",
    "si (?:lo )?buscas", "ap[uú]ntate|inscr[ií]bete|reg[ií]strate|síguenos",
    "(?:puoi|potresti|devi|dovresti|ti consiglio di|ti conviene|prova a|basta) "
    r"(?:\w+ ){0,3}?(?:cercar|guardar|controllar|iscriver|candidar|presentar|scriver|contattar|"
    r"registrar|chieder)\w*", "iscriviti",
    r"you (?:\w+ ){0,3}?(?:check|scan|browse|apply|submit|register|sign up|look (?:at|up|for)|"
    "write to|contact|follow|search|reach out)")

_NOT = re.compile(r"(?<!\bsi )\b(?:no|non|not|never|nunca|mai)(?: \w+)?$")
_IF_YOU_LIKE = _rx("si (?:quieres|quer[eé]is|te interesa|os interesa|estás interesad[oa])",
                   "se (?:vuoi|volete|ti interessa|le interessa)",
                   "if you (?:want|like|are interested|re interested)")
# On the text as written: "si" is a condition in Spanish and only the accent makes it a yes.
_YES = re.compile(
    r"^\W*(?:(?:ah|eh|pues|y|bueno|allora|oh|well)\W+)?(?:vale|s[ìí]|ok|okay|perfecto|perfect|genial|"
    r"por favor|de acuerdo|hecho|venga|claro que sí|va bene|certo|d.accordo|perfetto|volentieri|ottimo|"
    r"yes|yeah|yep|sure|great|please|of course|sounds good|all ?right|good idea|deal)\b")


@dataclass(frozen=True)
class Commitment:
    kind: str           # promise, mutual, request, offer or advice
    speaker: str | None


def _taken(lines: list[Line], i: int) -> bool:
    """Whether a yes comes in the two sentences after this one.

    From either label: in a noisy place one turn holds the offer and the answer to it.
    """
    return any(_YES.match(ln.text.casefold()) and not ln.text.rstrip().endswith("?")
               for ln in lines[i + 1:i + 3] if ln.start - lines[i].end <= NEXT_TO)


def commitment(lines: list[Line], i: int) -> Commitment | None:
    """What sentence i commits somebody to do for somebody, if it does.

    "I can give you my card", "if you want I'll send it" and "shall I send it?" wait for a
    yes. Without one they were said and led nowhere.
    """
    ln = lines[i]
    for kind, pattern in COMMITS:
        for match in pattern.finditer(ln.low):
            if _NOT.search(ln.low[:match.start()].rstrip()):
                continue
            waits = kind == "offer" or (kind == "promise" and (
                ln.text.rstrip().endswith("?") or _IF_YOU_LIKE.search(ln.low)))
            if not waits or _taken(lines, i):
                return Commitment(kind, ln.who)
    return None


def _next_to(lines: list[Line], found: Found) -> list[int]:
    """The sentences of the quotation, the one after them, the one before."""
    out = list(range(found.first, found.last + 1))
    if found.last + 1 < len(lines) \
            and lines[found.last + 1].start - lines[found.last].end <= NEXT_TO:
        out.append(found.last + 1)
    if found.first > 0 and lines[found.first].start - lines[found.first - 1].end <= NEXT_TO:
        out.append(found.first - 1)
    return out


# --------------------------------------------------------------------- is it about the same thing

# The things a model says were agreed when it has nothing to say. Each one needs a word
# for it next to the quotation, in whichever language, or a true "thank you very much"
# would carry a meeting nobody proposed.
SUBJECTS = [(re.compile(rf"\b(?:{claim})\b"), re.compile(rf"\b(?:{words})\b")) for claim, words in (
    ("linkedin", "linkedin"),
    (r"e ?mails?|mails?|correos?|posta", r"e ?mails?|mails?|correos?|posta|escrib\w+|scriv\w+|write"),
    (r"incontr\w+|meeting|riunion\w+|reunion\w*|appuntament\w+|cita",
     r"incontr\w+|meet\w*|riunion\w+|reuni\w+|appuntament\w+|appointment|cita|ved\w+|vemos|vernos|"
     r"quedamos|quedar|troviamo|sentiamo|pranzo|cena|caffe|cafe|comer|lunch|dinner|coffee|visit\w*|"
     r"veng\w+|vienes"),
    (r"introduzion\w+|introdurre|introduc\w+|introduction\w*|presentazion\w+|presentacion\w*",
     r"introdu\w+|present\w+|conoc\w+|conosc\w+|in touch|in contatto|en contacto"),
    (r"offert\w+|offrir\w*|ofertas?|ofrecer\w*|offers?|offering",
     r"offer\w*|offr\w+|ofert\w*|ofrec\w+|prezz\w+|precio\w*|price\w*|preventiv\w+|presupuest\w+|"
     r"quote|scont\w+|descuent\w*|discount\w*|eur\w*"),
    (r"telefon\w+|chiamat\w+|chiamare|llamadas?|llamar\w*|phone|call",
     r"telefon\w+|chiam\w+|llam\w+|phone|call\w*|whatsapp|numero"),
)]

# Names a model can get wrong in a way that matters: acronyms (ORVA, KTL) and brand-shaped
# words (LakeWorks, Ferrybox.io). Generic technical acronyms are left out: they are what
# the conversation was about, not who it was with.
NAMEISH = re.compile(r"\b(?:[A-Z][A-Z0-9]{2,}|[A-Za-z]+[A-Z][a-z0-9]+\w*|[A-Z][a-z0-9]+\.[a-z]{2,})\b")
GENERIC = {"API", "APIS", "LLM", "LLMS", "SDK", "MCP", "MCPS", "SAAS", "CEO", "CTO", "CFO",
           "PHD", "GPU", "CPU", "B2B", "B2C", "KPI", "ROI", "URL", "PDF", "VR", "AR", "XR"}


def heard(value: str, words: list[str]) -> bool:
    """Whether a name is among these words, spaced this way or that: Lake Works, LakeWorks.

    From the start of a word to the end of one. Looked for as letters in a row, ORVA was
    also found inside other words.
    """
    target = plain(value).replace(" ", "")
    for i in range(len(words)):
        joined = ""
        for word in words[i:]:
            joined += word
            if joined == target:
                return True
            if not target.startswith(joined):
                break
    return False


def _all_words(lines: Iterable[Line]) -> list[str]:
    return [w for ln in lines for w in ln.plain.split()]


def unheard(prose: str, lines: list[Line]) -> list[str]:
    """The names in a piece of prose that nobody said."""
    words = _all_words(lines)
    return list(dict.fromkeys(token for token in NAMEISH.findall(prose)
                              if token.upper() not in GENERIC and not heard(token, words)))


# --------------------------------------------------------------------- who somebody is

_ROLE = (r"(?:co ?)?(?:founder|fundador|fundadora|fondatore|fondatrice|ceo|cto|head|director|"
         r"directora|direttore|direttrice|responsable|responsabile) (?:of|at|de|di|del|dell|della)")
SELF = _rx(r"soy|somos|me llamo|mi nombre es|trabajo (?:\w+ )?(?:en|para|con|como)|"
           r"trabajamos (?:\w+ )?(?:en|para)|fundamos|dirijo|represento",
           "mi chiamo|il mio nome è|io sono|sono (?:un|una|il|la|lo|l|di|del|della|dell)|siamo|"
           r"lavoro (?:\w+ )?(?:in|per|da|con|come|a|al|alla|all|nel|nella)|lavoriamo|rappresento",
           "i am|i m|we are|we re|my name is|my name s|i work|we work|working for|i run|we run|"
           "i lead|i founded|we founded|i represent|we stand for", _ROLE)
OTHER = _rx("(?:te|os|le|les) presento|(?:ti|vi|le) presento|presentarti|presentarte",
            "let me introduce|i want you to meet|meet (?:my|our)|this is",
            "él es|ella es|este es|esta es|lui è|lei è|questo è|questa è",
            "mi (?:compañer[oa]|colega|soci[oa]|jef[ea])|(?:il mio|la mia) (?:collega|soci[oa]|capo)",
            "my (?:colleague|partner|boss|co ?founder)")


def introductions(lines: Iterable[Line], owner: str | None) -> list[str]:
    """The words the owner uses to say who they are, wherever they say it."""
    return _all_words(ln for ln in lines if owner and ln.who == owner and SELF.search(ln.low))


def _is_name(value: str, text: str) -> bool:
    """Whether the transcript writes it as a name. "Soy estudiante" names nobody."""
    first = plain(value).split()[:1]
    return any(plain(w).split() == first and w[0].isupper() for w in re.findall(r"[^\W_]+", text))


def _person(p: dict, lines: list[Line], owner: str | None, called: dict[str | None, str],
            about_owner: list[str]) -> dict | str:
    found = locate(p, lines, called, MIN_INTRODUCTION)
    if isinstance(found, str):
        return found
    said = lines[found.first:found.last + 1]
    low, words = " ".join(ln.low for ln in said), _all_words(said)
    fields = {k: " ".join(str(p.get(k) or "").split()) for k in ("name", "company", "role")}
    # "Sono" also means "they are", so on its own it introduces only the name after it.
    itself = bool(SELF.search(low) or (fields["name"] and f"sono {_words(fields['name'])}" in low))
    if not itself and not OTHER.search(low):
        return NO_INTRODUCTION
    if itself and owner and said[0].who == owner:
        return THE_OWNER
    kept = {k: v if v and heard(v, words) else "" for k, v in fields.items()}
    if kept["name"] and not _is_name(kept["name"], " ".join(ln.text for ln in said)):
        kept["name"] = ""
    owners = {k for k in ("company", "role") if kept[k] and heard(kept[k], about_owner)}
    kept.update(dict.fromkeys(owners, ""))
    if not any(kept.values()):
        return THE_OWNER if owners else NOT_IN_LINE
    if not itself and not kept["name"]:
        return NO_INTRODUCTION
    return {**kept, "voice": said[0].who if itself else None, "said": [_evidence(lines, found)]}


def _evidence(lines: list[Line], found: Found) -> dict[str, Any]:
    first = lines[found.first]
    whole = " ".join(ln.text for ln in lines[found.first:found.last + 1])
    return {"quote": found.quote,
            "line": whole if len(whole.split()) <= MAX_QUOTE * 2 else found.quote,
            "voice": first.who, "at": round(first.start, 1), "sure": first.sure}


# --------------------------------------------------------------------- the whole answer

def _claim(item: dict, lines: list[Line], owner: str | None, called: dict[str | None, str], *,
           step: bool) -> tuple[bool, dict] | str:
    """An agreement or a next step with its line, and whether that line commits anybody."""
    found = locate(item, lines, called)
    if isinstance(found, str):
        return found
    what = " ".join(str(item["what"]).split())
    near = _next_to(lines, found)
    said, claimed = " ".join(lines[i].plain for i in near), plain(what)
    if any(claim.search(claimed) and not words.search(said) for claim, words in SUBJECTS):
        return OTHER_SUBJECT
    if unheard(what, lines):
        return UNSAID_NAME

    guests = {ln.who for ln in lines if ln.who and ln.who != owner}

    def doer(c: Commitment) -> str | None:
        """Who has to do it: a promise binds whoever makes it, a request the other one."""
        if c.kind == "mutual":
            return "both"
        if c.kind in ("promise", "offer"):
            return c.speaker
        if c.speaker is None or c.speaker != owner:
            return owner if c.speaker else None
        return next(iter(guests)) if len(guests) == 1 else None

    commitments = [c for c in (commitment(lines, i) for i in near) if c]
    if step:
        commitments += [Commitment("advice", lines[i].who) for i in near
                        if ADVICE.search(lines[i].low) and lines[i].who != owner]
        if commitments and not any(doer(c) in (owner, "both") for c in commitments):
            return NOT_OWNERS
        commitments = [c for c in commitments if doer(c) in (owner, "both")]
    by = doer(commitments[0]) if commitments else None
    named = next((who for who, label in called.items()
                  if who and claimed.startswith(plain(label) + " ")), None)
    if named and by and by != "both" and named != by:
        return SWAPPED
    return bool(commitments), {"what": what, "by": by, **_evidence(lines, found)}


# The summary is prose and has no line to show, so an agreement in it would come back
# after the list had lost it.
_AGREED = re.compile(r"\b(?:concordat\w+|accordat\w+|d.accordo (?:per|di|che)|agreed (?:to|on|that)|"
                     r"acordaron|acordado|quedaron en|han quedado en)\b", re.IGNORECASE)


def _items(value: Any, key: tuple[str, ...]) -> list[dict]:
    """The entries that claim something. A bare string is a claim with no line under it."""
    out = []
    for x in value if isinstance(value, list) else [value]:
        if isinstance(x, str):
            x = {key[0]: x}
        if isinstance(x, dict) and any(str(x.get(k) or "").strip() for k in key):
            out.append(x)
    return out


def check(answer: dict, lines: list[Line], *, owner: str | None, called: dict[str | None, str],
          known: dict[str, str] | None = None, about_owner: list[str] | None = None,
          show: Callable[[str], str | None] | None = None, unheard_as: str = "[?]"
          ) -> dict[str, Any]:
    """The part of a model's answer that this conversation supports.

    `known` are the guests whose voice was recognised: they are here because they were
    heard, whatever the model says. `about_owner` are the words of `introductions` over
    the whole recording: a turn that holds both voices gives the owner's job to a guest.
    """
    proposed, dropped = 0, Counter()
    agreements, mentioned, step = [], [], None

    def readable(text: str) -> str:
        for who, label in called.items():
            if who and show and re.fullmatch(r"P\d+|SPEAKER_\d+", label):
                text = re.sub(rf"\b{label}\b", lambda _: show(who) or label, text)
        return text

    for x in _items(answer.get("agreements"), ("what",)):
        proposed += 1
        got = _claim(x, lines, owner, called, step=False)
        if isinstance(got, str):
            dropped[got] += 1
            continue
        (agreements if got[0] else mentioned).append({**got[1], "what": readable(got[1]["what"])})
    for x in _items(answer.get("next_step"), ("what",))[:1]:
        proposed += 1
        got = _claim(x, lines, owner, called, step=True)
        if isinstance(got, str):
            dropped[got] += 1
        elif got[0]:
            step = {**got[1], "what": readable(got[1]["what"])}
        else:
            mentioned.append({**got[1], "what": readable(got[1]["what"])})

    people = [{"name": name, "company": "", "role": "", "voice": who, "said": []}
              for who, name in (known or {}).items()]
    for x in _items(answer.get("people"), ("name", "company", "role")):
        proposed += 1
        got = _person(x, lines, owner, called, about_owner or [])
        if isinstance(got, str):
            dropped[got] += 1
            continue
        same = next((p for p in people if got["voice"] and p["voice"] == got["voice"]), None)
        if same is None:
            people.append(got)
            continue
        for k in ("name", "company", "role"):
            same[k] = same[k] or got[k]
        same["said"] += got["said"]

    prose = " ".join(str(answer.get("summary") or "").split())
    if not agreements:
        prose = " ".join(s for s in _split(prose) if not _AGREED.search(s))
    nobody_said = unheard(prose, lines)
    prose = NAMEISH.sub(lambda m: unheard_as if m[0] in nobody_said else m[0], prose)
    return {"summary": readable(prose), "people": people, "agreements": agreements,
            "mentioned": mentioned, "next_step": step, "unverified": nobody_said,
            "proposed": proposed, "dropped": dict(dropped)}


def _gist(what: str, called: dict[str | None, str]) -> set[str]:
    """The first letters of the longer words: "inviare un'email" and "invio di un'email"."""
    names = {w for label in called.values() for w in plain(label).split()}
    return {w[:4] for w in plain(what).split() if len(w) >= 4 and w not in names}


def drop_repeated(done: list[tuple[list[Line], dict]], called: dict[str | None, str]) -> int:
    """Take out what several conversations claim on the strength of a line they all have.

    The same agreement in a dozen conversations of one afternoon is the model talking. It
    stays only where its own quotation is said in none of the others that claim it: "I'll
    write to you" closes half the conversations of a fair and says nothing about any.
    """
    claims = [(n, x) for n, (_, s) in enumerate(done)
              for x in [*s["agreements"], *s["mentioned"], s["next_step"]] if x]
    gists = [_gist(x["what"], called) for _, x in claims]
    out = []
    for a, (n, x) in enumerate(claims):
        others = {m for b, (m, _) in enumerate(claims) if m != n and gists[a] and gists[b]
                  and 2 * len(gists[a] & gists[b]) >= len(gists[a] | gists[b])}
        if any(find(x["quote"], done[m][0]) for m in others):
            out.append((n, x))
    for n, x in out:
        s = done[n][1]
        for key in ("agreements", "mentioned"):
            s[key] = [y for y in s[key] if y is not x]
        s["next_step"] = None if s["next_step"] is x else s["next_step"]
        s["dropped"][REPEATED] = s["dropped"].get(REPEATED, 0) + 1
    return len(out)
