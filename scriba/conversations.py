"""One long recording, many conversations: where each starts, who it was with, what came of it.

A day at a fair, a dinner, an afternoon of meetings in the same room: the phone
records for hours, and what comes out is one document in which twenty
conversations with twenty people run into each other. Nobody reads that the next
morning to remember whom to write to.

This works on what a run has already cached and transcribes nothing it does not
have to. The boundaries come from the voices, not the words: the owner of the
recording is the voice that is there from the first conversation to the last, and
a conversation ends when the people talking with them change, or when nobody
talks for long enough. Greetings and goodbyes help where the diarizer has given
two different people the same label, which in a noisy hall it does.

Languages move from one conversation to the next, and the run transcribed the
whole file in the one language that won a vote over a few windows. A conversation
in another language comes out of that as fluent, punctuated, invented text. Each
one is checked on its own audio and transcribed again in its own language when
that differs.

The summaries come from a model running on this Mac through Ollama, and nothing
else is asked for: the address is checked to be this machine before a word is
sent. What the model says of who was there and what was agreed is kept only with
the line it rests on (claims.py).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from . import claims, export
from .config import write_atomic
from .earlier import keep_edited

# How long nobody may speak before whatever comes next is another conversation.
# Walking from one stand to the next at a fair takes about that.
LONG_GAP = 60.0
# The pause that separates two stretches of talk. Shorter than this is the same
# exchange; longer, and the next stretch has to show it is the same people.
SHORT_GAP = 6.0
# Speech a voice needs in a stretch to count as a person in it rather than a
# passer-by, a laugh or the hall leaking into the microphone.
MIN_GUEST = 3.0
# Below this nobody gets a summary: a hello in a corridor is not a conversation.
MIN_CONVERSATION = 30.0
# Below this many transcribed words the model is not asked at all. Given a minute
# of hall noise with nothing transcribed in it, it once answered with two people,
# their jobs, their companies and what they agreed, none of which existed. A sentence
# said over and over is not counted, and forty words are quicker to read than a summary.
MIN_WORDS = 40

GREETING = re.compile(
    r"\b(hola|buenas tardes|buenos d[ií]as|encantad[oa]|mucho gusto|me llamo|"
    r"nice to meet|pleasure to meet|my name is|hello|piacere|mi chiamo)\b",
    re.IGNORECASE)
FAREWELL = re.compile(
    r"\b(adi[oó]s|hasta luego|hasta pronto|nos vemos|chao|goodbye|bye bye|"
    r"see you|nice talking|a presto|arrivederci)\b",
    re.IGNORECASE)


@dataclass
class Stretch:
    """Talk with no pause longer than SHORT_GAP in it."""
    start: float
    end: float
    seconds: dict[str, float] = field(default_factory=dict)


@dataclass
class Conversation:
    index: int
    start: float
    end: float
    speakers: dict[str, float] = field(default_factory=dict)
    guests: list[str] = field(default_factory=list)
    language: str = ""
    retranscribed: bool = False
    turns: list[dict] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def worth_reading(self) -> bool:
        """Somebody other than the owner, for long enough to be a conversation."""
        return bool(self.guests) and self.duration >= MIN_CONVERSATION

    @property
    def listed(self) -> bool:
        """Worth reading, and with something in it to read: noise gets no page."""
        return self.worth_reading and claims.told(claims.sentences(self.turns)) > 0

    @property
    def stretch(self) -> str:
        """Where it is in the recording, in milliseconds: what its files are kept under."""
        return f"{round(self.start * 1000)}-{round(self.end * 1000)}"


# --------------------------------------------------------------------- whose recording

def find_owner(speech: dict[str, float], names: dict[str, str],
               owner: str | None = None) -> str | None:
    """The label of the person whose recording this is.

    Asked by label or by name, it is that one. Otherwise the voice with the most
    speech: on a recording somebody carried around all day, they are in every
    conversation and nobody else is.
    """
    if owner:
        if owner in speech:
            return owner
        for label, name in names.items():
            if name and name.casefold() == owner.casefold():
                return label
        raise ValueError(f"No voice in this recording is labelled or named {owner!r}.")
    if not speech:
        return None
    return max(speech, key=speech.get)


# --------------------------------------------------------------------- where they split

def stretches(dia_turns: list[dict], short_gap: float = SHORT_GAP) -> list[Stretch]:
    out: list[Stretch] = []
    for t in sorted(dia_turns, key=lambda t: float(t["start"])):
        a, b, who = float(t["start"]), float(t["end"]), t["speaker"]
        if out and a - out[-1].end < short_gap:
            cur = out[-1]
            cur.end = max(cur.end, b)
        else:
            cur = Stretch(a, b)
            out.append(cur)
        cur.seconds[who] = cur.seconds.get(who, 0.0) + (b - a)
    return out


def ambient(all_stretches: list[Stretch], owner: str | None,
            min_guest: float = MIN_GUEST, share: float = 0.25, span: float = 0.5) -> set[str]:
    """Labels that are in too many stretches, over too much of the day, to be one person.

    In a noisy hall the diarizer puts several people, and the hall itself, under
    one label, and that label turns up from the first conversation to the last.
    Counted only on recordings with enough stretches for "too many" to mean
    something.
    """
    with_people = [st for st in all_stretches
                   if any(w != owner and s >= min_guest for w, s in st.seconds.items())]
    if len(with_people) < 8:
        return set()
    total = all_stretches[-1].end - all_stretches[0].start
    seen: dict[str, list[Stretch]] = {}
    for st in with_people:
        for who, sec in st.seconds.items():
            if who != owner and sec >= min_guest:
                seen.setdefault(who, []).append(st)
    return {who for who, sts in seen.items()
            if len(sts) >= share * len(with_people)
            and sts[-1].end - sts[0].start >= span * total}


def _text_between(turns: list[dict], a: float, b: float, quiet: float, again: float) -> str:
    """What was said from a to b, next to a pause that runs from `quiet` to `again`.

    A turn that runs across the pause is left out: it has one start and one end, and
    nothing tells which side of the pause its words are on. A speaker's opening "hola a
    todos" was read as a greeting after a breath he took half a minute later.
    """
    return " ".join(t.get("text", "") for t in turns
                    if float(t["end"]) > a and float(t["start"]) < b
                    and not (float(t["start"]) < quiet - 1 and float(t["end"]) > again + 1))


def _belongs(turn: dict, c: Conversation) -> bool:
    """Whether a turn is part of a conversation: inside it, or most of it is.

    Whisper's times run past the pause, and a turn that touched two conversations was in
    neither.
    """
    a, b = float(turn["start"]), float(turn["end"])
    return (a >= c.start - 1 and b <= c.end + 1) or \
        min(b, c.end) - max(a, c.start) > (b - a) / 2


def split(dia_turns: list[dict], turns: list[dict], owner: str | None, *,
          long_gap: float = LONG_GAP, short_gap: float = SHORT_GAP,
          min_guest: float = MIN_GUEST) -> list[Conversation]:
    """Cut the recording where the people talking with the owner change.

    A stretch joins the conversation before it unless nobody spoke for
    `long_gap`, or the people in it other than the owner are none of the people
    already in the conversation, or it opens with a greeting after a pause, or
    the conversation before it ended with a goodbye. A stretch with nobody but the
    owner in it (thinking aloud, a phone held up in a queue) never starts one.

    A word from somebody walking past does not end a silence: two stands visited a minute
    apart were one conversation because of half a second in between. The people already
    talking may still go quiet for longer than that and find each other again.
    """
    convs: list[Conversation] = []
    all_stretches = stretches(dia_turns, short_gap)
    everywhere = ambient(all_stretches, owner, min_guest)
    talked_until = 0.0
    for st in all_stretches:
        guests = {who for who, sec in st.seconds.items() if who != owner and sec >= min_guest}
        talk = bool(guests) or st.seconds.get(owner or "", 0.0) >= min_guest
        if convs:
            cur = convs[-1]
            gap = st.start - cur.end
            # Who is in the conversation, as far as telling one from the next goes.
            # A label heard all afternoon is a crowd, not a person, and sharing it
            # says nothing about whether the person across the table changed.
            known = set(cur.guests) - everywhere
            guests_seen = guests - everywhere
            pause = (cur.end, st.start)
            greets = bool(GREETING.search(
                _text_between(turns, st.start, st.start + 20, *pause)))
            left = bool(FAREWELL.search(_text_between(turns, cur.end - 20, cur.end, *pause)))
            silent = (talk and gap < long_gap <= st.start - talked_until
                      and not guests_seen & known)
            new = (gap >= long_gap or silent
                   or (guests_seen and known and not guests_seen & known)
                   or (guests and cur.guests and gap >= short_gap and (greets or left)))
            if not new:
                cur.end = max(cur.end, st.end)
                if talk:
                    talked_until = cur.end
                for who, sec in st.seconds.items():
                    cur.speakers[who] = cur.speakers.get(who, 0.0) + sec
                cur.guests = sorted(set(cur.guests) | guests)
                continue
            if silent:
                cur.end = talked_until
        talked_until = st.end
        convs.append(Conversation(index=len(convs) + 1, start=st.start, end=st.end,
                                  speakers=dict(st.seconds), guests=sorted(guests)))
    for c in convs:
        c.turns = [t for t in turns if _belongs(t, c)]
    return convs


# --------------------------------------------------------------------- the right language

def slice_wav(wav: Path, a: float, b: float, out: Path) -> Path:
    import soundfile as sf

    info = sf.info(str(wav))
    rate = info.samplerate
    data, _ = sf.read(str(wav), start=int(max(0.0, a) * rate), stop=int(b * rate),
                      dtype="float32")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), data, rate)
    return out


LANGUAGES = ("it", "es", "en", "fr", "de", "pt", "ca")


def check_languages(convs: list[Conversation], wav: Path, file_language: str, work: Path, *,
                    detect: Callable[..., Any], min_agreement: float = 0.6,
                    allowed: tuple[str, ...] = LANGUAGES) -> list[Conversation]:
    """Detect each conversation's language on its own audio. Return the ones that differ.

    Only where the vote is clear, and only into a language somebody could have
    spoken there: a minute of hall noise once came back as Norwegian Nynorsk, all
    windows agreeing, and transcribing it as that produced nothing anyone said.
    Two close languages half-agreeing are better left in the language the whole
    file was transcribed in than switched on a coin.
    """
    wrong: list[Conversation] = []
    for c in convs:
        c.language = file_language
        if not c.worth_reading:
            continue
        clip = slice_wav(wav, c.start, c.end, work / f"{c.stretch}.wav")
        guess = detect(clip,n_samples=max(1, min(5, math.ceil(c.duration / 30))))
        if (guess.language != file_language and guess.agreement >= min_agreement
                and guess.language in allowed):
            c.language = guess.language
            wrong.append(c)
    return wrong


def retranscribe(wrong: list[Conversation], work: Path, dia: Any, *,
                 run_stage: Callable[[list[dict]], None], assign: Callable[..., list[dict]],
                 to_turns: Callable[[list[dict]], list[dict]],
                 heard_with: str = "") -> None:
    """Transcribe the conversations in another language again, and put their turns back.

    The words come back timed from the start of the clip; they are moved to the
    recording's clock before the voices are assigned, so the diarization of the
    whole file decides who said them, as it does everywhere else.

    What comes back is kept under the stretch of the recording it was heard in and
    `heard_with`, the fingerprint of the settings, not under the conversation's number.
    The number is a place in a list that `split` makes from the words: transcribe the
    recording again, hear one more goodbye, and conversation 2 is somebody else, who
    would be given the words of the one before.
    """
    def kept(c: Conversation) -> Path:
        return work / (f"{c.language}-{c.stretch}"
                       f"{'-' + heard_with if heard_with else ''}.json")

    items = []
    for c in wrong:
        out = kept(c)
        if not out.exists():
            items.append({"wav": str(work / f"{c.stretch}.wav"), "language": c.language,
                          "out": str(out),
                          "label": f"the conversation at {export.hhmmss(c.start)}"})
    if items:
        run_stage(items)
    for c in wrong:
        data = json.loads(kept(c).read_text())
        segments = data["segments"]
        for seg in segments:
            seg["start"] = float(seg.get("start", 0.0)) + c.start
            seg["end"] = float(seg.get("end", 0.0)) + c.start
            for w in seg.get("words", []) or []:
                if "start" in w:
                    w["start"] = float(w["start"]) + c.start
                if "end" in w:
                    w["end"] = float(w["end"]) + c.start
        c.turns = to_turns(assign(segments, dia, word_level=data.get("word_level", False)))
        c.retranscribed = True


# --------------------------------------------------------------------- what came of it

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

SUMMARY_LANGUAGE = {"it": "Italian", "es": "Spanish", "en": "English"}

# No example of an agreement, of a name or of a company in here. There was a list of five
# agreements, and the model answered with the list.
PROMPT = """This is the transcript of one conversation recorded by {owner}. Each line starts \
with the time and with who is speaking: {cast}. "?" is a voice nobody recognised. \
Transcription is automatic: names and figures may be misheard.

Answer as JSON with exactly these keys:
- "summary": two or three sentences on what was talked about, using only what the lines say. \
Plans and agreements do not go here.
- "people": a list with one entry for each line where a person {owner} talked with says their \
own name, company or job, or is introduced by somebody else. Keys "name", "company" and \
"role", copied in the words of that line, "" for what that line does not say.
- "agreements": a list with one entry for each line where somebody says they will do \
something for the other, asks the other to do something, or both settle on doing something. \
It has "what": that thing in a few words, without saying who.
- "next_step": one entry of the same kind for what {owner} promised or was told to do after \
this conversation, or null.

Each entry of "people" and "agreements", and "next_step", also has:
- "quote": {least} to 15 words in a row copied from that line, letter by letter, in the \
language of the transcript, with nothing left out and nothing translated.
- "who": who is speaking on that line, as written at its start.
- "minute": the time at the start of that line.

Every quotation is looked for in the transcript, and an entry whose quotation is not found is \
thrown away. Most conversations settle nothing: then "agreements" is an empty list and \
"next_step" is null, and that is the right answer.

Transcript:
{transcript}

Write "summary" and "what" in {language}, whatever language the transcript is in."""

# Ollama gives a model 4096 tokens unless told otherwise, and a long conversation with the
# question and the answer is more than that: what does not fit is cut without a word.
CONTEXT = 8192
TOO_LITTLE = "too little transcribed"


def summarize(text: str, *, owner: str, model: str, cast: str = "", language: str = "it",
              url: str = "http://127.0.0.1:11434", timeout: float = 600.0,
              send: Callable[[str, bytes, float], bytes] | None = None) -> dict[str, Any]:
    """Ask the local model for who, what and what next. Refuses any other host.

    What comes back is what the model says. `claims.check` decides what of it stands.
    """
    host = urllib.parse.urlparse(url).hostname or ""
    if host not in LOCAL_HOSTS:
        raise ValueError(f"Summaries are only asked of a model on this Mac, not {host!r}.")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            owner=owner, cast=cast or owner, least=claims.MIN_QUOTE,
            language=SUMMARY_LANGUAGE.get(language, "English"),
            transcript=claims.shorten(text))}],
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 0.2, "num_ctx": CONTEXT},
    }).encode()
    raw = (send or _post)(url.rstrip("/") + "/api/chat", body, timeout)
    answer = json.loads(json.loads(raw)["message"]["content"])
    if not isinstance(answer, dict):
        raise ValueError("The model answered with something other than the keys it was asked for.")
    return answer


def _post(url: str, body: bytes, timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def release_model(model: str, url: str = "http://127.0.0.1:11434") -> None:
    """Tell Ollama to drop the model now rather than in five minutes. Best effort."""
    try:
        _post(url.rstrip("/") + "/api/generate",
              json.dumps({"model": model, "keep_alive": 0}).encode(), 30)
    except Exception:
        pass


def _load(path: Path) -> dict | None:
    """A JSON object from the cache, or None for no file and for half of one."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def conclude(convs: list[Conversation], work: Path, *, owner: str | None, names: dict[str, str],
             model: str, language: str = "it", report: Callable[[str], None] = lambda m: None,
             until: float | None = None) -> int:
    """Ask about each conversation on the index and keep what its transcript supports.

    The answer is kept as the model gave it, under everything it depends on, and checked
    every time it is read: another split or a fixed language asks only about what changed,
    and a stricter rule asks about nothing. `until` is a time.monotonic() after which no
    new question is put; the number of conversations left without an answer is returned.
    """
    listed = [c for c in convs if c.listed]
    h = HEADINGS.get(language, HEADINGS["en"])
    lines = {id(c): claims.sentences(c.turns) for c in listed}
    called = claims.labels([owner, *(ln.who for some in lines.values() for ln in some)], names)
    about_owner = [w for some in lines.values() for w in claims.introductions(some, owner)]
    me = called[owner] if owner else "the owner"
    left = 0
    for c in listed:
        said = lines[id(c)]
        if claims.told(said) < MIN_WORDS:
            c.summary = {"summary": "", "note": TOO_LITTLE}
            continue
        text = claims.transcript(said, called)
        cast = ", ".join([f"{me} made the recording",
                          *sorted({called[ln.who] for ln in said if ln.who} - {me})])
        key = hashlib.sha1(json.dumps([PROMPT, model, language, cast, text])
                           .encode()).hexdigest()[:12]
        cached = work / f"summary-{c.stretch}-{key}.json"
        answer = _load(cached)
        if answer is None:
            if until is not None and time.monotonic() > until:
                c.summary = {"summary": "", "note": "not asked yet"}
                left += 1
                continue
            report(f"summary: conversation {c.index} of {len(listed)}")
            try:
                answer = summarize(text, owner=me, cast=cast, model=model, language=language)
            except Exception as exc:
                # One conversation the model could not read is a gap in the index, not a
                # reason to lose the other nineteen.
                c.summary = {"summary": "", "error": str(exc)[:200]}
                continue
            work.mkdir(parents=True, exist_ok=True)
            write_atomic(cached, json.dumps(answer, ensure_ascii=False))
        c.summary = claims.check(
            answer, said, owner=owner, called=called, about_owner=about_owner,
            known={g: names[g] for g in c.guests if names.get(g)},
            show=lambda who: export.display(who, names, language), unheard_as=h["unheard"])
    asked = [c for c in listed if "proposed" in c.summary]
    claims.drop_repeated([(lines[id(c)], c.summary) for c in asked], called)
    gone = sum(n for c in asked for n in c.summary["dropped"].values())
    if asked:
        report(f"summary: {sum(c.summary['proposed'] for c in asked)} names, agreements and next "
               f"steps proposed by the model, {gone} dropped for want of a line that says so")
    return left


# --------------------------------------------------------------------- what is written

HEADINGS = {
    "it": {"title": "Conversazioni", "time": "Ora", "length": "Durata", "lang": "Lingua",
           "with": "Con chi", "about": "Di cosa", "next": "Prossimo passo",
           "agreed": "Accordi", "transcript": "Trascrizione",
           "mentioned": "Se ne è parlato, senza un impegno",
           "no_agreement": "Nessuno: in questa conversazione nessuno si impegna a fare qualcosa.",
           "none": "nessuno", "both": "Insieme", "unheard": "[nome non detto]",
           "in_recording": "nella registrazione",
           "owner_only": "{n} tratti senza nessun interlocutore o troppo brevi, non elencati: "
                         "{when}.",
           "noise": "{n} tratti in cui non si è capita una parola, non elencati: {when}.",
           "removed": "{n} voci proposte dal modello e tolte, perché nessuna frase della "
                      "conversazione le dice.",
           "unknown": "non detto",
           "too_little": "Troppo poco testo trascritto per un riassunto: da riascoltare.",
           "failed": "Riassunto non riuscito: da rilanciare.",
           "old": "**Fatto da una trascrizione più vecchia di quella attuale: per rifarlo, "
                  "`scriba conversations` sulla stessa registrazione.**",
           "retranscribed": "ritrascritta in {lang}"},
    "en": {"title": "Conversations", "time": "Time", "length": "Length", "lang": "Language",
           "with": "With", "about": "About", "next": "Next step",
           "agreed": "Agreed", "transcript": "Transcript",
           "mentioned": "Talked about, with nobody committed",
           "no_agreement": "Nothing: nobody in this conversation says they will do something.",
           "none": "none", "both": "Together", "unheard": "[name not said]",
           "in_recording": "in the recording",
           "owner_only": "{n} stretches with nobody else in them or too short, not listed: "
                         "{when}.",
           "noise": "{n} stretches in which not a word was made out, not listed: {when}.",
           "removed": "{n} entries the model proposed were taken out, because no line of the "
                      "conversation says them.",
           "unknown": "not said",
           "too_little": "Too little was transcribed for a summary: worth listening to again.",
           "failed": "The summary failed: run the command again.",
           "old": "**Made from an older transcript than the one there is now: run "
                  "`scriba conversations` on the same recording to redo it.**",
           "retranscribed": "transcribed again in {lang}"},
    "es": {"title": "Conversaciones", "time": "Hora", "length": "Duración", "lang": "Idioma",
           "with": "Con quién", "about": "De qué", "next": "Próximo paso",
           "agreed": "Acuerdos", "transcript": "Transcripción",
           "mentioned": "Se habló de ello, sin ningún compromiso",
           "no_agreement": "Ninguno: en esta conversación nadie se compromete a hacer algo.",
           "none": "ninguno", "both": "Juntos", "unheard": "[nombre no dicho]",
           "in_recording": "en la grabación",
           "owner_only": "{n} tramos sin interlocutor o demasiado breves, no listados: {when}.",
           "noise": "{n} tramos en los que no se entendió ni una palabra, no listados: {when}.",
           "removed": "{n} entradas propuestas por el modelo y quitadas, porque ninguna frase de "
                      "la conversación las dice.",
           "unknown": "no dicho",
           "too_little": "Demasiado poco texto transcrito para resumir: conviene escucharla.",
           "failed": "El resumen falló: hay que lanzarlo de nuevo.",
           "old": "**Hecho con una transcripción más antigua que la actual: para rehacerlo, "
                  "`scriba conversations` con la misma grabación.**",
           "retranscribed": "transcrita de nuevo en {lang}"},
}


def clock(recorded: str | None, offset: float) -> str:
    """The time of day a moment of the recording happened, when the start is known."""
    if recorded:
        try:
            return (datetime.fromisoformat(recorded) + timedelta(seconds=offset)).strftime("%H:%M")
        except ValueError:
            pass
    return export.hhmmss(offset)


def number(convs: list[Conversation]) -> None:
    """Number the conversations on the index 1, 2, 3. The others get 0.

    A number for every stretch left holes in the index, and nothing to say whether what
    was missing had been noise or a page that failed.
    """
    n = 0
    for c in convs:
        c.index = 0
        if c.listed:
            n += 1
            c.index = n


def person(p: dict, names: dict[str, str], language: str, unknown: str) -> str:
    who = p.get("name") or (export.display(p["voice"], names, language) if p.get("voice")
                            else unknown)
    extra = ", ".join(x for x in (p.get("role"), p.get("company")) if x)
    return f"{who} ({extra})" if extra else who


def people_line(c: Conversation, names: dict[str, str], language: str, unknown: str) -> str:
    return "; ".join(person(p, names, language, unknown)
                     for p in c.summary.get("people") or []) or unknown


def render_turns(c: Conversation, names: dict[str, str], language: str) -> str:
    return "\n\n".join(
        f"**{export.display(t.get('speaker'), names, language)}** "
        f"[{export.hhmmss(float(t['start']))}]: {t.get('text', '').strip()}"
        for t in c.turns if t.get("text", "").strip())


def render_claim(x: dict, names: dict[str, str], language: str) -> str:
    """What has to be done and by whom, over the line that says so."""
    h = HEADINGS.get(language, HEADINGS["en"])
    by = h["both"] if x.get("by") == "both" else \
        export.display(x["by"], names, language) if x.get("by") else ""
    return f"{f'**{by}**: ' if by else ''}{x['what']}\n{render_line(x, names, language)}"


def render_line(x: dict, names: dict[str, str], language: str) -> str:
    # The diarizer was not sure of every voice, and who said it is who has to do it.
    doubt = "" if x.get("sure", True) else f" {export.words(language)['uncertain']}"
    return (f"  > {x['line']} ({export.display(x.get('voice'), names, language)}{doubt}, "
            f"{export.hhmmss(x['at'])})")


def _page(c: Conversation, *, recorded: str | None, names: dict[str, str], language: str) -> str:
    h, s = HEADINGS.get(language, HEADINGS["en"]), c.summary
    lines = [f"# {c.index}. {people_line(c, names, language, h['unknown'])}", "",
             f"- **{h['time']}**: {clock(recorded, c.start)} - {clock(recorded, c.end)} "
             f"({export.hhmmss(c.start)} - {export.hhmmss(c.end)} {h['in_recording']})",
             f"- **{h['length']}**: {export.hhmmss(c.duration)}",
             f"- **{h['lang']}**: {c.language}"
             + (f" ({h['retranscribed'].format(lang=c.language)})" if c.retranscribed else "")]
    for p in s.get("people") or []:
        if p.get("said"):
            lines += [f"- **{h['with']}**: {person(p, names, language, h['unknown'])}",
                      *(render_line(x, names, language) for x in p["said"])]
    about = _about(c, h)
    if about:
        lines += ["", about]
    if "agreements" in s:
        lines += ["", f"## {h['agreed']}", ""]
        lines += [f"- {render_claim(x, names, language)}" for x in s["agreements"]] \
            or [h["no_agreement"]]
        if s["mentioned"]:
            lines += ["", f"## {h['mentioned']}", ""]
            lines += [f"- {render_claim(x, names, language)}" for x in s["mentioned"]]
        step = s["next_step"]
        lines += ["", f"## {h['next']}", "",
                  f"- {render_claim(step, names, language)}" if step else h["none"]]
    return "\n".join([*lines, "", f"## {h['transcript']}", "",
                      render_turns(c, names, language)]) + "\n"


def _about(c: Conversation, h: dict[str, str]) -> str:
    if c.summary.get("error"):
        return h["failed"]
    return c.summary.get("summary") or (
        h["too_little"] if c.summary.get("note") == TOO_LITTLE else "")


def write(convs: list[Conversation], out_dir: Path, *, title: str, recorded: str | None,
          names: dict[str, str], language: str) -> list[Path]:
    h = HEADINGS.get(language, HEADINGS["en"])
    out_dir.mkdir(parents=True, exist_ok=True)
    listed = [c for c in convs if c.listed]
    written: list[Path] = []

    def cell(text: str) -> str:
        return " ".join(text.replace("|", "/").split())

    rows = [f"# {h['title']}: {title}", "",
            f"| # | {h['time']} | {h['length']} | {h['lang']} | {h['with']} | {h['about']} "
            f"| {h['next']} |", "|---|---|---|---|---|---|---|"]
    for c in listed:
        step = c.summary.get("next_step")
        # Nothing to do is an answer. An empty cell is a question that was not put.
        nxt = f"{step['what']} ({export.hhmmss(step['at'])})" if step else \
            h["none"] if "next_step" in c.summary else ""
        rows.append(f"| [{c.index}]({c.index:02d}.md) | {clock(recorded, c.start)} "
                    f"| {export.hhmmss(c.duration)} | {c.language} "
                    f"| {cell(people_line(c, names, language, h['unknown']))} "
                    f"| {cell(_about(c, h))} | {cell(nxt)} |")
    for key, left_out in (("noise", [c for c in convs if c.worth_reading and not c.listed]),
                          ("owner_only", [c for c in convs if not c.worth_reading])):
        if left_out:
            rows += ["", h[key].format(n=len(left_out), when=", ".join(
                clock(recorded, c.start) for c in left_out))]
    removed = sum(sum(c.summary.get("dropped", {}).values()) for c in listed)
    if removed:
        rows += ["", h["removed"].format(n=removed)]
    index = out_dir / "index.md"
    index.write_text("\n".join(rows) + "\n")
    written.append(index)

    for c in listed:
        path = out_dir / f"{c.index:02d}.md"
        path.write_text(_page(c, recorded=recorded, names=names, language=language))
        written.append(path)

    data = out_dir / "conversations.json"
    data.write_text(json.dumps([{**asdict(c), "listed": c.listed,
                                 "duration": round(c.duration, 1),
                                 "clock": clock(recorded, c.start)} for c in convs],
                               ensure_ascii=False, indent=1))
    written.append(data)
    return written


# --------------------------------------------------------------------- what an earlier pass left

# The list of what the last pass wrote and what each file held, beside the files.
RECORD = ".written.json"
_PAGE = re.compile(r"\d{2,}\.md")
# The two names a clip has had, and the two a transcript in another language has had.
_CLIP = re.compile(r"\d+(?:-\d+)?\.wav")
_HEARD = re.compile(r"(?:\d{2,}-[a-z]{2,3}|[a-z]{2,3}-\d+-\d+(?:-(?P<heard_with>\w+))?)\.json")
_TURN = re.compile(r"\*\*.+?\*\* \[(?:\d+:)?\d\d:\d\d\]: ")


def _digest(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _is_own_page(path: Path) -> bool:
    """A page this command wrote before it kept a list, told by how it is written.

    Its number and its first lines, and nothing under the transcript that is not a turn:
    with one line added by hand it is somebody's notes.
    """
    lines = path.read_text(errors="replace").split("\n")
    times = "|".join(h["time"] for h in HEADINGS.values())
    if not (len(lines) > 2 and lines[0].startswith(f"# {int(path.stem)}. ")
            and re.fullmatch(rf"- \*\*(?:{times})\*\*: .+ in the recording\)", lines[2])):
        return False
    titles = {f"## {h['transcript']}" for h in HEADINGS.values()}
    start = next((i for i, ln in enumerate(lines) if ln in titles), None)
    return start is not None and all(not ln or _TURN.match(ln) for ln in lines[start + 1:])


def earlier(out_dir: Path) -> dict[str, str]:
    """What earlier passes wrote here, by name, with a digest of what they put in it."""
    record = _load(out_dir / RECORD)
    if record is not None:
        files = record.get("files")
        return files if isinstance(files, dict) else {}
    last = out_dir / "conversations.json"
    if not last.is_file():
        return {}
    # Written last. A page touched after it was touched by somebody else.
    until = last.stat().st_mtime + 2
    return {p.name: _digest(p) for p in sorted(out_dir.iterdir())
            if _PAGE.fullmatch(p.name) and p.is_file() and not p.is_symlink()
            and p.stat().st_mtime <= until and _is_own_page(p)}


def keep_notes(job_dir: Path, convs: list[Conversation], out_dir: Path, before: dict[str, str],
               report: Callable[[str], None]) -> None:
    """Copy what `write` is about to replace and somebody else has written in.

    `before` is what `earlier` found. A page that is not in it is not one of ours, or not
    any more: it is copied whatever its date says. The index and the data have no such
    list in a folder from before there was one, and there the dates decide.
    """
    pages = [out_dir / f"{c.index:02d}.md" for c in convs if c.listed]
    keep_edited(job_dir, [out_dir / "index.md", out_dir / "conversations.json", *pages],
                {**{p.name: "" for p in pages}, **before}, report)


def sweep(out_dir: Path, written: list[Path], before: dict[str, str], *,
          made_from: str) -> tuple[list[str], list[str]]:
    """Take out what earlier passes wrote and this one did not. Returns what went and what stayed.

    A split with other numbers left its pages beside an index that did not mention them,
    and whoever opened the folder found two versions of one conversation. Only a file on
    the list, and only while it holds what this command put in it: people write notes in
    these pages and drop things in this folder.
    """
    now = {p.name for p in written}
    gone = []
    for name, digest in before.items():
        path = out_dir / name
        if name in now or Path(name).name != name or path.is_symlink() or not path.is_file():
            continue
        if _digest(path) == digest:
            path.unlink()
            gone.append(name)
    write_atomic(out_dir / RECORD, json.dumps(
        {"made_from": made_from, "files": {p.name: _digest(p) for p in written}}, indent=1))
    stayed = [p.name for p in sorted(out_dir.iterdir())
              if _PAGE.fullmatch(p.name) and p.name not in now]
    return gone, stayed


def tidy(work: Path, heard_with: str | None) -> int:
    """Take out of the cache what no later pass will read, and return the bytes freed.

    The clips are cut from the recording again whenever they are needed, and for a long
    one they are as large as it is. A transcript heard with other settings, or kept under
    a conversation's number as they once were, is never read again. `heard_with` is None
    when the languages were not looked at and nothing is known about the transcripts.
    """
    freed = 0
    for path in sorted(work.iterdir()) if work.is_dir() else []:
        kept = _HEARD.fullmatch(path.name)
        stale = _CLIP.fullmatch(path.name) or (
            kept and heard_with is not None and kept["heard_with"] != heard_with)
        if stale and path.is_file() and not path.is_symlink():
            freed += path.stat().st_size
            path.unlink()
    return freed


def _made_from(job_dir: Path) -> str:
    """The voices and the words a split was made from."""
    out = hashlib.sha1()
    for name in ("diarization.json", "turns.json"):
        path = job_dir / name
        out.update(path.read_bytes() if path.exists() else b"")
    return out.hexdigest()


def mark_if_old(job_dir: Path) -> bool:
    """Say on the index that the recording has been transcribed again since. True if it has.

    For the end of a run, which changes the transcript and leaves these pages describing
    the one before. They are not redone there: that takes the local model, and minutes.
    """
    out_dir = job_dir / "output" / "conversations"
    index, turns = out_dir / "index.md", job_dir / "turns.json"
    if not index.is_file() or not turns.is_file():
        return False
    record = _load(out_dir / RECORD)
    if record is not None:
        if record.get("made_from") == _made_from(job_dir):
            return False
    elif turns.stat().st_mtime <= index.stat().st_mtime:
        # Written before there was a list. The dates are all there is to go by.
        return False
    text = index.read_text()
    title, _, rest = text.partition("\n")
    if not any(h["old"] in text for h in HEADINGS.values()):
        h = next((h for h in HEADINGS.values() if title.startswith(f"# {h['title']}:")),
                 HEADINGS["en"])
        own = record is not None and (record.get("files") or {}).get(index.name) == _digest(index)
        write_atomic(index, f"{title}\n\n{h['old']}\n{rest}")
        if own:
            # Or the line just added would pass for somebody's notes at the next pass.
            record["files"][index.name] = _digest(index)
            write_atomic(out_dir / RECORD, json.dumps(record, indent=1))
    return True


# --------------------------------------------------------------------- all of it, on a job

def run(job: Any, *, owner: str | None = None, model: str = "qwen3:8b",
        language: str = "it", keep_language: bool = False, summaries: bool = True,
        long_gap: float = LONG_GAP, languages: tuple[str, ...] = LANGUAGES) -> list[Path]:
    """Split a transcribed recording into conversations and write them out.

    Works on the job's cache: the diarization and the turns of a finished run.
    Holds the job like a run does, because re-transcribing a conversation in its
    own language loads whisper, and summarizing loads the local model: one heavy
    thing at a time on this machine, and never two on the same recording.
    """
    from . import awake, diarize, lang, stage

    dia_path, turns_path = job.dir / "diarization.json", job.dir / "turns.json"
    if not dia_path.exists() or not turns_path.exists():
        raise RuntimeError("This recording has no finished run to split: transcribe it "
                           "first with `scriba run` (with diarization on).")
    job._refuse_if_running()
    job._claim()
    job._names_as_saved()
    restore = job._release_on_sigterm()
    awake.hold()
    try:
        # As the document will have them when it is written again, below. The lines of a
        # recording from before a line was cut where the voice changes would give pages
        # that the next run calls old, and the names have to be on the voices there are.
        job.lines_again()
        made_from = _made_from(job.dir)
        dia_turns = json.loads(dia_path.read_text())
        turns = json.loads(turns_path.read_text())
        state = job.state
        names = {**{lbl: m["name"] for lbl, m in (state.get("matches") or {}).items()
                    if isinstance(m, dict) and m.get("name")},
                 **(state.get("names") or {})}
        speech: dict[str, float] = {}
        for t in dia_turns:
            speech[t["speaker"]] = speech.get(t["speaker"], 0.0) + float(t["end"]) - float(t["start"])
        me = find_owner(speech, names, owner)
        convs = split(dia_turns, turns, me, long_gap=long_gap)
        worth = sum(c.worth_reading for c in convs)
        job.report(f"conversations: {worth} with somebody in them, "
                   f"{len(convs) - worth} other stretches")

        work = job.dir / "conversations"
        file_language = state.get("language") or "en"
        heard_with = None if keep_language else job._asr_fingerprint()
        if not keep_language:
            wrong = check_languages(convs, job.wav, file_language, work, detect=lang.detect,
                                    allowed=languages)
            if wrong:
                job.report(f"conversations: {len(wrong)} not in {file_language}, "
                           f"transcribing those again in their own language")
                dia = diarize.Diarization(turns=[diarize.SpeakerTurn(**{k: t[k] for k in
                                                 ("start", "end", "speaker")}) for t in dia_turns])
                settings = asdict(job.s)
                retranscribe(
                    wrong, work, dia,
                    run_stage=lambda items: stage.call(
                        "scriba.asr:transcribe_many_to_files",
                        {"items": items, "settings": settings},
                        report=job.report, what="transcription"),
                    assign=diarize.attribute, to_turns=diarize.to_turns,
                    heard_with=heard_with)

        # Only now: whether a stretch holds any words depends on the language it was heard in.
        number(convs)
        if summaries and any(c.listed for c in convs):
            conclude(convs, work, owner=me, names=names, model=model, language=language,
                     report=job.report)
            release_model(model)

        title = Path(state.get("source") or job.source).name
        out_dir = job.dir / "output" / "conversations"
        before = earlier(out_dir)
        keep_notes(job.dir, convs, out_dir, before, job.report)
        # The date of a copy says nothing about what time it was. Without one the pages
        # give the times in the recording.
        copied = state.get("recorded_source") in export.FILE_TIME_KINDS
        written = write(convs, out_dir, title=title, names=names, language=language,
                        recorded=None if copied else state.get("recorded"))
        gone, stayed = sweep(out_dir, written, before, made_from=made_from)
        if gone:
            job.report(f"conversations: removed {len(gone)} pages of an earlier split")
        if stayed:
            job.report("conversations: not written by this pass and left alone: "
                       + ", ".join(stayed))
        freed = tidy(work, heard_with)
        if freed > 1e6:
            job.report(f"conversations: {freed / 1e6:.0f} MB of clips and old transcripts removed")
        # The document says which stretches were in another language, and where their own
        # words are. It could not until now.
        job.rewrite()
        return written
    finally:
        job._release()
        restore()
