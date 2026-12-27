"""scriba command-line interface."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
from dataclasses import asdict
from enum import Enum
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import Settings, keychain_set, hf_token, DATA_DIR

# pipeline and voices are imported inside the commands that use them.
#
# Importing them here pulled in pyannote, which pulls in lightning, which pulls
# in torch: 5.6 measured seconds before typer had even looked at the arguments.
# Every command paid it, including `jobs list`, which reads a handful of JSON
# files and is the thing the macOS app asks for at launch. Opening the app took
# six seconds to list recordings that were already on disk.

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Turns a recorded conversation into a document that says who "
                       "said what: transcribes, separates the voices, learns who is who.")
# Not wrapped when an application is reading the output (SCRIBA_MARKERS, set by the
# macOS app). Writing to a pipe, rich has no terminal width to ask and cuts at 80
# columns, so a failure's message and the "did not go through" line under it came
# out as several fragments. The app, finding no marker line, showed the last
# fragment as the reason: the tail of a sentence about memory allocations.
console = Console(soft_wrap=bool(os.environ.get("SCRIBA_MARKERS")))


class Stage(str, Enum):
    """Stages `--force` can redo.

    An Enum rather than a string so typer rejects a typo. `--force asrr` used to
    exit 0 having forced nothing: the run reused every cached stage and looked
    exactly like a successful re-run.
    """
    all = "all"
    lang = "lang"
    asr = "asr"
    diar = "diar"


def _settings(language: str | None, model: str | None, min_s: int | None,
              max_s: int | None, no_diarize: bool, audio_mix: str | None = None,
              mix_intensity: float | None = None,
              layer_mix: float | None = None) -> Settings:
    s = Settings.load()
    if audio_mix:
        s.audio_mix = audio_mix
    if mix_intensity is not None:
        s.audio_mix_intensity = mix_intensity
    if layer_mix is not None:
        s.layer_mix = layer_mix
    if audio_mix or mix_intensity is not None or layer_mix is not None:
        s.validate()
    if language:
        s.language = language
    if model:
        s.model = model
    if min_s:
        s.min_speakers = min_s
    if max_s:
        s.max_speakers = max_s
    if no_diarize:
        s.diarize = False
    return s


@app.command()
def run(
    files: list[Path] = typer.Argument(..., help="Audio or video files to transcribe"),
    language: str = typer.Option("auto", "--lang", "-l",
                                 help="Language code (it, es, en…) or 'auto'"),
    model: str = typer.Option(None, "--model", "-m", help="large-v3, medium, small…"),
    min_speakers: int = typer.Option(None, "--min-speakers"),
    max_speakers: int = typer.Option(None, "--max-speakers"),
    no_diarize: bool = typer.Option(False, "--no-diarize", help="Transcription only"),
    force: Stage = typer.Option(None, "--force", case_sensitive=False,
                                help="redo one stage, ignoring the cache"),
    collection: str = typer.Option(None, "--collection",
                                   help="The group these recordings belong to, "
                                        "usually the folder they came from"),
    audio_mix: str = typer.Option(None, "--audio-mix",
                                  help="For a recording made with Spatial Audio on an "
                                       "iPhone: off, standard, studio (Studio Voice), "
                                       "cinematic, in-frame or voices"),
    mix_intensity: float = typer.Option(None, "--mix-intensity",
                                        help="Studio Voice's slider, 0 to 1"),
    layer_mix: float = typer.Option(None, "--layer-mix",
                                    help="A layered Voice Memos recording: 0 the first "
                                         "layer, 1 the second, 0.5 both"),
    as_given: bool = typer.Option(False, "--as-given",
                                  help="These options are the whole choice: 'auto' and no "
                                       "speaker count replace what an earlier run of the "
                                       "recording was told by hand"),
):
    """Transcribe and diarize one or more files."""
    if os.environ.get("SCRIBA_LIFELINE"):
        # Its own variable and not SCRIBA_MARKERS: an app from before this sets that one
        # and gives the engine a standard input that is already at its end.
        from .stage import stop_when_closed
        stop_when_closed(sys.stdin.fileno())
    try:
        s = _settings(language, model, min_speakers, max_speakers, no_diarize,
                      audio_mix, mix_intensity, layer_mix)
    except ValueError as e:
        console.print(str(e), style="red", markup=False, highlight=False)
        _mark_error(e)
        raise typer.Exit(2)
    failures: list[tuple[Path, str]] = []
    for f in files:
        console.rule(f"[bold]{f.name}")
        try:
            _run_one(f, s, force, collection, as_given=as_given)
        except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as e:
            # One bad file used to take the rest of the batch with it. Queue ten
            # memos overnight, hit an iCloud placeholder at position two, and the
            # other eight never ran. Each file stands on its own; the failures are
            # collected and repeated at the end so they are not scrolled away.
            # One line in the tally: it is the last thing in the log, and the
            # app reads the log's tail when it finds no marker. A message with
            # line breaks of its own left the tail as the end of a sentence.
            failures.append((f, _one_line(_readable(e), type(e).__name__)))
            console.print(f"  {_readable(e)}", style="red", markup=False,
                          highlight=False)
            _mark_error(e)

    if failures:
        console.print(f"\n[red]{len(failures)} of {len(files)} did not go through:[/red]")
        for f, why in failures:
            console.print(f"  {f.name}: {why}", markup=False, highlight=False)
        raise typer.Exit(1)


def _run_one(f: Path, s, force, collection: str | None = None, *,
             as_given: bool = False) -> None:
    """One file, start to finish. Separate so a failure stays local to it."""
    from .pipeline import Job
    # markup=False: the engine writes notes like "[bilingual, check by hand]" and
    # Rich reads square brackets as a style tag, so the note vanished and left
    # a bare warning symbol. The language warning is the project's main safety
    # net, and it was the one line that never reached the screen.
    job = Job(f, s, as_given=as_given,
              report=lambda m: console.print(f"  {m}", style="dim",
                                             markup=False, highlight=False))
    if collection:
        # Written before the run rather than after, so a job that fails halfway
        # is still filed under the folder it came from.
        job.state["collection"] = collection
        job._save_state()
    res = job.run(force=force.value if force else None)

    table = Table(show_header=True, header_style="bold")
    table.add_column("voice")
    table.add_column("name")
    table.add_column("source")
    for label in res.speakers:
        name = res.names.get(label)
        origin = ("set manually" if label in job.state.get("typed", {})
                  else "voice registry" if name else "-")
        table.add_row(label, name or "[yellow]unassigned[/yellow]", origin)
    console.print(table)

    # The labels `scriba name` takes. `res.unresolved` holds what the document
    # calls those voices ("Voice 3", "Voce 3"), which the shell splits into two
    # words and `name` then refuses.
    unresolved = sorted(label for label in res.speakers if label not in res.names)
    if unresolved:
        # Name the voices that are actually unresolved. The hint used to be
        # hardcoded to SPEAKER_00, which on a run where SPEAKER_00 was already
        # recognised told the reader to overwrite the name it had got right.
        example = " ".join(f"{label}=Name" for label in unresolved)
        console.print(f"\n  Unidentified voices. Read the briefing:\n"
                      f"  [cyan]{res.dossier_path}[/cyan]\n"
                      f"  then: [bold]scriba name \"{f.name}\" {example}[/bold]\n")
    for was in job.state.get("names_unplaced") or []:
        # Said again at the end: the line in the log is far up by now.
        where = " or ".join(was["maybe"])
        console.print(f"  {was['name']}: named before the voices were separated again, and "
                      "not clearly any of these" + (f". Maybe {where}" if where else ""),
                      style="yellow", markup=False, highlight=False)
    if missing := job.state.get("voices_missing"):
        # Here as well as in the document: the line at the start of the run is an hour
        # of progress further up by now.
        from .diarize import DIARIZATION_MODEL
        from .export import TOKEN_REFUSED
        why = ("Hugging Face refused the token" if missing == TOKEN_REFUSED
               else "there is no Hugging Face token")
        console.print(f"\n  The voices were not separated: {why} for {DIARIZATION_MODEL}.\n"
                      "  Add one with `scriba token hf_xxxxxxxx`, accept the terms on its "
                      "page, and run this again.\n  Or unset SCRIBA_DIARIZATION_MODEL: the "
                      "model scriba comes with needs no token.\n"
                      "  The words are not transcribed a second time.\n",
                      markup=False, highlight=False)
    for o in res.outputs:
        console.print(f"  → {o}")


@app.command()
def name(
    file: Path = typer.Argument(..., help="The same audio file already processed, or its "
                                          "job folder"),
    assignments: list[str] = typer.Argument(..., help="SPEAKER_00=Marco SPEAKER_01=Anna"),
    no_enroll: bool = typer.Option(False, "--no-enroll",
                                   help="Do not save the voice print in the voice registry"),
):
    """Assign names to the voices and learn them for the next recordings."""
    try:
        with _not_stopped_halfway():
            _name(file, assignments, no_enroll)
    except typer.Exit:
        raise  # said already, by _refuse. It is a RuntimeError, so it is named here.
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        # The line `run` prints. The app's Save found none here, so a refusal
        # such as "already being transcribed" was explained from the tail of the
        # log. The exception goes on to `main`, which says it in words and exits.
        _mark_error(e)
        raise


def _refuse(*lines: str) -> typer.Exit:
    """Say why a command cannot go on, for a person and for an application, then exit 1.

    The first line in red and the others plain, as they were printed before. The
    marker gets all of them on one line.
    """
    console.print(lines[0], style="red", markup=False, highlight=False)
    for extra in lines[1:]:
        console.print(extra, markup=False, highlight=False)
    _mark_error(ValueError("\n".join(lines)))
    return typer.Exit(1)


def _open_job(target: Path, **kw):
    """The job of a recording: given the recording, where it used to be, or the job folder.

    Saving a name needs nothing but the cache, and it was refused, after the names had
    been typed, for every recording moved off the Desktop since.
    """
    from .config import JOBS_DIR
    from .pipeline import Job, job_slug

    target = Path(target).expanduser()
    if target.is_file():
        return Job(target, **kw)
    folder = target if target.is_dir() else JOBS_DIR / job_slug(target.resolve())
    try:
        source = json.loads((folder / "state.json").read_text()).get("source")
    except OSError:
        source = None
    except (ValueError, AttributeError):
        source = target  # a job whose state is damaged: opening it names the file
    if not source:
        return Job(target, **kw)  # not a job, and it says so in words
    # Still where it was: opened like any other, so that a changed file is noticed.
    return Job(Path(source), folder=folder.resolve(), **kw)


def _name(file: Path, assignments: list[str], no_enroll: bool) -> None:
    mapping: dict[str, str] = {}
    for a in assignments:
        if "=" not in a:
            raise _refuse(f"invalid format: {a} (expected SPEAKER_00=Name)")
        k, v = a.split("=", 1)
        mapping[k.strip()] = v.strip()

    job = _open_job(file, report=_say)

    # Check the labels against the ones this job actually has. Getting a label wrong
    # used to write the pair into the job state, report "0 voice prints enrolled. On
    # the next recording these names attach on their own", print Done in green and
    # exit 0. Every part of that was false.
    known = job.speaker_labels()
    if known:
        unknown = [k for k in mapping if k not in known]
        if unknown:
            raise _refuse(f"This recording has no {', '.join(unknown)}.",
                          f"Voices found: {', '.join(sorted(known))}")
    else:
        raise _refuse("This file has not been diarized yet. Run `scriba run` first.")

    res = job.set_names(mapping, enroll=not no_enroll)
    _say(f"\nDone. {res.job_dir / 'output'}", style="green")


@contextlib.contextmanager
def _not_stopped_halfway():
    """Finish a save that has begun, whoever asks the process to stop meanwhile.

    Half of one leaves the names in the job and the old ones in the documents. It takes
    a second or two, and an app that quits during it can wait that long.
    """
    try:
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except ValueError:
        yield       # not the main thread, where signals cannot be set
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)


def _say(message: str, style: str = "dim") -> None:
    """Print a line of a save, and carry on when nobody is there to read it.

    The app may be gone by now (a force quit), and its end of the pipe with it. rich
    answers a closed pipe by ending the process, which here would be between the names
    being stored and the documents being written with them.
    """
    try:
        console.print(f"  {message}" if style == "dim" else message, style=style,
                      markup=False, highlight=False)
    except (OSError, SystemExit):
        console.quiet = True


@app.command()
def watch(
    folder: Path = typer.Argument(..., help="Folder to watch"),
    language: str = typer.Option("auto", "--lang", "-l"),
    min_speakers: int = typer.Option(None, "--min-speakers"),
    max_speakers: int = typer.Option(None, "--max-speakers"),
):
    """Watch a folder: every audio file that lands there is transcribed on its own."""
    from .watch import watch as _watch
    # Both bounds, like `run`. Only the upper one was here, and the number of
    # people in the room is the setting that moves the result most, so a watched
    # folder of two-person calls could not be told the one thing worth telling it.
    s = _settings(language, None, min_speakers, max_speakers, False)
    _watch(folder, s, report=lambda m: console.print(m, style="dim",
                                                    markup=False, highlight=False))


@app.command()
def memos(
    language: str = typer.Option("auto", "--lang", "-l"),
    min_speakers: int = typer.Option(None, "--min-speakers"),
    max_speakers: int = typer.Option(None, "--max-speakers"),
    once: bool = typer.Option(False, "--once",
                             help="Transcribe what is there and stop, rather than waiting"),
):
    """Watch the Voice Memos library and transcribe every new recording.

    The recordings are already there, so this is the shortest path from talking
    into a phone to a document that says who said what. Nothing is written into
    Apple's folder: the list of what has been done goes under ~/.scriba.

    macOS protects that folder. The first run says so plainly if it is blocked,
    because the error the system gives back is indistinguishable from an empty
    library and that is a bad thing to be told when you have two hundred memos.
    """
    from .watch import INBOX, VOICE_MEMOS, readable
    from .watch import watch as _watch

    folder = VOICE_MEMOS
    ok, _ = readable(VOICE_MEMOS)
    if not ok:
        # The library is closed to us, which is the normal case and not a fault.
        # The mirror is a separate application that holds the permission on its
        # own, so nothing here has to. If it has run, its inbox is where the
        # recordings are.
        folder = INBOX
        if not INBOX.exists() or not any(INBOX.iterdir()):
            console.print(
                "macOS keeps the Voice Memos library closed to this process, and "
                "that is the right default.\n"
                "  Rather than opening your whole disk to scriba, use paranco: a "
                "separate application\n"
                "  that holds that one permission and lifts new recordings into "
                f"{INBOX}.\n\n"
                "    github.com/nerln/paranco\n\n"
                "  Open it, add a route from Voice Memos to that folder, install its agent. "
                "Everything after\n  that reads an ordinary folder.",
                style="yellow", markup=False, highlight=False)
            raise typer.Exit(1)
        console.print(f"reading what paranco lifted into {INBOX}",
                      style="dim", markup=False, highlight=False)

    s = _settings(language, None, min_speakers, max_speakers, False)
    if once:
        _run_folder_once(folder, s)
        return
    _watch(folder, s, create=False,
           report=lambda m: console.print(m, style="dim", markup=False, highlight=False))


def _run_folder_once(folder: Path, s) -> None:
    """Everything in the folder that has not been done, then stop.

    For a machine that is not left running, and for the first pass over a library
    that already has a year of recordings in it.
    """
    from .audio import is_audio
    from .watch import already_done, ledger_for

    done_dir = ledger_for(folder)
    already = {p.name for p in done_dir.glob("*")}
    waiting = [p for p in sorted(folder.iterdir())
               if p.is_file() and is_audio(p) and p.name not in already]
    elsewhere = [p for p in waiting if already_done(p)]
    if elsewhere:
        for path in elsewhere:
            (done_dir / path.name).touch()
        waiting = [p for p in waiting if p not in elsewhere]
        console.print(f"{len(elsewhere)} already transcribed by the app or by `scriba run`: "
                      "added to the list of what is done.", markup=False, highlight=False)
    if not waiting:
        console.print("Nothing new in the library.", markup=False, highlight=False)
        return

    console.print(f"{len(waiting)} recordings to do.", markup=False, highlight=False)
    for path in waiting:
        console.rule(f"[bold]{path.name}")
        try:
            _run_one(path, s, None, "Voice Memos")
            (done_dir / path.name).touch()
        except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as e:
            console.print(f"  {_readable(e)}", style="red", markup=False, highlight=False)


@app.command()
def whoami(
    folder: Path = typer.Argument(..., help="Folder of recordings to scan"),
    name: str = typer.Option(None, "--name", "-n",
                             help="Enroll the recurring voice under this name"),
    min_speech: float = typer.Option(20.0, "--min-speech",
                                     help="Ignore speakers with less speech than this"),
    include_video: bool = typer.Option(False, "--include-video",
                                       help="Also scan video files, not just voice recordings"),
):
    """Find the voice that recurs across your recordings, and calibrate on it.

    Most of your own recordings have you in them. The voice present in the most of
    them is you, and nobody has to label anything for that to work.

    Only diarization runs, never transcription, so scanning hours of audio takes
    minutes. Recordings already processed are read from the cache.
    """
    from . import recurring

    s = Settings.load()
    samples = recurring.scan(folder, s, min_speech=min_speech,
                             include_video=include_video,
                             report=lambda m: console.print(m, style="dim",
                                                            markup=False, highlight=False))
    if len(samples) < 2:
        console.print("[red]Not enough speakers found to compare.[/red]")
        raise typer.Exit(1)

    sims = recurring.cross_file_similarities(samples)
    cut, note = recurring.suggest_threshold(sims)

    console.print(f"\n[bold]{len(samples)} speakers across {len({x.file for x in samples})} "
                  f"recordings, {len(sims)} cross-recording comparisons[/bold]")
    console.print(f"  similarity: lowest {sims[0]:.3f}, median {sims[len(sims)//2]:.3f}, "
                  f"highest {sims[-1]:.3f}")
    if cut:
        console.print(f"  suggested threshold: [bold]{cut:.2f}[/bold]  ({note})")
        console.print(f"  currently set to {s.voice_match_threshold:.2f}")
    else:
        console.print(f"  {note}")

    threshold = cut or s.voice_match_threshold
    try:
        groups = recurring.cluster(samples, threshold)
    except ValueError as exc:
        console.print(f"\n[yellow]Cannot group these voices: {exc}[/yellow]")
        console.print("Either no voice recurs across these recordings, or they were "
                      "made in conditions too different to link up.")
        raise typer.Exit(0)
    top = groups[0] if groups else None
    if top is None or len(top.files) < 2:
        console.print("\n[yellow]No voice appears in more than one recording.[/yellow]")
        raise typer.Exit(0)

    table = Table(show_header=True, header_style="bold")
    for col in ("voice", "recordings", "speech", "listen to"):
        table.add_column(col)
    for i, g in enumerate(groups[:5], 1):
        if len(g.files) < 2:
            continue
        best = max(g.samples, key=lambda x: x.speech_seconds)
        table.add_row(
            f"{i}" + ("  (most recurring)" if i == 1 else ""),
            str(len(g.files)),
            f"{g.speech_seconds / 60:.0f} min",
            f"{best.file.name} at {int(best.longest_start // 60)}:"
            f"{int(best.longest_start % 60):02d}",
        )
    console.print(table)

    console.print(f"\nThe most recurring voice is in [bold]{len(top.files)} of "
                  f"{len({x.file for x in samples})}[/bold] recordings.")
    for sample in sorted(top.samples, key=lambda x: -x.speech_seconds)[:6]:
        console.print(f"  {sample.file.name}  {sample.label}  "
                      f"{sample.speech_seconds / 60:.0f} min  "
                      f"listen at {int(sample.longest_start // 60)}:"
                      f"{int(sample.longest_start % 60):02d}",
                      style="dim", markup=False, highlight=False)

    if not name:
        console.print("\nListen to a couple of those, and if that voice is you:")
        console.print(f'  [bold]scriba whoami "{folder}" --name "Your name"[/bold]')
        return

    from .voices import VoiceRegistry
    kept, left_out = recurring.to_enroll(top, name, min_speech=s.voice_min_speech_sec)
    for sample, why in left_out:
        console.print(f"  not filed: {sample.file.name}  {sample.label}: {why}",
                      style="yellow", markup=False, highlight=False)
    reg = VoiceRegistry()
    for sample in kept:
        reg.enroll(name, sample.embedding, source=sample.file.name, origin=sample.origin)
    reg.save()
    console.print(f"\n[green]Enrolled {name}[/green] from {len(kept)} recordings. "
                  "Prints from different days and rooms are what make the matching hold up.")


@app.command(hidden=True)
def info(file: Path):
    """Job status as JSON. This is the channel the macOS app talks through.

    Hidden: it is a wire format, and a list of things a person can do should not
    have a wire format in it.
    """
    job = _open_job(file)
    turns_path = job.dir / "turns.json"
    payload = {
        "job_dir": str(job.dir),
        "source": str(job.source),
        "state": job.state,
        "turns": json.loads(turns_path.read_text()) if turns_path.exists() else [],
        "outputs": sorted(str(p) for p in (job.dir / "output").glob("*")) ,
        "dossier": str(job.dir / "who-is-who.md"),
        "audio": str(job.wav),
    }
    print(json.dumps(payload, ensure_ascii=False, default=str))


@app.command()
def export(
    files: list[Path] = typer.Argument(..., help="Recordings already transcribed"),
):
    """Write the documents again from what is cached. Transcribes nothing.

    For when a format is added, an output file is lost, or the shape of the
    document changes. `run` would do it too, and would re-transcribe the audio
    whenever a setting the cache keys on has moved since.
    """
    refused = False
    for f in files:
        try:
            job = _open_job(f, report=lambda m: console.print(f"  {m}", style="dim",
                                                              markup=False, highlight=False))
            # A run sets the typed names aside while it separates the voices, and documents
            # written in that moment took the state without them for the last word.
            job._refuse_if_running()
            res = job.rewrite()
        except (OSError, RuntimeError, ValueError) as exc:
            if len(files) == 1:
                raise
            # One that cannot be written now says nothing about the ones after it.
            refused = True
            console.print(f"{f.name}: not written. {exc}", style="red",
                          markup=False, highlight=False)
            continue
        console.print(f"{f.name}: {len(res.outputs)} files", markup=False, highlight=False)
    if refused:
        raise typer.Exit(1)


@app.command(hidden=True)
def words(file: Path):
    """Write words.json for a job transcribed before the player existed. Prints its path.

    From the cached transcript and diarization: no model is loaded, it takes
    seconds. Hidden, like `info`: it is the app's channel, not something a person
    types.
    """
    from . import diarize
    from .config import write_atomic

    job = _open_job(file, report=lambda m: None)
    out = job.dir / "words.json"
    if not out.exists():
        transcript, dia_path = job.dir / "transcript.json", job.dir / "diarization.json"
        if not transcript.exists():
            console.print("This recording has no transcript yet.", style="red", markup=False)
            raise typer.Exit(1)
        data = json.loads(transcript.read_text())
        segments = data["segments"]
        if dia_path.exists():
            dia = diarize.Diarization(turns=[
                diarize.SpeakerTurn(start=t["start"], end=t["end"], speaker=t["speaker"])
                for t in json.loads(dia_path.read_text())])
            segments = diarize.attribute(segments, dia,
                                         word_level=data.get("word_level", False))
        write_atomic(out, json.dumps(diarize.word_track(segments), ensure_ascii=False))
    print(out)


@app.command()
def conversations(
    file: Path = typer.Argument(..., help="A recording already transcribed with diarization"),
    owner: str = typer.Option(None, "--owner",
                              help="Whose recording it is, by voice label or name; "
                                   "default: the voice with the most speech"),
    model: str = typer.Option("qwen3:8b", "--model", help="Ollama model for the summaries"),
    language: str = typer.Option("it", "--language",
                                 help="Language of the summaries and the index: it, es, en"),
    gap: float = typer.Option(60.0, "--gap",
                              help="Seconds of silence after which a new conversation starts"),
    keep_language: bool = typer.Option(False, "--keep-language",
                                       help="Do not transcribe again the conversations "
                                            "in another language"),
    no_summary: bool = typer.Option(False, "--no-summary", help="Split only, no summaries"),
    languages: str = typer.Option("it,es,en,fr,de,pt,ca", "--languages",
                                  help="Languages a conversation may be transcribed again in"),
):
    """Split one long recording into its conversations, with who, what and what next.

    For a day at a fair or an evening of introductions: one recording, many people.
    Each conversation gets its own transcript, in its own language, a short summary
    and the next step, and an index lists them all. Works on the cache of a finished
    run; the summaries come from a model running on this Mac (Ollama).
    """
    from . import conversations as conv
    from .pipeline import Job

    job = Job(file, report=lambda m: console.print(f"  {m}", style="dim",
                                                   markup=False, highlight=False))
    try:
        written = conv.run(job, owner=owner, model=model, language=language,
                           keep_language=keep_language, summaries=not no_summary,
                           long_gap=gap,
                           languages=tuple(x.strip() for x in languages.split(",") if x.strip()))
    except Exception as exc:
        _mark_error(exc)
        console.print(_readable(exc), style="red", markup=False, highlight=False)
        raise typer.Exit(1)
    console.print(f"{file.name}: {len(written) - 2} conversations, index at {written[0]}",
                  markup=False, highlight=False)


@app.command()
def show(
    file: Path = typer.Argument(..., help="A recording already processed"),
    reveal: bool = typer.Option(False, "--reveal", help="Open the folder in the Finder"),
):
    """Where the document for this recording is, and what else was written.

    The run prints a list of paths and then scrolls away. Coming back to a
    recording a week later, the job folder is a slug with a hash on the end and
    the answer to "where did that go" was to open files until one matched.
    """
    import subprocess

    job = _open_job(file)
    outdir = job.dir / "output"
    written = sorted(outdir.glob("*")) if outdir.exists() else []
    if not written:
        console.print(f"Nothing written for {file.name} yet. Run it first:",
                      markup=False, highlight=False)
        console.print(f'  scriba run "{file}"', markup=False, highlight=False)
        raise typer.Exit(1)

    main = next((p for p in written if p.name.endswith("(source).md")), written[0])
    console.print(str(main), markup=False, highlight=False)
    for p in written:
        if p != main:
            console.print(f"  {p.name}", style="dim", markup=False, highlight=False)
    if reveal:
        subprocess.run(["open", "-R", str(main)], check=False)


@app.command()
def dossier(file: Path):
    """Print the "who is who" briefing for a recording that has already been processed."""
    job = _open_job(file)
    path = job.dir / "who-is-who.md"
    if not path.exists():
        console.print("[red]No briefing yet: run `scriba run` first.[/red]")
        raise typer.Exit(1)
    console.print(path.read_text(), markup=False, highlight=False)


def _job_dir(target: Path) -> Path:
    """The working folder for a recording, whether or not the recording is still there.

    Everything a check needs is cached in the job folder: the 16 kHz audio, the
    transcript, the diarization. Requiring the original file as well meant that
    moving a voice memo off the Desktop after processing it made the work
    unreachable, with a "file not found" naming a file nobody was asking about.
    """
    from .config import JOBS_DIR
    from .pipeline import as_on_disk, job_slug

    target = Path(target).expanduser()
    # A job folder is one by where it is, not by how far it got. Requiring a
    # transcript inside it meant a folder that failed before transcribing was
    # taken for a recording, given a slug of its own path, and "deleted" with
    # nothing removed: the row came straight back in the app.
    if target.is_dir() and (
            (target / "transcript.json").exists() or (target / "state.json").exists()
            or target.resolve().parent == JOBS_DIR.resolve()):
        return target
    if target.exists():
        return JOBS_DIR / job_slug(as_on_disk(target.resolve()))
    for candidate in (JOBS_DIR / target.name, *sorted(JOBS_DIR.glob(f"{target.name}-*"))):
        if candidate.is_dir():
            return candidate
    raise typer.BadParameter(
        f"no recording or job folder called {target.name}. "
        "`scriba jobs list` shows what has been processed.")


@app.command()
def verify(
    file: Path = typer.Argument(..., help="A recording already transcribed"),
    listen: bool = typer.Option(False, "--listen",
                                help="Also build a blind listening test of the disagreements"),
):
    """Check the transcript against a second engine and report where they disagree.

    A transcript reads exactly the same whether it is right or whether a sentence
    has been filed thirteen seconds from where it was said. This runs the other
    engine over the same audio, puts both through the same aligner, and prints the
    places the two disagree. It changes nothing: the answer is a list of seconds
    worth listening to.
    """
    from . import verify as _verify
    from .config import Settings
    from .export import hhmmss

    job_dir = _job_dir(file)
    rep = _verify.run(job_dir, Settings.load(),
                      report=lambda m: console.print(f"  {m}", style="dim",
                                                     markup=False, highlight=False))

    console.print(
        f"{rep.compared} words compared against {rep.engine}: "
        f"median difference {rep.median_offset:.2f}s, "
        f"{rep.within_one_second:.0%} within a second",
        markup=False, highlight=False)
    if not rep.zones:
        console.print("The two engines put every word in the same place.",
                      markup=False, highlight=False)
    for z in rep.zones:
        moved = z.other_start - z.start
        note = " and this changes who is credited with it" if z.changes_speaker else ""
        console.print(
            f"  {hhmmss(z.start)}  the transcript places {z.words} "
            f"word{'s' if z.words != 1 else ''} {abs(moved):.0f}s "
            f"{'late' if moved > 0 else 'early'}{note}: {z.text[:60]}",
            markup=False, highlight=False)
    for sil in rep.silences:
        # The loudest thing this check can find, so it goes above the counts. The
        # words are the other engine's, shown so somebody can decide in a second
        # whether that stretch mattered.
        console.print(
            f"  {hhmmss(sil.start)}  nothing in the transcript for "
            f"{sil.end - sil.start:.0f}s, where {rep.engine} heard "
            f"{sil.words_there} words: {sil.text[:70]}",
            style="yellow", markup=False, highlight=False)
    if rep.only_here or rep.only_there:
        console.print(
            f"  words only one engine heard: {rep.only_here} in the transcript, "
            f"{rep.only_there} in the {rep.engine} pass",
            style="dim", markup=False, highlight=False)

    if listen:
        import subprocess
        import sys
        tool = Path(__file__).resolve().parent.parent / "tools" / "compare-engines.py"
        subprocess.run([sys.executable, str(tool), str(job_dir)], check=False)


voices_app = typer.Typer(help="The voice print registry.")
app.add_typer(voices_app, name="voices")


@voices_app.command("list")
def voices_list():
    """Who is in the registry."""
    from .voices import VoiceRegistry

    reg = VoiceRegistry()
    rows = reg.summary()
    if not rows:
        console.print("Registry empty. It fills itself as you use [bold]scriba name[/bold].")
        return
    table = Table(show_header=True, header_style="bold")
    for col in ("name", "aliases", "prints", "recordings", "updated"):
        table.add_column(col)
    for r in rows:
        table.add_row(r["name"], r["aliases"], str(r["prints"]),
                      str(r["recordings"]), r["updated"][:10])
    console.print(table)


@voices_app.command("forget")
def voices_forget(name: str):
    """Remove a person from the registry."""
    from .voices import VoiceRegistry
    reg = VoiceRegistry()
    if reg.forget(name):
        reg.save()
        console.print(f"[green]Removed: {name}[/green]")
    else:
        console.print(f"[yellow]Not found: {name}[/yellow]")


@voices_app.command("rename")
def voices_rename(old: str, new: str):
    """Change a person's name without losing the voice prints."""
    from .voices import VoiceRegistry
    reg = VoiceRegistry()
    if reg.rename(old, new):
        reg.save()
        console.print(f"[green]{old} → {new}[/green]")
    else:
        console.print(f"[yellow]Not found: {old}[/yellow]")


jobs_app = typer.Typer(help="What scriba has processed, and what it is keeping.")
app.add_typer(jobs_app, name="jobs")


@jobs_app.command("list")
def jobs_list(
    full: bool = typer.Option(False, "--full", help="Show disk use per job"),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable, for the app"),
):
    """Every recording scriba has touched, and how far it got.

    Worth having because the job folder is not something anybody browses: the names
    are slugs with a hash on the end, and "did I ever transcribe that one" is a
    question with no other way to answer it.
    """
    from .jobs import inventory

    rows = inventory()
    if as_json:
        print(json.dumps([{
            "job_dir": str(r.path),
            "source": r.source_name,
            "source_path": r.source_path,
            "recorded": r.recorded,
            "recorded_source": r.recorded_source,
            "duration": r.duration,
            "state": r.state,
            "names": r.names,
            "speakers": r.speakers,
            "size_mb": round(r.size_mb, 1),
            "has_output": r.has_output,
            "archived": r.archived,
            "collection": r.collection,
            "failed": r.failed,
            "voices_missing": r.voices_missing,
            "running": r.running,
            "chosen_language": r.chosen_language,
            "chosen_speakers": r.chosen_speakers,
        } for r in rows], ensure_ascii=False))
        return
    if not rows:
        console.print("Nothing processed yet.")
        return

    table = Table(show_header=True, header_style="bold")
    for col in ("recording", "recorded", "length", "state", "speakers"):
        table.add_column(col)
    if full:
        table.add_column("on disk")

    for r in rows:
        cells = [
            r.source_name,
            r.recorded or "-",
            f"{r.duration / 60:.0f} min" if r.duration else "-",
            r.state,
            ", ".join(r.names.values()) if r.names else (str(r.speakers) if r.speakers else "-"),
        ]
        if full:
            cells.append(f"{r.size_mb:.0f} MB")
        table.add_row(*cells)
    console.print(table)

    total = sum(r.size_mb for r in rows)
    audio = sum(r.audio_mb for r in rows)
    console.print(f"\n{len(rows)} jobs, {total:.0f} MB, of which {audio:.0f} MB is "
                  f"prepared audio that can be rebuilt from the source.")


@jobs_app.command("archive")
def jobs_archive(
    names: list[str] = typer.Argument(..., help="Job folder names, or the recordings"),
    undo: bool = typer.Option(False, "--undo", help="Put them back in the list"),
):
    """Take recordings out of the everyday list without deleting anything.

    A flag on the job, not a move and not a deletion: every byte stays where it
    was and `scriba export` still finds it. What gets tidied is the list.
    """
    from . import jobs as _jobs

    for name in names:
        job_dir = _job_dir(Path(name))
        _jobs.archive(job_dir, value=not undo)
        console.print(f"{'restored' if undo else 'archived'}: {job_dir.name}",
                      markup=False, highlight=False)


@jobs_app.command("forget")
def jobs_forget(
    names: list[str] = typer.Argument(..., help="Job folder names, or the recordings"),
    with_source: bool = typer.Option(False, "--with-source",
                                     help="Delete the original recording too"),
    yes: bool = typer.Option(False, "--yes", help="Do not ask"),
):
    """Delete jobs. The original recordings are left alone unless you say otherwise.

    Everything in a job folder can be made again from the recording, given the
    minutes of CPU. The recording cannot be made again from anything, which is
    why deleting it is a separate word you have to type.
    """
    from . import jobs as _jobs

    targets = [_job_dir(Path(n)) for n in names]
    # Before the question, so that nobody confirms a deletion that then stops halfway.
    busy = [t for t in targets if _jobs.running_pid(t)]
    targets = [t for t in targets if t not in busy]
    if busy:
        refused = RuntimeError(
            f"Not deleted, because it is being transcribed right now: "
            f"{', '.join(t.name for t in busy)}. Stop it first, or wait until it ends.")
        console.print(str(refused), style="red", markup=False, highlight=False)
        _mark_error(refused)
        if not targets:
            raise typer.Exit(1)
    if not yes:
        what = "and the recordings they came from" if with_source else "keeping the recordings"
        console.print(f"About to delete {len(targets)} job folder(s), {what}:",
                      markup=False, highlight=False)
        for t in targets:
            console.print(f"  {t.name}", style="dim", markup=False, highlight=False)
        if not typer.confirm("Go ahead?"):
            raise typer.Abort()

    freed = sum(_jobs.forget(t, with_source=with_source) for t in targets)
    console.print(f"Deleted {len(targets)}, {freed:.0f} MB freed.",
                  markup=False, highlight=False)
    if busy:
        raise typer.Exit(1)


@jobs_app.command("prune")
def jobs_prune(
    audio: bool = typer.Option(False, "--audio", help="Delete the prepared 16 kHz audio"),
    empty: bool = typer.Option(False, "--empty", help="Delete jobs that produced nothing"),
    earlier: bool = typer.Option(False, "--earlier",
                                 help="Delete the transcripts and documents kept from "
                                      "before a recording was transcribed again"),
    yes: bool = typer.Option(False, "--yes", help="Do it without asking"),
):
    """Reclaim space. Nothing that took CPU to produce goes unless you name it.

    `--audio` drops the prepared WAV, which is the bulk of it and is rebuilt from the
    source in seconds. Transcripts, diarization and voice prints stay.

    `--empty` drops jobs that never produced an output, which is what a failed or
    interrupted run leaves behind.

    `--earlier` drops the copies kept when a recording was transcribed a second time.
    Nothing can make those again, so they go only when asked for.
    """
    from .jobs import inventory, prune

    rows = inventory()
    holding = [r for r in rows if r.earlier_mb]
    if holding and not earlier:
        console.print("Kept from before a recording was transcribed again: "
                      f"{sum(r.earlier_mb for r in holding):.1f} MB in {len(holding)} "
                      "job(s). `scriba jobs prune --earlier` removes it.",
                      style="dim", markup=False, highlight=False)
    targets = prune(rows, audio=audio, empty=empty, kept=earlier, dry_run=True)
    if not targets:
        console.print("Nothing to remove.")
        return

    freed = sum(mb for _, mb in targets)
    console.print(f"About to remove {len(targets)} items, freeing {freed:.0f} MB:")
    # Which recording, not which file. Every prepared audio file is called
    # audio16k.wav, so a list of names read as the same line twelve times over
    # and told you nothing about what you were about to delete.
    by_dir = {r.path: r.source_name for r in rows}
    for path, mb in targets[:12]:
        owner = by_dir.get(path) or by_dir.get(path.parent, path.name)
        what = "the whole job" if path in by_dir else path.name
        console.print(f"  {owner}  ({what})  {mb:.0f} MB", style="dim",
                      markup=False, highlight=False)
    if len(targets) > 12:
        console.print(f"  and {len(targets) - 12} more", style="dim")

    if not yes and not typer.confirm("Go ahead?"):
        console.print("Left alone.")
        return
    prune(rows, audio=audio, empty=empty, kept=earlier, dry_run=False)
    console.print(f"[green]Freed {freed:.0f} MB.[/green]")


@app.command()
def token(value: str = typer.Argument(None, help="Hugging Face token (hf_...)")):
    """Save a Hugging Face token in the Keychain, for a model of your own choice.

    scriba separates the voices without one. A token serves only when
    SCRIBA_DIARIZATION_MODEL names a model on Hugging Face that asks for it.
    """
    if value is None:
        current = hf_token()
        console.print("Token present." if current else "No token configured.")
        console.print("scriba needs none, unless SCRIBA_DIARIZATION_MODEL names another model.")
        console.print("Usage: [bold]scriba token hf_xxxxxxxx[/bold]")
        return
    keychain_set(value.strip())
    console.print("[green]Saved in the Keychain.[/green]")


_YES = {"1", "true", "yes", "on", "si", "sì"}
_NO = {"0", "false", "no", "off"}


@app.command()
def settings(
    show: bool = typer.Option(True, "--show/--no-show"),
    set_: list[str] = typer.Option(None, "--set", help="key=value"),
):
    """Read and write the settings."""
    s = Settings.load()
    for item in (set_ or []):
        k, v = item.split("=", 1)
        if not hasattr(s, k):
            console.print(f"[red]unknown setting: {k}[/red]")
            raise typer.Exit(1)
        # The declared type, not the current value. Picking the coercion from
        # the value meant that a field sitting at its None default (min_speakers,
        # max_speakers) stored the string "2", and the next Settings.load()
        # compared a string against an int.
        declared = str(Settings.__dataclass_fields__[k].type)
        optional = "None" in declared
        if optional and v.strip().lower() in {"none", "null", ""}:
            # The way to say "let it work it out": min_speakers and max_speakers
            # both mean "as many as it finds" when unset, and there was no way to
            # get back there once a number had been stored.
            setattr(s, k, None)
            continue
        cur = getattr(s, k)
        if cur is None:
            if "int" in declared:
                cur = 0
            elif "float" in declared:
                cur = 0.0
        if isinstance(cur, bool):
            # A word that is neither used to be stored as false: `=on` turned a
            # setting off and said nothing.
            word = v.strip().lower()
            if word not in _YES | _NO:
                console.print(f"{k} takes true or false, not {v!r}", style="red",
                              markup=False)
                raise typer.Exit(1)
            v2: object = word in _YES
        elif isinstance(cur, int) and not isinstance(cur, bool):
            v2 = int(v)
        elif isinstance(cur, float):
            v2 = float(v)
        elif isinstance(cur, list):
            v2 = [x.strip() for x in v.split(",") if x.strip()]
        else:
            v2 = v
        setattr(s, k, v2)
    if set_:
        s.save()
    if show:
        console.print_json(json.dumps(asdict(s), ensure_ascii=False))
        console.print(f"[dim]{DATA_DIR}[/dim]")


def _mark_error(exc: BaseException) -> None:
    """One line an application can find, when one is listening.

    The markers are noise in a terminal, so they are printed only when the
    process was started with SCRIBA_MARKERS set, which the macOS app does. The
    text is the raw message, marker and all, so the token marker inside it
    survives too: the app tells that failure apart from the others by it.
    """
    from .pipeline import ERR_MARK

    if not os.environ.get("SCRIBA_MARKERS"):
        return
    # All of it, on one line. Only the first line used to be sent, and an
    # exception that begins with a short heading ("could not load X:", then the
    # cause underneath) reached the app as the heading and nothing else.
    message = _one_line(str(exc), type(exc).__name__)
    # Plain print, not the console: a marker split over two lines is a marker
    # nobody finds, and this is the one line that must never be.
    print(f"{ERR_MARK} {message}", flush=True)


def _one_line(text: str, fallback: str = "") -> str:
    """The text on one line: each line stripped, the empty ones dropped, a space between."""
    return " ".join(line.strip() for line in text.splitlines() if line.strip()) or fallback


def _readable(exc: BaseException) -> str:
    """The engine's message without the marker the app reads it by.

    ERR_NO_TOKEN exists so the Swift side can recognise this one failure without
    matching on its wording. In a terminal it is noise, and it was being printed
    verbatim: the app strips it and the person at the keyboard did not.
    """
    from .pipeline import ERR_NO_TOKEN

    return str(exc).replace(ERR_NO_TOKEN, "").strip()


def main() -> None:
    """Run the app, and turn the failures we expect into one readable line.

    Without this, each of these arrives as a forty-line rich traceback with the
    useful sentence somewhere in the middle. The missing-token message especially
    is written to tell you exactly which command to run, and it was landing at the
    bottom of a decorated stack dump where nobody would read it.

    Anything not listed here still raises with its traceback, which is right for a
    bug: an unexpected failure should look unexpected.
    """
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped.[/yellow] Finished stages stay cached.")
        sys.exit(130)
    except FileNotFoundError as exc:
        console.print(f"[red]File not found:[/red] {exc.filename or exc}")
        sys.exit(1)
    except json.JSONDecodeError as exc:
        console.print(f"[red]A cached file is corrupted:[/red] {exc}")
        console.print("Delete that job folder under ~/.scriba/jobs and run it again.")
        sys.exit(1)
    except (ValueError, RuntimeError) as exc:
        # The engine raises these for failures it can explain, with the
        # explanation already written. Print it and get out of the way.
        console.print(_readable(exc), style="red", markup=False, highlight=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
