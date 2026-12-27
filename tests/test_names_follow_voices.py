"""A name belongs to a voice, not to a label.

The recordings here are three invented people talking in turns, and a diarizer that is
told what to answer. What changes from one run to the next is only which label each
person gets, which is what pyannote does. The registry is the real one, over vectors of
eight numbers: each person is an axis, so nobody resembles anybody else by accident.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from scriba import asr, audio, config, diarize as D, pipeline, relabel
from scriba import voices as V
from scriba.config import Settings

AXES = {"ada": 0, "rafiq": 1, "bea": 2}
# (who, start, end, words). Ada 60 s, Rafiq 50 s, Bea 45 s.
TALK = [
    ("ada", 0.0, 30.0, "Io sono quella del contratto."),
    ("rafiq", 30.0, 55.0, "Io invece non firmo."),
    ("bea", 55.0, 100.0, "Io ho portato i disegni."),
    ("ada", 100.0, 130.0, "Allora lo rileggiamo insieme."),
    ("rafiq", 130.0, 155.0, "Va bene, ma senza fretta."),
]


def voice(who: str, colour: float = 0.0) -> np.ndarray:
    """A print of this person. `colour` is another day or another room."""
    v = np.zeros(8, dtype=np.float32)
    v[AXES[who]], v[7] = 1.0, colour
    return v


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    root = tmp_path / "scriba-home"
    voices = root / "voices"
    (root / "jobs").mkdir(parents=True)
    monkeypatch.setenv("SCRIBA_HOME", str(root))
    for module, name, value in (
            (config, "DATA_DIR", root), (config, "VOICES_DIR", voices),
            (config, "JOBS_DIR", root / "jobs"), (pipeline, "JOBS_DIR", root / "jobs"),
            (config, "SETTINGS_PATH", root / "settings.json"), (V, "VOICES_DIR", voices),
            (V, "REGISTRY_PATH", voices / "registry.json"),
            (V, "EMB_PATH", voices / "embeddings.npy")):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(audio, "probe", lambda p: audio.AudioInfo(
        path=p, duration=155.0, sample_rate=16_000, channels=1, codec="aac"))
    monkeypatch.setattr(audio, "prepare", lambda src, dest, **kw: dest.write_bytes(b"RIFF"))
    monkeypatch.setattr(audio, "is_digital_silence", lambda p: False)
    monkeypatch.setattr(pipeline, "hf_token", lambda: "hf_invented")
    monkeypatch.setattr(pipeline, "model_cache_problem", lambda: None)
    monkeypatch.setattr(D, "_pick_device", lambda wanted: "cpu")
    monkeypatch.setattr(asr, "transcribe", lambda wav, s, **kw: asr.Transcript(
        segments=[{"start": a, "end": b, "text": t} for _, a, b, t in TALK],
        language="it", word_level=False))
    return root


class Room:
    """One recording, and what the diarizer will say about it next."""

    def __init__(self, folder, monkeypatch, name="colloquio.m4a"):
        folder.mkdir(exist_ok=True)
        self.source = folder / name
        self.source.write_bytes(name.encode())
        self.log: list[str] = []
        self._patch = monkeypatch
        self.colour = 0.0

    def hears(self, labels: dict[str, str], prints: dict[str, np.ndarray] | None = None,
              talk=TALK, without: tuple[str, ...] = ()):
        """`labels` says which label each person gets. Two people can get the same one."""
        made: dict[str, list] = {}
        for who, a, b, _ in talk:
            made.setdefault(labels[who], []).append((b - a) * voice(who, self.colour))
        emb = {l: np.sum(v, axis=0).astype(np.float32) for l, v in made.items()
               if l not in without}
        emb.update(prints or {})
        dia = D.Diarization(turns=[D.SpeakerTurn(a, b, labels[who]) for who, a, b, _ in talk],
                            embeddings=emb)
        self._patch.setattr(D, "run", lambda wav, **kw: dia)
        return self

    def job(self, people: int | None = None, **settings) -> pipeline.Job:
        return pipeline.Job(self.source, Settings(
            language="it", min_speakers=people, max_speakers=people, **settings),
            report=self.log.append)

    def run(self, people: int | None = None, **settings) -> "Room":
        job = self.job(people, **settings)
        self.result = job.run()
        return self

    @property
    def state(self) -> dict:
        return json.loads(self.job().state_path.read_text())

    def said_by(self) -> dict[str, str]:
        """Who the finished document puts over each person's first sentence."""
        doc = next(p for p in self.job().dir.glob("output/*(source).md")).read_text()
        out = {}
        for who, _, _, text in TALK:
            line = next(x for x in doc.splitlines() if text in x)
            out.setdefault(who, line.split("**")[1])
        return out


@pytest.fixture
def room(tmp_path, monkeypatch):
    return Room(tmp_path / "memos", monkeypatch)


def filed() -> dict[str, list[str]]:
    """Whose voice each person on file is recognised by."""
    reg = V.VoiceRegistry()
    people = {axis: who for who, axis in AXES.items()}
    return {p.name: sorted(people[int(np.argmax(v))] for v in reg.vectors_of(p))
            for p in reg.people.values()}


ONE = {"ada": "SPEAKER_00", "rafiq": "SPEAKER_01", "bea": "SPEAKER_02"}
OTHER = {"ada": "SPEAKER_02", "rafiq": "SPEAKER_00", "bea": "SPEAKER_01"}
NAMES = {"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq", "SPEAKER_02": "Bea"}
EVERYBODY = {"ada": "Ada", "rafiq": "Rafiq", "bea": "Bea"}


# --------------------------------------------------------------------------- #
# 1. the voices are separated again
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("enroll", [True, False])
def test_typed_names_follow_the_voices_to_their_new_labels(room, enroll):
    room.hears(ONE).run().job().set_names(NAMES, enroll=enroll)
    assert room.said_by() == EVERYBODY

    room.hears(OTHER).run(people=3)

    assert room.said_by() == EVERYBODY
    assert room.state["typed"] == {"SPEAKER_02": "Ada", "SPEAKER_00": "Rafiq",
                                   "SPEAKER_01": "Bea"}
    assert any("Ada was SPEAKER_00 and is SPEAKER_02 now" in line for line in room.log)


def test_force_diar_carries_them_too(room):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    room.hears(OTHER).job().run(force="diar")
    assert room.said_by() == EVERYBODY


def test_saving_after_that_files_each_print_under_its_own_name(room):
    room.hears(ONE).run().job().set_names(NAMES)
    room.colour = 0.3
    room.hears(OTHER).run(people=3)
    room.job().set_names({"SPEAKER_02": "Ada", "SPEAKER_00": "Rafiq"})
    assert filed() == {"Ada": ["ada"], "Rafiq": ["rafiq"], "Bea": ["bea"]}


def test_a_name_whose_voice_was_two_people_is_not_guessed(room):
    """The reason for running it again: Ada and Bea had come out as one voice."""
    both = {"ada": "SPEAKER_00", "bea": "SPEAKER_00", "rafiq": "SPEAKER_01"}
    room.hears(both).run(people=2).job().set_names(
        {"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"}, enroll=False)

    room.hears(OTHER).run(people=3)

    said = room.said_by()
    assert said["rafiq"] == "Rafiq"
    assert "Ada" not in said.values()
    # Kept, offered on the voices it may be, and said.
    left = room.state["names_unplaced"]
    assert [(w["name"], sorted(w["maybe"])) for w in left] == [
        ("Ada", ["SPEAKER_01", "SPEAKER_02"])]
    assert room.state["matches"]["SPEAKER_02"]["candidate"] == "Ada"
    assert any("Ada could not be carried over" in line for line in room.log)
    payload = json.loads(next(room.job().dir.glob("output/*.json")).read_text())
    assert payload["meta"]["names_not_carried"] == ["Ada"]

    room.job().set_names({"SPEAKER_02": "Ada"})
    assert room.said_by()["ada"] == "Ada"
    assert room.state["names_unplaced"] == []
    assert filed() == {"Ada": ["ada"]}


def test_the_document_says_which_names_could_not_be_carried(room):
    both = {"ada": "SPEAKER_00", "bea": "SPEAKER_00", "rafiq": "SPEAKER_01"}
    room.hears(both).run(people=2).job().set_names({"SPEAKER_00": "Ada"}, enroll=False)
    room.hears(OTHER).run(people=3)
    doc = next(room.job().dir.glob("output/*(source).md")).read_text()
    (line,) = [x for x in doc.splitlines() if "Ada" in x]
    assert line.startswith("- **Nomi senza una voce**: Ada. Un nome dato a una voce")

    # Given to its voice, it is a name like the others.
    room.job().set_names({"SPEAKER_02": "Ada"}, enroll=False)
    doc = next(room.job().dir.glob("output/*(source).md")).read_text()
    assert "Nomi senza una voce" not in doc and "**Ada** [" in doc


def test_the_print_of_a_voice_that_was_two_people_goes_when_its_name_finds_a_place(room):
    both = {"ada": "SPEAKER_00", "bea": "SPEAKER_00", "rafiq": "SPEAKER_01"}
    room.hears(both).run(people=2).job().set_names({"SPEAKER_00": "Ada"})
    room.hears(OTHER).run(people=3)
    room.job().set_names({"SPEAKER_02": "Ada", "SPEAKER_01": "Bea"})

    reg = V.VoiceRegistry()
    assert reg.match(voice("bea")).person.name == "Bea"
    assert len(reg.by_name("Ada").rows) == 1


def test_a_name_that_was_left_out_comes_back_with_its_voice(room):
    both = {"ada": "SPEAKER_00", "bea": "SPEAKER_00", "rafiq": "SPEAKER_01"}
    room.hears(ONE).run(people=3).job().set_names(NAMES, enroll=False)
    room.hears(both).run(people=2)
    assert room.said_by()["ada"] not in ("Ada", "Bea")
    assert sorted(w["name"] for w in room.state["names_unplaced"]) == ["Ada", "Bea"]

    room.hears(OTHER).run(people=3)

    assert room.said_by() == EVERYBODY
    assert room.state["names_unplaced"] == []


def test_one_person_cut_in_two_and_named_twice_is_put_together(room):
    cut = [("ada", 0.0, 30.0, ""), ("rafiq", 30.0, 55.0, ""), ("bea", 100.0, 130.0, "")]
    halves = {"ada": "SPEAKER_00", "rafiq": "SPEAKER_01", "bea": "SPEAKER_02"}
    room.hears(halves, talk=cut).run(people=3).job().set_names(
        {"SPEAKER_00": "Ada", "SPEAKER_02": "Ada"}, enroll=False)
    whole = [("ada", 0.0, 30.0, ""), ("rafiq", 30.0, 55.0, ""), ("ada", 100.0, 130.0, "")]
    room.hears({"ada": "SPEAKER_01", "rafiq": "SPEAKER_00"}, talk=whole).run(people=2)
    assert room.state["typed"] == {"SPEAKER_01": "Ada"}


def test_three_quarters_of_each_other_is_the_line():
    old = [(0.0, 100.0, "A")]
    assert relabel.follow(old, [(0.0, 76.0, "X"), (76.0, 100.0, "Y")]) == {"A": "X"}
    assert relabel.follow(old, [(0.0, 74.0, "X"), (74.0, 100.0, "Y")]) == {}
    assert relabel.follow(old, [(0.0, 130.0, "X")]) == {"A": "X"}
    assert relabel.follow(old, [(0.0, 140.0, "X")]) == {}


def test_a_print_can_say_no_and_not_yes():
    old, new = [(0.0, 60.0, "A")], [(0.0, 60.0, "X"), (60.0, 120.0, "Y")]
    here = {"A": voice("ada")}
    assert relabel.follow(old, new, old_prints=here, new_prints={
        "X": voice("ada", 0.2), "Y": voice("rafiq")}) == {"A": "X"}
    assert relabel.follow(old, new, old_prints=here, new_prints={
        "X": voice("rafiq"), "Y": voice("ada")}) == {}
    # Prints of another model resemble nothing here, and then the times decide.
    assert relabel.follow(old, new, old_prints=here, new_prints={
        "X": voice("rafiq"), "Y": voice("bea")}) == {"A": "X"}


def test_two_names_never_land_on_one_voice():
    old = [(0.0, 60.0, "A"), (0.0, 58.0, "B")]
    assert relabel.follow(old, [(0.0, 60.0, "X")]) == {}


# --------------------------------------------------------------------------- #
# 2. a run that stops half way, and voices that are not the document's
# --------------------------------------------------------------------------- #

def test_a_run_stopped_after_the_voices_leaves_nothing_to_name(room, monkeypatch):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    room.hears(OTHER)
    with monkeypatch.context() as m:
        m.setattr(pipeline.Job, "identify", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
        with pytest.raises(RuntimeError):
            room.run(people=3)

    with pytest.raises(ValueError, match="scriba export"):
        room.job().set_names({"SPEAKER_00": "Ada"})
    assert filed() == {}

    room.job().rewrite()                       # no model, and the names are right
    assert room.said_by() == EVERYBODY


def test_a_run_stopped_between_the_voices_and_their_prints(room, monkeypatch):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    room.hears(OTHER)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_savez_atomic",
                  lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("stopped")))
        with pytest.raises(RuntimeError):
            room.run(people=3)
    assert room.job().speaker_labels() == set()

    room.run(people=3)

    assert room.said_by() == EVERYBODY


def make_old(room, labels):
    """What `whoami` left before this: new voices beside an old document, and a state
    that does not say so."""
    job = room.hears(labels).job()
    dia = D.run(None)
    (job.dir / "diarization.json").write_text(json.dumps(
        [{"start": t.start, "end": t.end, "speaker": t.speaker} for t in dia.turns]))
    np.savez(job.dir / "embeddings.npz", **dia.embeddings)
    for key in ("separation", "typed", "refused", "names_unplaced"):
        job.state.pop(key, None)
    job._save_state()


def test_naming_a_document_whose_voices_are_gone_files_nothing(room):
    """The person did everything right, and Ada's name went on the print of Rafiq."""
    room.hears(ONE).run()
    make_old(room, OTHER)

    room.job().set_names({"SPEAKER_00": "Ada"})

    assert room.said_by()["ada"] == "Ada"
    assert filed() == {}
    assert any("nothing learned" in line for line in room.log)

    room.job().set_names(room.state["typed"])
    assert filed() == {"Ada": ["ada"]}


def test_a_run_over_voices_that_are_not_the_documents_moves_the_names(room):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    make_old(room, OTHER)
    room.run()
    assert room.said_by() == EVERYBODY


# --------------------------------------------------------------------------- #
# 3. correcting and clearing a name
# --------------------------------------------------------------------------- #

def test_a_name_cleared_takes_its_print_back_and_only_that_one(room, tmp_path, monkeypatch):
    monday = Room(tmp_path / "lunedi", monkeypatch).hears(ONE).run()
    monday.job().set_names({"SPEAKER_00": "Ada"})
    room.hears(ONE).run().job().set_names({"SPEAKER_01": "Ada"})
    assert filed() == {"Ada": ["ada", "rafiq"]}

    room.job().set_names({"SPEAKER_01": ""})

    assert filed() == {"Ada": ["ada"]}


def test_a_name_corrected_moves_the_print(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafik", "SPEAKER_01": "Ada"})
    room.job().set_names({"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"})
    assert filed() == {"Ada": ["ada"], "Rafiq": ["rafiq"]}


def test_a_name_corrected_without_learning_still_takes_the_print_back(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq"})
    room.job().set_names({"SPEAKER_00": "Ada"}, enroll=False)
    assert filed() == {}


def test_a_correction_after_a_new_separation_finds_the_print_it_filed(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq"})
    room.colour = 0.3            # the same voice, not the same numbers
    room.hears(OTHER).run(people=3)
    room.job().set_names({"SPEAKER_02": "Ada"})
    assert filed() == {"Ada": ["ada"]}


# --------------------------------------------------------------------------- #
# 4. a wrong recognition is refused once
# --------------------------------------------------------------------------- #

def on_file(name, who, source="altra.m4a"):
    reg = V.VoiceRegistry()
    reg.enroll(name, voice(who, 0.1), source=source)
    reg.save()


def test_a_wrong_recognition_that_is_cleared_stays_cleared(room):
    on_file("Ottavia", "ada")
    room.hears(ONE).run()
    assert room.said_by()["ada"] == "Ottavia"

    room.job().set_names({"SPEAKER_00": ""})
    assert "Ottavia" not in room.said_by().values()
    # The app falls back on the match when there is no name.
    assert room.state["matches"]["SPEAKER_00"]["name"] is None

    room.run()
    assert "Ottavia" not in room.said_by().values()
    room.hears(OTHER).run(people=3)
    assert "Ottavia" not in room.said_by().values()
    # The registry was right about somebody, only not here.
    assert "Ottavia" in filed()


def test_typing_the_name_takes_the_refusal_back(room):
    on_file("Ottavia", "ada")
    room.hears(ONE).run().job().set_names({"SPEAKER_00": ""})
    room.job().set_names({"SPEAKER_00": "Ottavia"})
    assert room.said_by()["ada"] == "Ottavia"
    assert room.state["refused"] == {}


def test_a_recognised_name_is_not_a_typed_one(room):
    """Forget somebody, run again, and the name was still there: set by hand, it said."""
    on_file("Ottavia", "ada")
    room.hears(ONE).run()
    assert room.state["typed"] == {}
    reg = V.VoiceRegistry()
    reg.forget("Ottavia")
    reg.save()
    room.run()
    assert "Ottavia" not in room.said_by().values()


def test_an_old_job_tells_the_two_apart_by_where_the_print_came_from(room):
    on_file("Ottavia", "ada")
    on_file("Rafiq", "rafiq", source="colloquio.m4a")
    room.hears(ONE).run()
    job = room.job()
    job.state["names"]["SPEAKER_02"] = "Bea"
    del job.state["typed"]
    assert job._typed() == {"SPEAKER_01": "Rafiq", "SPEAKER_02": "Bea"}


# --------------------------------------------------------------------------- #
# 5. a voice there is too little of, or no print of
# --------------------------------------------------------------------------- #

def test_a_voice_with_too_little_speech_is_named_and_not_learned(room):
    short = [("ada", 0.0, 30.0, ""), ("rafiq", 30.0, 32.0, "")]
    room.hears(ONE, talk=short).run()

    result = room.job().set_names({"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"})

    assert result.names == {"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"}
    assert filed() == {"Ada": ["ada"]}
    said = next(line for line in room.log if "SPEAKER_01 is Rafiq" in line)
    assert "not be recognised next time" in said and "2s" in said and "8s" in said


def test_a_voice_with_no_print_can_be_named_with_the_others(room):
    room.hears(ONE, without=("SPEAKER_01",)).run()
    assert room.job().speaker_labels() == {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"}
    room.job().set_names({"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"})
    assert room.said_by()["rafiq"] == "Rafiq"
    assert filed() == {"Ada": ["ada"]}
    assert any("no voice print could be made" in line for line in room.log)


# --------------------------------------------------------------------------- #
# 7. one name on two voices, and `whoami`
# --------------------------------------------------------------------------- #

def leaning(who: str, towards: str, how_much: float) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[AXES[towards]], v[3 + AXES[who]] = how_much, (1 - how_much ** 2) ** 0.5
    return v


def test_one_name_on_two_voices_that_differ_stays_on_the_closest(room):
    """Two sisters: 0.90 and 0.80 from Ada, 0.72 from each other."""
    on_file("Ada", "ada")
    room.hears(ONE, prints={"SPEAKER_00": leaning("ada", "ada", 0.9),
                            "SPEAKER_01": leaning("rafiq", "ada", 0.8)}).run()

    said = room.said_by()
    assert said["ada"] == "Ada" and said["rafiq"] != "Ada"
    assert room.state["matches"]["SPEAKER_01"]["candidate"] == "Ada"
    assert any("SPEAKER_01 resembles Ada as well" in line for line in room.log)


def test_one_person_cut_in_two_keeps_the_name_on_both_and_it_is_said(room):
    on_file("Ada", "ada")
    room.hears(ONE, prints={"SPEAKER_01": voice("ada", 0.2)}).run()
    said = room.said_by()
    assert said["ada"] == said["rafiq"] == "Ada"
    assert any("SPEAKER_00 and SPEAKER_01 are both Ada" in line
               or "SPEAKER_01 and SPEAKER_00 are both Ada" in line for line in room.log)


def test_whoami_leaves_a_finished_recording_as_it_is(room, monkeypatch):
    from scriba import recurring

    room.hears(ONE).run(people=3).job().set_names({"SPEAKER_01": "Rafiq"}, enroll=False)
    folder = room.job().dir
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    room.hears(OTHER)

    samples = recurring.scan(room.source.parent, Settings(diarize_device="cpu"),
                             report=lambda m: None)

    assert {s.label: s.named for s in samples} == {
        "SPEAKER_00": "", "SPEAKER_01": "Rafiq", "SPEAKER_02": ""}
    for name in ("diarization.json", "embeddings.npz", "turns.json"):
        assert (folder / name).read_bytes() == before[name]



# --------------------------------------------------------------------------- #
# 8. what a save teaches, and what gets in the way of one
# --------------------------------------------------------------------------- #

def test_a_save_with_nothing_changed_does_not_teach_what_the_registry_denies(room):
    """The app sends every field. Two names were swapped in an old document."""
    on_file("Ada", "ada")
    on_file("Rafiq", "rafiq")
    room.hears(ONE).run()
    job = room.job()
    swapped = {"SPEAKER_00": "Rafiq", "SPEAKER_01": "Ada"}
    job.state.update(names=dict(swapped), typed=dict(swapped))
    job._save_state()

    room.job().set_names(swapped)
    assert filed() == {"Ada": ["ada"], "Rafiq": ["rafiq"]}
    assert any("nothing learned from SPEAKER_00" in line for line in room.log)

    # What the message says to do when the document is the one that is right.
    room.job().set_names({"SPEAKER_00": ""})
    room.job().set_names({"SPEAKER_00": "Rafiq"})
    assert filed()["Rafiq"] == ["ada", "rafiq"]


def test_correcting_the_accent_reaches_the_registry(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Nicolo"})
    room.job().set_names({"SPEAKER_00": "Nicolò"})
    assert filed() == {"Nicolò": ["ada"]}


def test_a_name_in_a_hurry_does_not_respell_somebody_on_file(room):
    on_file("Nicolò", "ada")
    room.hears(ONE).run()
    job = room.job()
    job.state.update(names={}, matches={})
    job._save_state()
    room.job().set_names({"SPEAKER_00": "nicolo"})
    assert filed() == {"Nicolò": ["ada", "ada"]}


def test_a_refusal_whose_print_was_left_behind_is_finished_by_the_next_save(room, monkeypatch):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq", "SPEAKER_01": "Ada"})
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "_file_prints", lambda *a, **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.job().set_names({"SPEAKER_00": ""})
    assert filed() == {"Ada": ["rafiq"], "Rafiq": ["ada"]}

    # The app does not send an empty field that was already empty.
    room.job().set_names({"SPEAKER_02": "Bea"})
    assert filed() == {"Ada": ["rafiq"], "Bea": ["bea"]}


def test_another_date_and_the_same_size_keep_the_names(room):
    room.hears(ONE).run().job().set_names(NAMES)
    os.utime(room.source, (1_700_000_000, 1_700_000_000))
    room.hears(OTHER).run()
    assert room.said_by() == EVERYBODY
    assert room.state["typed"] == {"SPEAKER_02": "Ada", "SPEAKER_00": "Rafiq",
                                   "SPEAKER_01": "Bea"}


def test_the_same_size_and_other_people_get_no_names(room):
    """Two WAVs of one length weigh the same."""
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    os.utime(room.source, (1_700_000_000, 1_700_000_000))
    strangers = {label: np.eye(8, dtype=np.float32)[axis] for label, axis in
                 (("SPEAKER_00", 3), ("SPEAKER_01", 4), ("SPEAKER_02", 5))}
    room.hears(ONE, prints=strangers).run()
    assert not set(NAMES.values()) & set(room.said_by().values())


def test_a_name_saved_while_the_run_was_starting_is_kept(room):
    room.hears(ONE).run()
    late = room.job()                               # it has read the state
    room.job().set_names({"SPEAKER_00": "Ada"})     # and somebody saves a name
    late.run()
    assert room.state["typed"] == {"SPEAKER_00": "Ada"}
    assert room.said_by()["ada"] == "Ada"


def test_export_waits_for_the_run_that_is_going_on(room, monkeypatch):
    from typer.testing import CliRunner
    from scriba import cli
    room.hears(ONE).run()
    before = room.job().state_path.read_bytes()
    monkeypatch.setattr(pipeline, "running_pid", lambda folder: 1)
    result = CliRunner().invoke(cli.app, ["export", str(room.source)])
    assert result.exit_code != 0
    assert "already being transcribed" in str(result.exception or result.output)
    assert room.job().state_path.read_bytes() == before


# --------------------------------------------------------------------------- #
# 9. what a hostile reading of the rules above found
# --------------------------------------------------------------------------- #

def axis(n: int) -> np.ndarray:
    return np.eye(8, dtype=np.float32)[n]


def replaced(room) -> None:
    """Another file at the same path, of the same size."""
    os.utime(room.source, (1_700_000_000, 1_700_000_000))


def test_names_of_another_recording_never_come_back_in_a_later_run(room):
    """The first run leaves them off. The second one, of a file that has not changed since,
    placed them by the moments their owners spoke at in the other recording."""
    room.hears(ONE).run().job().set_names(NAMES)
    replaced(room)
    strangers = {f"SPEAKER_0{i}": axis(3 + i) for i in range(3)}
    nearly = [(who, a, b - 0.5, text) for who, a, b, text in TALK]
    for people in (None, 3):
        room.hears(ONE, prints=strangers, talk=nearly).run(people)
        assert room.state["typed"] == {}
        assert not set(NAMES.values()) & set(room.said_by().values())
        assert not any(m.get("candidate") for m in room.state["matches"].values())
        # A name typed by hand is never dropped on a guess. It is listed until it is used,
        # or until everybody here has a name.
        assert len(room.state["names_unplaced"]) == 3
    room.job().set_names({"SPEAKER_00": "Dario", "SPEAKER_01": "Elsa", "SPEAKER_02": "Furio"})
    assert room.state["names_unplaced"] == []
    assert {"Ada", "Rafiq", "Bea"} <= {p.name for p in V.VoiceRegistry().people.values()}


def test_who_is_not_found_in_the_new_file_is_kept_aside_and_not_placed_by_time(room):
    """Ada is in both. The other two are other people, who speak at the same moments."""
    room.hears(ONE).run().job().set_names(NAMES)
    replaced(room)
    others = {"SPEAKER_01": axis(3), "SPEAKER_02": axis(4)}
    nearly = [(who, a, b - 0.5, text) for who, a, b, text in TALK]
    room.hears(ONE, prints=others, talk=nearly).run()
    room.hears(ONE, prints=others, talk=nearly).run(3)
    assert room.state["typed"] == {"SPEAKER_00": "Ada"}
    assert sorted(was["name"] for was in room.state["names_unplaced"]) == ["Bea", "Rafiq"]
    assert not any(m.get("candidate") for m in room.state["matches"].values())
    # Typing one of them here says nothing against the print the other recording gave.
    room.job().set_names({"SPEAKER_01": "Rafiq"})
    assert len(V.VoiceRegistry().by_name("Rafiq").rows) == 2


def test_an_old_refusal_does_not_follow_into_another_recording(room):
    on_file("Rafiq", "rafiq")
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq", "SPEAKER_02": "Bea"})
    room.job().set_names({"SPEAKER_00": "Ada"})
    replaced(room)
    # The real Rafiq now speaks where Ada did. Bea is there too, so it is not all strangers.
    room.hears(ONE, prints={"SPEAKER_00": voice("rafiq"), "SPEAKER_01": axis(3)}).run()
    assert room.state["matches"]["SPEAKER_00"]["name"] == "Rafiq"


def test_names_set_aside_by_a_stopped_run_have_to_sound_alike_too(room, monkeypatch):
    room.hears(ONE).run().job().set_names(NAMES)
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "_place_names", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.run(3)
    replaced(room)
    room.hears(ONE, prints={f"SPEAKER_0{i}": axis(3 + i) for i in range(3)}).run(3)
    assert room.state["typed"] == {}


def test_a_voice_that_only_resembles_gets_no_name_from_another_file(room):
    """0.60 is where the registry says "confirm it yourself"."""
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"})
    replaced(room)
    room.hears(ONE, prints={"SPEAKER_00": 0.6 * axis(0) + 0.8 * axis(5),
                            "SPEAKER_02": axis(4)}).run()
    assert room.state["typed"] == {"SPEAKER_01": "Rafiq"}


def test_somebody_renamed_in_the_registry_is_not_forgotten_by_a_later_save(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafik"})
    room.job().set_names({"SPEAKER_00": "Ada"})
    reg = V.VoiceRegistry()
    reg.rename("Ada", "Ada Bianchi")
    reg.save()
    room.job().set_names({"SPEAKER_02": "Bea"})
    assert filed() == {"Ada Bianchi": ["ada"], "Bea": ["bea"]}


def test_an_accent_corrected_in_a_save_cut_short_arrives_with_the_next(room, monkeypatch):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Nicolo"})
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "_file_prints", lambda *a, **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.job().set_names({"SPEAKER_00": "Nicolò"})
    assert filed() == {"Nicolo": ["ada"]}
    room.job().set_names({"SPEAKER_00": "Nicolò"})
    assert filed() == {"Nicolò": ["ada"]}


def test_a_name_typed_in_a_hurry_over_a_recognised_one_respells_nobody(room):
    on_file("Nicolò", "ada")
    room.hears(ONE).run()
    assert room.said_by()["ada"] == "Nicolò"
    room.job().set_names({"SPEAKER_00": "nicolo"})
    assert filed() == {"Nicolò": ["ada", "ada"]}
    # A spelling typed here by hand can be put right in either direction.
    room.job().set_names({"SPEAKER_01": "Andrè"})
    room.job().set_names({"SPEAKER_01": "Andre"})
    assert "Andre" in filed() and "Andrè" not in filed()


def test_no_run_can_start_in_the_middle_of_a_save(room, monkeypatch):
    room.hears(ONE).run()
    note, seen = room.job().dir / pipeline.RUNNING_NOTE, []
    real = pipeline.Job._note_names
    monkeypatch.setattr(pipeline.Job, "_note_names",
                        lambda self, m: (seen.append(note.exists()), real(self, m))[1])
    room.job().set_names({"SPEAKER_00": "Ada"})
    assert seen == [True] and not note.exists()


def test_a_save_that_fails_leaves_the_recording_free(room, monkeypatch):
    room.hears(ONE).run()
    monkeypatch.setattr(pipeline.Job, "_note_names", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        room.job().set_names({"SPEAKER_00": "Ada"})
    assert not (room.job().dir / pipeline.RUNNING_NOTE).exists()


def test_documents_written_by_somebody_elses_save_were_not_edited_by_hand(room):
    room.hears(ONE).run()
    late = room.job()
    room.job().set_names({"SPEAKER_00": "Ada"})
    room.log.clear()
    late.run()
    assert not any("changed by hand" in line for line in room.log)


def test_splitting_a_recording_reads_the_names_after_it_has_the_folder(room, monkeypatch):
    from scriba import conversations
    room.hears(ONE).run()
    late = room.job()
    room.job().set_names({"SPEAKER_00": "Ada"})
    monkeypatch.setattr(late, "lines_again", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        conversations.run(late)
    assert late.state["typed"] == {"SPEAKER_00": "Ada"}


def test_export_of_several_goes_past_the_one_that_is_busy(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from scriba import cli
    rooms = [Room(tmp_path / "memos", monkeypatch, name=f"rec{i}.m4a") for i in range(3)]
    for r in rooms:
        r.hears(ONE).run()
    busy = rooms[1].job().dir
    monkeypatch.setattr(pipeline, "running_pid", lambda folder: 1 if folder == busy else None)
    gone = tmp_path / "memos" / "gone.m4a"
    result = CliRunner().invoke(cli.app, ["export", str(gone), *(str(r.source) for r in rooms)])
    assert result.exit_code == 1 and "gone.m4a: not written" in result.output.replace("\n", " ")
    assert "rec0.m4a: " in result.output and "rec2.m4a: " in result.output
    assert "rec1.m4a: not written" in result.output.replace("\n", " ")


# What a second reading found, in the answer to the first.

def test_a_copy_with_two_people_heard_as_one_gives_the_names_back_with_the_head_count(room):
    """The date changed and the number of people was not given again. The voice of both is
    0.71 from each: too little to put a name on, and no reason to forget the names."""
    room.hears(ONE).run().job().set_names(NAMES)
    replaced(room)
    room.hears({"ada": "SPEAKER_00", "rafiq": "SPEAKER_00", "bea": "SPEAKER_00"}).run()
    assert room.state["typed"] == {} and len(room.state["names_unplaced"]) == 3
    room.hears(OTHER).run(3)
    assert room.said_by() == EVERYBODY and room.state["names_unplaced"] == []


def test_prints_of_another_model_say_nothing_about_who_is_here(room):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    replaced(room)
    room.hears(ONE, prints={f"SPEAKER_0{i}": np.eye(5, dtype=np.float32)[i]
                            for i in range(3)}).run()
    assert room.state["typed"] == {}
    assert sorted(w["name"] for w in room.state["names_unplaced"]) == ["Ada", "Bea", "Rafiq"]


def test_two_people_found_where_they_were_are_enough_to_know_a_copy(room):
    """Bea had no print, the first time or now. The other two say it is the same talk."""
    room.hears(ONE, without=("SPEAKER_02",)).run().job().set_names(NAMES)
    replaced(room)
    room.hears(OTHER, without=("SPEAKER_01",)).run()
    assert room.said_by() == EVERYBODY


FRAGMENT = [*TALK, ("dario", 155.0, 165.0, "Un momento solo.")]


def test_a_refusal_that_moved_onto_the_right_person_takes_nothing_from_him(room, monkeypatch):
    """Ten seconds of Rafiq were a voice of their own, called Rafiq and then Carlo by
    mistake. With three people they are his again, and so is the refusal."""
    monkeypatch.setitem(AXES, "dario", 1)       # he sounds like Rafiq, because he is
    four = {**ONE, "dario": "SPEAKER_03"}
    room.hears(four, talk=FRAGMENT).run().job().set_names(
        {"SPEAKER_01": "Rafiq", "SPEAKER_03": "Rafiq"})
    room.job().set_names({"SPEAKER_03": "Carlo"})
    room.hears({**ONE, "dario": "SPEAKER_01"}, talk=FRAGMENT).run(3)
    assert room.state["typed"]["SPEAKER_01"] == "Rafiq"
    room.job().set_names({"SPEAKER_00": "Ada"})
    assert len(V.VoiceRegistry().by_name("Rafiq").rows) == 1


def test_a_person_renamed_to_a_name_refused_before_stays_on_file(room):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Marco"})
    room.job().set_names({"SPEAKER_00": "Marco Rossi"})
    reg = V.VoiceRegistry()
    reg.rename("Marco Rossi", "Marco")
    reg.save()
    room.job().set_names({"SPEAKER_02": "Bea"})
    assert filed() == {"Marco": ["ada"], "Bea": ["bea"]}
    assert "take_back" not in room.state


def test_a_print_still_to_be_taken_back_is_found_after_the_labels_changed(room, monkeypatch):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq"})
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "_file_prints", lambda *a, **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.job().set_names({"SPEAKER_00": ""})
    room.hears(OTHER).run(3)
    room.job().set_names({"SPEAKER_01": "Bea"})
    assert filed() == {"Bea": ["bea"]}


@pytest.mark.usefixtures("a_model_behind_a_token")
def test_a_document_written_after_a_stop_does_not_say_the_voices_are_missing(room, monkeypatch):
    with monkeypatch.context() as before:
        before.setattr(pipeline, "hf_token", lambda: "")
        room.run()
    assert room.state["voices_missing"]
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "identify", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.hears(ONE).run()
    room.job().rewrite()
    assert "voices_missing" not in room.state
    assert "non separate" not in next(room.job().dir.glob("output/*(source).md")).read_text()


@pytest.mark.parametrize("typed, on_record, better", [
    ("Nicolò", "Nicolo", True), ("José Ángel", "jose angel", True), ("Ada", "ada", True),
    ("Nicolo de Luca", "Nicolò De Luca", False), ("José Angel", "José Ángel", False),
    ("ADA BIANCHI", "Ada Bianchi", False), ("nicolò", "Nicolo", False), ("Ada", "Ada", False)])
def test_only_a_spelling_that_adds_and_takes_nothing_away_is_better(typed, on_record, better):
    assert pipeline._richer(typed, on_record) is better


def test_a_spelling_other_recordings_carry_is_not_made_poorer_from_here(room):
    on_file("Nicolò", "ada")
    room.hears(ONE).run()
    for name in ("Nicolò", "nicolo"):
        room.job().set_names({"SPEAKER_00": name})
    assert filed() == {"Nicolò": ["ada", "ada"]}


# And a third.

def test_two_who_match_put_no_name_on_a_third_whose_voice_denies_it(room):
    """A programme with fixed slots, recorded every week onto the same path."""
    room.hears(ONE).run().job().set_names(NAMES)
    replaced(room)
    nearly = [(who, a, b - 0.5, text) for who, a, b, text in TALK]
    room.hears(ONE, prints={"SPEAKER_02": axis(4)}, talk=nearly).run()
    assert room.state["typed"] == {"SPEAKER_00": "Ada", "SPEAKER_01": "Rafiq"}
    room.job().set_names(room.state["names"])       # Save, with nothing typed
    reg = V.VoiceRegistry()
    (print_,) = reg.vectors_of(reg.by_name("Bea"))
    assert int(np.argmax(print_)) == AXES["bea"]


def test_the_name_of_who_is_not_there_keeps_the_print_of_the_other_recording(room):
    """The third speaks at other moments, so nothing is compared. The name goes on her by
    hand, and what the first recording had filed stays."""
    room.hears(ONE).run().job().set_names(NAMES)
    replaced(room)
    other = [t for t in TALK if t[0] != "bea"] + [("bea", 160.0, 200.0, TALK[2][3])]
    room.colour = 0.2                               # another day
    room.hears(ONE, talk=other).run()
    assert [w["name"] for w in room.state["names_unplaced"]] == ["Bea"]
    room.job().set_names({"SPEAKER_02": "Bea"})
    assert len(V.VoiceRegistry().by_name("Bea").rows) == 2


def test_names_of_another_file_have_no_times_an_older_scriba_could_go_by(room):
    room.hears(ONE).run().job().set_names(NAMES, enroll=False)
    replaced(room)
    room.hears(ONE, prints={f"SPEAKER_0{i}": axis(3 + i) for i in range(3)}).run()
    left = room.state["names_unplaced"]
    assert len(left) == 3 and all(w["turns"] == [] and w["spoke"] for w in left)


def test_a_name_given_back_is_not_taken_by_a_mark_left_behind(room, monkeypatch):
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq"})
    with monkeypatch.context() as stopped:
        stopped.setattr(pipeline.Job, "_file_prints", lambda *a, **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            room.job().set_names({"SPEAKER_00": "Ada"})
    job = room.job()                 # an older scriba, which knows nothing of the mark
    job.state.update(typed={"SPEAKER_00": "Rafiq"}, names={"SPEAKER_00": "Rafiq"}, refused={})
    job._save_state()
    room.job().set_names({"SPEAKER_02": "Bea"})
    assert filed() == {"Rafiq": ["ada"], "Bea": ["bea"]}


def test_a_print_whoami_filed_stays_when_the_old_document_is_corrected(room):
    """A document from before separations had a name, over voices made later."""
    room.hears(ONE).run().job().set_names({"SPEAKER_00": "Rafiq"}, enroll=False)
    job = room.job()
    reg = V.VoiceRegistry()
    reg.enroll("Rafiq", voice("ada"), source=job.source.name, origin=job.origin_of("SPEAKER_00"))
    reg.save()
    job.state.pop("separation")
    job._save_state()
    job._note_names({"SPEAKER_00": "Ada"})
    assert [m["separation"] for m in room.state["take_back"]] == [""]
