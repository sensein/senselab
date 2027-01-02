"""The models of a tool by short name: members of the generated API, and the table `sl.models` prints."""

import importlib.util
import json
import os
import pickle
import re
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from pipeline_fixture import recording, stand_in
from pydantic import ValidationError
from senselab._api.call import ApiError, callable_names
from senselab._api.default_models import RULE, default_model
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import voice_activity
from senselab.pipelines.draft import speech_pii as draft_speech_pii
from senselab.pipelines.draft import voice_activity as draft
from senselab.reference import _site
from senselab.reference._catalog import catalogue
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import RunConfig, packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.licenses import LicensePolicy

import senselab as sl

__all__ = ["stand_in"]

NAMES = {
    "audio.align": ["Qwen3ForcedAligner", "MMS", "PaskettiPhonetic"],
    "audio.classify": ["AST", "Wav2Vec2Emotion", "YAMNet"],
    "audio.diarize": ["PyannoteCommunity1", "SortformerV1", "StreamingSortformerV2"],
    "audio.embeddings": ["ECAPA", "Wav2Vec2Base", "WhisperLargeV3"],
    "audio.enhance": ["SepFormer", "FRCRN"],
    "audio.scene_quality": ["Brouhaha"],
    "audio.separate": ["MossFormer2"],
    "audio.speaker_roles": ["WhisperChildAdult", "VTC2"],
    "audio.speech_probability": ["SileroVAD"],
    "audio.speech_to_text": ["WhisperLargeV3Turbo", "CrisperWhisper2Turbo", "CanaryQwen", "Qwen3ASR", "PaskettiWord"],
    "audio.turn_taking": ["VAPEnglish"],
    "audio.vocal_affect": ["OdysseyWavLM"],
    "text.classify": ["TwitterRoBERTaSentiment", "EmotionDistilRoBERTa"],
    "text.decide": ["Clef", "ClefFlash"],
    "text.dialogue_acts": ["Gemma4_31B"],
    "text.embeddings": [
        "EmbeddingGemma2",
        "GraniteEmbeddingSmallR2",
        "AllMiniLML6V2",
        "Qwen3Embedding0_6B",
        "Harrier270M",
    ],
    "text.judge_masking": ["Gemma4_31B", "Clef", "MuseGlimmer1_5"],
    "text.pii_spans": ["Gemma4_31B", "Clairic", "ClairicFlash", "GLiNERPII"],
    "text.syntax": ["SpacyEnglish", "StanzaEnglish"],
    "video.active_speaker": ["LRASD"],
    "video.body_pose": ["MoveNet", "MediaPipePose", "RTMW"],
    "video.describe_scene": ["Qwen3VL_4B"],
    "video.embeddings": ["VJEPA2Large", "VJEPA2Giant"],
    "video.face_boxes": ["MetrikaFaceDetector", "RetinaFace", "BlazeFace", "YuNet"],
    "video.face_embeddings": ["SFace"],
    "video.face_landmarks": ["MediaPipeFaceLandmarker"],
    "video.facial_affect": ["PyFeat", "EmotiEffLib"],
    "video.localize_events": ["Qwen3Omni", "MuseGlimmer1_5"],
    "video.track_people": ["SAM3"],
}
"""The short names of each tool's models; people write them in code, so a change of one breaks that code."""


def _tool(qualified: str) -> Any:  # noqa: ANN401 - a generated class or function
    node: Any = sl
    for part in qualified.split("."):
        node = getattr(node, part)
    return node


@pytest.mark.contract
def test_each_model_of_a_tool_has_its_short_name_and_says_what_it_gives() -> None:
    """A model without a name or a text fails here, and so does a name that changed."""
    found: dict[str, list[str | None]] = {}
    for entry in CATALOGUE.entries:
        assert bool(entry.tasks) == bool(entry.name) == bool(entry.gives), entry.id
        for task in entry.tasks:
            found.setdefault(task, []).append(entry.name)
    assert found == NAMES


@pytest.mark.contract
@pytest.mark.parametrize("task", sorted(NAMES))
def test_a_member_is_the_model_at_its_commit_in_both_forms(task: str) -> None:
    """The class and the function have one object, whose members are the texts that `model=` takes."""
    of_class, of_function = (_tool(name).models for name in callable_names(REGISTRY.spec(task)))
    assert of_class is of_function and dir(of_class) == sorted(NAMES[task])
    for name in NAMES[task]:
        [entry] = [e for e in CATALOGUE.entries if e.name == name]
        member = getattr(of_class, name)
        assert type(member) is str and member == str(entry.ref) and entry.revision in member


@pytest.mark.contract
def test_a_tool_without_models_has_no_members() -> None:
    """Only the tools with a model to choose have `models`."""
    for spec in REGISTRY.tasks():
        if spec.name in {t for e in CATALOGUE.entries for t in e.tasks} or not hasattr(sl, spec.name.split(".")[0]):
            continue
        assert not any(hasattr(_tool(name), "models") for name in callable_names(spec)), spec.name


@pytest.mark.contract
def test_a_model_of_several_tools_says_what_it_gives_in_each() -> None:
    """One text for all of them would describe another tool; an entry that leaves a tool out is refused."""
    shared = [e for e in CATALOGUE.entries if len(e.tasks) > 1]
    assert shared and all(len({e.gives_in(task) for task in e.tasks}) == len(e.tasks) for e in shared)
    with pytest.raises(ValidationError, match="gives names"):
        type(shared[0]).model_validate({**shared[0].model_dump(), "gives": {shared[0].tasks[0]: "x"}})


@pytest.mark.contract
def test_a_wrong_name_gives_the_names_there_are() -> None:
    """A mistyped member, and a short name or an id without a commit given as text."""
    with pytest.raises(AttributeError, match="'RTWM'.*MoveNet, MediaPipePose, RTMW.*Did you mean 'RTMW'"):
        _ = sl.video.body_pose.models.RTWM  # type: ignore[attr-defined]
    for wrong in ("RTMW", "Tau-J/RTMPose"):
        with pytest.raises(ApiError, match="MoveNet, MediaPipePose, RTMW") as refused:
            sl.video.BodyPose(wrong)
        assert refused.value.envelope.code == "invalid_model"
    with pytest.raises(ApiError, match="no task 'video.body_pos'"):
        sl.models("video.body_pos")


@pytest.mark.contract
def test_a_model_outside_the_catalogue_is_still_taken() -> None:
    """A string names any model."""
    assert str(sl.video.BodyPose("org/mine@main").model) == "org/mine@main"
    assert str(sl.video.BodyPose("local:/models/mine").model) == "local:/models/mine"


@pytest.mark.logic
@pytest.mark.usefixtures("stand_in")
def test_a_member_has_the_key_and_the_stored_result_of_its_text(tmp_path: Path) -> None:
    """A result made with the text is read from the store for the member, in a call, a class, and a pipeline."""
    path = recording(tmp_path / "talk.wav", 1, 16_000)
    member = sl.audio.diarize.models.SortformerV1
    written = "nvidia/diar_sortformer_4spk-v1@" + member.split("@")[1]
    config = RunConfig(licenses=LicensePolicy(accept=frozenset({"nvidia/diar_sortformer_4spk-v1"})))
    with sl.use(config=config):
        first = sl.audio.diarize(path, model=written)
        again = [sl.audio.diarize(path, model=member), sl.audio.Diarize(member)(path)]
        again.append(draft.voice_activity.with_params(model=written)(path))
        piped = draft.voice_activity(path, model=member)
    assert first.reused is None and piped.reused is not None and piped.checksum == again.pop().checksum
    for result in again:
        assert result.reused is not None
        assert (result.checksum, result.entry, result.output_identity) == (
            first.checksum,
            first.entry,
            first.output_identity,
        )
    default = sl.audio.diarize(path)
    assert default.checksum == sl.audio.diarize(path, model=sl.audio.diarize.models.StreamingSortformerV2).checksum
    assert default.checksum != first.checksum


@pytest.mark.logic
def test_a_pipeline_takes_a_member_where_it_takes_a_model() -> None:
    """A packaged pipeline takes it in its run config, and one written as a function as a setting."""
    member = sl.audio.diarize.models.PyannoteCommunity1
    config = RunConfig(settings={"pipelines": {"voice_activity": {"model": member}}})
    built = voice_activity.build(config).graph()
    assert member in {str(getattr(n, "model", None)) for n in built.nodes}
    for written in (
        draft.voice_activity.with_params(model=member),
        draft_speech_pii.speech_pii.with_params(
            diarize_model=member, asr_model=sl.audio.speech_to_text.models.CrisperWhisper2Turbo
        ),
    ):
        assert member in {s["model"] for s in sl.describe(written)["steps"].values()}


@pytest.mark.logic
def test_a_name_stays_when_the_commit_moves() -> None:
    """The member of another catalogue has its commit under the same name."""
    text = resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8")
    [old] = [e.revision for e in CATALOGUE.entries if e.name == "RTMW"]
    held = packaged()
    previous = use_packaged(
        type(held)(Catalogue.load(text.replace(old, "a" * 40)), held.open_env, lock_records=held.lock_records)
    )
    try:
        assert sl.video.body_pose.models.RTMW == "Tau-J/RTMPose@" + "a" * 40
    finally:
        use_packaged(previous)


@pytest.mark.contract
def test_the_table_is_one_and_says_what_a_user_chooses_by() -> None:
    """Each model with its facts, the default with its reason, and the rule that a default is not the best one."""
    shown, listed = str(sl.video.body_pose.models), sl.models("video.body_pose")
    assert shown == repr(sl.video.BodyPose.models) == str(listed) == repr(listed)
    [movenet] = [line for line in shown.splitlines() if line.startswith("MoveNet ")]
    [rtmw] = [line for line in shown.splitlines() if line.startswith("RTMW ")]
    assert re.search(r"yes +Apache-2.0 +partly known +no +not used", movenet)
    assert re.search(r"RTMW +Apache-2.0 +restricted +no +not used", rtmw)
    chosen = default_model("video.body_pose", REGISTRY.backends("video.body_pose"), CATALOGUE)
    flat = " ".join(shown.split())
    assert chosen is not None and RULE in flat and chosen.said.why in flat
    assert "accept=" not in flat
    refused = str(sl.audio.diarize.models)
    assert re.search(r"^SortformerV1 .*\*", refused, re.M) and 'accept={"nvidia/diar_sortformer_4spk-v1"}' in refused
    assert max(len(line) for line in shown.splitlines() if "https://" not in line) <= 120


@pytest.mark.contract
def test_every_table_lists_every_model_and_marks_what_is_refused() -> None:
    """Also a model that is refused for what its backend loads beside it; a tool without a default says so."""
    for task, names in NAMES.items():
        shown = str(sl.models(task))
        assert [n for n in names if re.search(rf"^{n}\b", shown, re.M)] == names
        assert ("*" in shown) is any(m["refused"] for m in _entry(task)["models"]), task
        assert (RULE in " ".join(shown.split())) is (task in {t for e in CATALOGUE.entries for t in e.default_for})
    assert "no default" in str(sl.models("audio.align"))
    assert "Name no model and backend rules runs, which needs none." in str(sl.models("text.dialogue_acts"))
    assert "no model to choose" in str(sl.models("signal.resample"))
    everything = str(sl.models())
    assert all(
        re.search(rf"^{re.escape(task)} +{name}\b", everything, re.M) for task, ns in NAMES.items() for name in ns
    )


def _entry(task: str) -> dict[str, Any]:
    return next(e for e in catalogue()["tasks"] if e["name"] == task)


@pytest.mark.contract
def test_the_records_stay_for_programs() -> None:
    """`sl.models` is a list of plain records, with the name, and can be written as JSON and pickled."""
    found = sl.models("video.body_pose")
    assert isinstance(found, list) and [m["name"] for m in found] == NAMES["video.body_pose"]
    assert json.loads(json.dumps(found)) == found == pickle.loads(pickle.dumps(found))  # noqa: S301 - made here
    assert [m["default_for"] for m in found] == [["video.body_pose"], [], []]


@pytest.mark.contract
def test_each_tool_page_has_the_table_and_the_quick_start_shows_it() -> None:
    """Each name is on its tool's page, in the row of its model."""
    for entry in catalogue()["tasks"]:
        page = _site.task_page(entry)
        for name in NAMES.get(entry["name"], ()):
            assert re.search(rf"^\| `{name}` \|", page, re.M), (entry["name"], name)
    root = next(p for p in Path(__file__).resolve().parents if (p / "docs_site").is_dir())
    assert ".models" in (root / "docs_site" / "quickstart.md").read_text("utf-8")


TYPED = """
import senselab as sl

reveal_type(sl.video.body_pose.models.RTMW)
reveal_type(sl.video.BodyPose.models.RTMW)
sl.video.body_pose("a.mp4", "b.json", model=sl.video.body_pose.models.RTMW)
sl.video.BodyPose(sl.video.BodyPose.models.RTMW)
reveal_type(sl.audio.diarize("a.wav"))
sl.video.body_pose.models.RTWM
sl.video.body_pose("a.mp4")
sl.signal.resample.models
sl.signal.resample(sl.signal.channels("a.wav", op="mean").outputs["channels"], target_rate=16000)
sl.LicensePolicy(accept={"Tau-J/RTMPose"})
"""


@pytest.mark.contract
def test_the_package_says_that_it_is_typed() -> None:
    """Without the marker a type checker reads everything of an installed senselab as `Any`."""
    assert resources.files("senselab").joinpath("py.typed").is_file()


@pytest.mark.logic
def test_a_type_checker_knows_the_names(tmp_path: Path) -> None:
    """Mypy takes a name, refuses one that is not there, and still checks the arguments of the call."""
    if importlib.util.find_spec("mypy") is None:
        pytest.skip("mypy is not installed")
    (tmp_path / "typed.py").write_text(TYPED)
    command = [sys.executable, "-m", "mypy", "--follow-imports=silent", "--ignore-missing-imports"]
    command += ["--cache-dir", str(tmp_path / "cache"), str(tmp_path / "typed.py")]
    found = os.pathsep.join(p for p in sys.path if p.endswith("src") and "packages" in p)
    done = subprocess.run(
        command, env={**os.environ, "MYPYPATH": found}, capture_output=True, text=True, check=False, timeout=600
    )
    said = {int(line.split(":")[1]): line for line in done.stdout.splitlines() if "typed.py:" in line}
    assert sorted(said) == [4, 5, 8, 9, 10, 11], done.stdout + done.stderr
    assert all(re.search(r'"(builtins\.)?str"', said[n]) for n in (4, 5)) and "Result" in said[8]
    assert "RTWM" in said[9] and "boxes" in said[10] and "models" in said[11]
