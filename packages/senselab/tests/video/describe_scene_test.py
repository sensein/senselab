"""`video.describe_scene`: the reply's validation by 1.x's rules, the repair, both stub workers and the summary."""

import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.multimodal import frames, vllm_engine, vllm_settings
from senselab.signal.tasks import changes, place, summarize
from senselab.video.tasks.describe_scene import describe, reply, vllm_backend
from senselab.video.tasks.describe_scene import transformers as transformers_worker
from senselab.video.tasks.describe_scene import vllm as vllm_worker
from senselab.video.tasks.describe_scene.api import DescribeSceneParams, packaged_settings
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

logic = pytest.mark.logic

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "scene_1x.json").read_text())
STEP = 1_000_000_000 // AVI_FPS
TEMPLATE = packaged_settings().prompt.model_dump()


def _tile(**over: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "camera_on": True,
        "n_people_visible": 1,
        "setting": "home",
        "background_type": "real",
        "lighting": "good",
        "other_people_present": False,
        "distractions": ["none"],
        "head_framing": "centered",
        **over,
    }


def _scene(layout: str = "single", tiles: Any = None, **over: Any) -> dict[str, Any]:  # noqa: ANN401
    tiles = [_tile()] if tiles is None else tiles
    return {"layout": layout, "n_tiles": len(tiles), "tiles": tiles, "notes": "ok", **over}


GOOD = json.dumps(_scene())


# The reply


@logic
def test_fences_prose_and_case_are_read_and_nothing_else_is_changed() -> None:
    """A fenced object after prose is read; words are matched after case, space and hyphen folding."""
    text = f"Here you go:\n```json\n{json.dumps(_scene('Speaker View', [_tile(head_framing='off-frame')]))}\n```"
    found = reply.parse(text)
    assert found["layout"] == "speaker_view" and found["tiles"][0]["head_framing"] == "off_frame"


@logic
@pytest.mark.parametrize(
    ("given", "held"),
    [(["Pets", "none", "pets"], ("pets",)), (["none"], ()), ([], ()), (["eating", "pets"], ("pets", "eating"))],
)
def test_none_is_no_distraction(given: list[str], held: tuple[str, ...]) -> None:
    """`none` beside a distraction is dropped, and `none` or an empty list is no distraction."""
    assert reply.parse(json.dumps(_scene(tiles=[_tile(distractions=given)])))["tiles"][0]["distractions"] == held


@logic
@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("not json at all", "no JSON object"),
        ('{"layout": "single", "n_tiles": 1, "tiles": [{}', "not JSON"),
        (json.dumps(_scene("mosaic")), "layout"),
        (json.dumps(_scene(tiles=[_tile(distractions=["dragons"])])), "distractions"),
        (json.dumps(_scene(extra=1)), "extra"),
        (json.dumps(_scene(tiles=[_tile(n_people_visible=-1)])), "n_people_visible"),
        (json.dumps(_scene(tiles=[_tile(n_people_visible=True)])), "n_people_visible"),
        (json.dumps(_scene(tiles=[_tile(camera_on="yes")])), "camera_on"),
        (json.dumps(_scene(tiles=[{k: v for k, v in _tile().items() if k != "lighting"}])), "lighting"),
        (json.dumps(_scene(n_tiles=1.5)), "n_tiles"),
        (json.dumps(_scene(tiles={})), "tiles"),
        (json.dumps(_scene(notes=3)), "notes"),
    ],
)
def test_a_reply_that_is_no_description_is_refused_naming_the_field(text: str, names: str) -> None:
    """Nothing is filled in or coerced: a missing, unknown or out-of-set value refuses the reply."""
    with pytest.raises(reply.InvalidReply, match=names):
        reply.parse(text)


@logic
def test_notes_may_be_left_out() -> None:
    """A null or missing remark is an empty one."""
    assert reply.parse(json.dumps(_scene(notes=None)))["notes"] == ""
    assert reply.parse(json.dumps({k: v for k, v in _scene().items() if k != "notes"}))["notes"] == ""


@pytest.mark.usecase
def test_the_prompts_are_those_of_1x() -> None:
    """The packaged description prompt and the filled repair prompt are 1.x's, character for character."""
    assert reply.describe_prompt(TEMPLATE) == GOLDEN["describe_prompt"]
    assert reply.repair_prompt(TEMPLATE, "{broken", "not JSON") == GOLDEN["repair_prompt"]


@logic
def test_the_prompt_states_the_words_the_reply_is_held_to() -> None:
    """Every word of the closed sets, and no other quoted word but the keys, is in the prompt's schema text."""
    words = {
        *reply.LAYOUTS,
        *reply.DISTRACTIONS,
        reply.NO_DISTRACTION,
        *(v for c in reply.TILE_CHOICES.values() for v in c),
    }
    keys = set(reply.schema()["properties"]) | set(reply.schema()["properties"]["tiles"]["items"]["properties"])
    quoted = set(TEMPLATE["schema_text"].split('"')[1::2]) - {"<one short sentence>"}
    assert quoted == words | keys


@logic
def test_a_reply_that_quotes_a_placeholder_is_quoted_as_it_is() -> None:
    """`{schema}` inside an invalid reply is not filled in; long texts are cut."""
    assert "Text:\n{schema}\n" in reply.repair_prompt(TEMPLATE, "{schema}", "e")
    assert "x" * 4001 not in reply.repair_prompt(TEMPLATE, "x" * 5000, "e")


@logic
def test_the_rows_flatten_the_description() -> None:
    """Counts are summed over tiles, any tile's flag is the frame's, and one value of each closed set is 1."""
    found = reply.parse(
        json.dumps(
            _scene(
                "gallery",
                [
                    _tile(other_people_present=True, n_people_visible=2, distractions=["pets"]),
                    _tile(camera_on=False, n_people_visible=0, setting="unknown"),
                ],
            )
        )
    )
    scene = dict(zip(reply.SCENE_COLUMNS, reply.scene_row(found), strict=True))
    assert {k for k, v in scene.items() if v} == {
        "n_tiles",
        "n_camera_on",
        "n_people_visible",
        "other_people_present",
        "layout.gallery",
        "distraction.pets",
    }
    assert (scene["n_tiles"], scene["n_camera_on"], scene["n_people_visible"]) == (2, 1, 2)
    second = dict(zip(reply.TILE_COLUMNS, reply.tile_row(found["tiles"][1]), strict=True))
    assert {k for k, v in second.items() if v} == {
        "setting.unknown",
        "background_type.real",
        "lighting.good",
        "head_framing.centered",
    }


# The workers


class _Canned:
    """A model that gives the replies it was made with, in order, and records what it was asked."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.asked: list[tuple[str, tuple[int, ...] | None]] = []

    def reply(self, prompt: str, image: numpy.ndarray | None, max_new_tokens: int) -> str:  # noqa: ARG002 - as declared
        self.asked.append((prompt, None if image is None else image.shape))
        found = self.replies.pop(0)
        if isinstance(found, Exception):
            raise found
        return found


def _video(count: int = 3) -> Video:
    return synth_video(scratch_directory() / f"scene-{count}.avi", frames=count)


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    return DescribeSceneParams.model_validate(given).model_dump(mode="json")


def _described(model: describe.Describer, **given: Any) -> dict[str, Any]:  # noqa: ANN401
    item = {"id": "a", "inputs": {"video": wire_form(_video())}}
    [result] = describe.describe_items("test", model, frames.StubFrames(), [item], _params(**given))
    return result


def _counts(result: dict[str, Any]) -> dict[str, int]:
    [note] = result["notes"]
    counts: dict[str, int] = note["counts"]
    return counts


@logic
def test_a_valid_reply_is_the_first_frames_rows() -> None:
    """One question with the frame; the rows are over the first frame's span, a tile row per tile."""
    model = _Canned(json.dumps(_scene("gallery", [_tile(), _tile(camera_on=False)])))
    result = _described(model)
    assert model.asked == [(reply.describe_prompt(TEMPLATE), (16, 16, 3))]
    scene, tiles, notes = (from_wire_form(result["outputs"][p]) for p in ("scene", "tiles", "notes"))
    assert isinstance(scene, Intervals) and isinstance(tiles, Intervals)
    assert (scene.start_ns.tolist(), scene.end_ns.tolist()) == ([0], [STEP])
    assert tiles.start_ns.tolist() == [0, 0] and tiles.label.tolist() == [0, 1]
    assert scene.value_names == reply.SCENE_COLUMNS and tiles.value_names == reply.TILE_COLUMNS
    assert notes == PlainText(content="ok") and _counts(result) == {"invalid_replies": 0, "repaired": 0}


@logic
def test_an_invalid_reply_is_sent_back_once_as_text() -> None:
    """The second question carries no image, quotes the reply and its error, and its valid answer is used."""
    model = _Canned("{broken", GOOD)
    result = _described(model)
    question, image = model.asked[1]
    assert image is None and "{broken" in question and "no JSON object" in question
    assert _counts(result) == {"invalid_replies": 1, "repaired": 1}
    assert isinstance(from_wire_form(result["outputs"]["scene"]), Intervals)


@logic
@pytest.mark.parametrize("second", ["still nope", describe.TooLong("the repair")])
def test_two_invalid_replies_are_an_absence_never_a_description(second: str | Exception) -> None:
    """With no valid reply every output is `Absent` (`invalid-reply`) and a third question is not asked."""
    model = _Canned("nope", second)
    result = _described(model)
    assert len(model.asked) == 2 and _counts(result) == {"invalid_replies": 2, "repaired": 0}
    for form in result["outputs"].values():
        found = from_wire_form(form)
        assert isinstance(found, Absent) and (found.cause_class, found.cause) == ("content", "invalid-reply")


@logic
def test_a_frame_the_model_refuses_as_too_long_is_absent() -> None:
    """A refused request is `too-long`, not a reply to repair."""
    model = _Canned(describe.TooLong("9000 tokens"))
    assert {form["cause"] for form in _described(model)["outputs"].values()} == {"too-long"}


@logic
def test_the_remark_is_kept_only_when_asked() -> None:
    """`notes=False` gives the same rows and no text."""
    result = _described(_Canned(GOOD), notes=False)
    assert result["outputs"]["notes"]["cause"] == "not-requested" and "values" in result["outputs"]["scene"]


@logic
def test_a_reply_with_no_tile_has_no_tile_row() -> None:
    """A frame with no participant tile gives an empty `tiles` with its columns."""
    tiles = from_wire_form(_described(_Canned(json.dumps(_scene("other", []))))["outputs"]["tiles"])
    assert isinstance(tiles, Intervals) and tiles.label.size == 0 and tiles.value_names == reply.TILE_COLUMNS


@logic
def test_the_frame_is_reduced_before_it_is_sent() -> None:
    """`long_side_px` bounds the frame the model is given."""
    model = _Canned(GOOD)
    _described(model, long_side_px=8)
    assert model.asked[0][1] == (8, 8, 3)


@logic
def test_both_stub_workers_give_one_answer() -> None:
    """The backends share the frame, prompts and validation: their stubs agree but for the backend's name."""
    item = {"id": "a", "inputs": {"video": wire_form(_video())}}
    init = {"stub": True, "device": "cpu"}
    [a] = transformers_worker.handle(transformers_worker.load(init), [item], _params())
    settings = {"backend_params": {"settings": vllm_backend.VllmParams().settings.model_dump()}}
    [b] = vllm_worker.handle(vllm_worker.load(init), [item], {**_params(), **settings})
    for port in ("scene", "tiles", "notes"):
        assert from_wire_form(a["outputs"][port]) == from_wire_form(b["outputs"][port])
    assert (a["notes"][0]["backend"], b["notes"][0]["backend"]) == ("transformers", "vllm")
    with pytest.raises(ValueError, match="unknown backend params"):
        transformers_worker.handle(transformers_worker.load(init), [item], {**_params(), **settings})


class _Processor:
    """A processor whose chat template is the content's types."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> str:  # noqa: ANN401
        return " ".join(part["type"] for part in messages[0]["content"])


@logic
def test_a_repair_is_text_under_the_same_schema() -> None:
    """The vLLM request of a repair has no image and is held to the schema; a refusal for length is `TooLong`."""
    asked: list[tuple[dict[str, Any], dict[str, Any]]] = []

    class Engine(vllm_worker.Engine):
        def __init__(self) -> None:
            self.processor = _Processor()

        def generate(self, request: Any, schema: Any, max_new_tokens: int, what: str) -> str:  # noqa: ANN401
            asked.append((request, schema))
            if max_new_tokens == 1:
                raise vllm_engine.Refused(what)
            return GOOD

    engine = Engine()
    engine.reply("x", None, 8)
    assert asked == [({"prompt": "text"}, reply.schema())]
    with pytest.raises(describe.TooLong, match="a repair"):
        engine.reply("x", None, 1)


# Over a recording


@logic
def test_the_frames_of_a_recording_are_placed_and_summarised() -> None:
    """`signal.place`, `signal.summarize` and `signal.changes` give 1.x's rates, modes and change points.

    Four frames: a gallery of two, one with no valid reply, then a single view twice, once with a pet.
    """
    replies = [
        [json.dumps(_scene("gallery", [_tile(), _tile()]))],
        ["nope", "nope"],
        [json.dumps(_scene(tiles=[_tile(distractions=["pets"])]))],
        [GOOD],
    ]
    found = [from_wire_form(_described(_Canned(*texts))["outputs"]["scene"]) for texts in replies]
    starts = numpy.arange(4, dtype=numpy.int64) * 60_000_000_000
    spans = Intervals(
        start_ns=starts,
        end_ns=starts + STEP,
        label=numpy.array(["interval"] * 4),
        clock_id="recording",
        time_step_ns=STEP,
    )
    placed = place.place(found, spans)
    assert placed.start_ns.tolist() == [0, 120_000_000_000, 180_000_000_000]
    missing = place.absent_spans(found, spans)
    assert (missing.start_ns.tolist(), missing.label.tolist()) == ([60_000_000_000], ["content:invalid-reply"])
    item = {"id": "a", "inputs": {"measures": wire_form(placed)}}
    [result] = summarize.handle(None, [item], {"stats": ["mean", "max"], "over": None, "backend_params": {}})
    summary = from_wire_form(result["outputs"]["summary"])
    assert isinstance(summary, Intervals) and summary.values is not None
    rates = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert rates["layout.single.mean"] == pytest.approx(2 / 3) and rates["distraction.pets.mean"] == pytest.approx(
        1 / 3
    )
    assert rates["n_tiles.max"] == 2.0
    moved = changes.changes(placed, ["n_tiles"])
    assert (moved.start_ns.tolist(), moved.end_ns.tolist()) == ([0], [120_000_000_000])
    assert moved.values is not None and moved.values.tolist() == [[2.0, 1.0]]


# Declarations


@logic
def test_the_model_is_the_catalogue_default_of_both_backends() -> None:
    """Both backends run the pinned, ungated default model of the task."""
    entry = CATALOGUE.default("video.describe_scene")
    assert entry.id == describe.QWEN3_VL and not entry.license.gated and entry.license.commercial_use == "yes"
    assert (
        {b.name for b in REGISTRY.backends("video.describe_scene")} == {"transformers", "vllm"} == set(entry.backends)
    )


@logic
def test_the_engine_takes_one_image_and_no_other_media() -> None:
    """The packaged engine takes one image, holds no cache between frames, and refuses another cache setting."""
    settings = vllm_backend.VllmParams().settings
    assert settings.limit_mm_per_prompt.model_dump() == {"image": 1, "video": 0, "audio": 0}
    assert not settings.enable_prefix_caching and settings.mm_processor_cache_gb == 0
    with pytest.raises(ValidationError, match="mm_processor_cache_gb"):
        vllm_settings.EngineSettings.model_validate({**settings.model_dump(), "mm_processor_cache_gb": 4})


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("video.describe_scene::", "video.describe_scene/"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backends satisfy the generated contract."""
    case()
