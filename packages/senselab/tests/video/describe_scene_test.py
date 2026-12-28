"""`video.describe_scene`: the reply's validation by 1.x's rules, the repair, both stub workers and the summary."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.multimodal import frames, vllm_engine, vllm_settings
from senselab.signal.tasks import changes, place, summarize
from senselab.video.tasks.describe_scene import describe, reply, transformers_backend, vllm_backend
from senselab.video.tasks.describe_scene import transformers as transformers_worker
from senselab.video.tasks.describe_scene import vllm as vllm_worker
from senselab.video.tasks.describe_scene.api import DescribeSceneParams, packaged_settings
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.schemas import json_schema
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.keys import SINGLE, request_components
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import DeviceTooSmall, ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.reply_schemas import schema_keys, shown_keys
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.files import clip_wire

import senselab as sl

logic = pytest.mark.logic

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "scene_1x.json").read_text())
STEP = 1_000_000_000 // AVI_FPS
TEMPLATE = packaged_settings().prompt.model_dump()
LIMITS = reply.Limits(max_tiles=4, max_notes_chars=100)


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
    found = reply.parse(text, LIMITS)
    assert found["layout"] == "speaker_view" and found["tiles"][0]["head_framing"] == "off_frame"


@logic
@pytest.mark.parametrize(
    ("given", "held"),
    [(["Pets", "none", "pets"], ("pets",)), (["none"], ()), ([], ()), (["eating", "pets"], ("pets", "eating"))],
)
def test_none_is_no_distraction(given: list[str], held: tuple[str, ...]) -> None:
    """`none` beside a distraction is dropped, and `none` or an empty list is no distraction."""
    assert (
        reply.parse(json.dumps(_scene(tiles=[_tile(distractions=given)])), LIMITS)["tiles"][0]["distractions"] == held
    )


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
        reply.parse(text, LIMITS)


NO_REMARK = [{"notes": None}, {"notes": ""}, {"notes": " \n"}, {}]


@logic
@pytest.mark.parametrize("given", NO_REMARK)
def test_a_remark_that_is_left_out_is_none(given: dict[str, Any]) -> None:
    """A null, missing or blank remark is no text."""
    assert (
        reply.parse(json.dumps({**{k: v for k, v in _scene().items() if k != "notes"}, **given}), LIMITS)["notes"]
        is None
    )


@logic
def test_a_reply_over_the_limits_is_refused_naming_the_field() -> None:
    """The most tiles and characters the schema allows hold for a reply that was not constrained to it."""
    limits = reply.Limits(max_tiles=1, max_notes_chars=2)
    assert reply.parse(GOOD, limits)["notes"] == "ok"
    with pytest.raises(reply.InvalidReply, match="tiles: 2, at most 1"):
        reply.parse(json.dumps(_scene(tiles=[_tile(), _tile()])), limits)
    with pytest.raises(reply.InvalidReply, match="notes: 3 characters, at most 2"):
        reply.parse(json.dumps(_scene(notes="abc")), limits)


@logic
def test_the_schema_bounds_every_list_and_text() -> None:
    """A constrained reply ends: tiles, distractions and the remark have a most."""
    found = reply.schema(reply.Limits(max_tiles=3, max_notes_chars=40))["properties"]
    assert found["tiles"]["maxItems"] == 3 and found["notes"]["maxLength"] == 40
    assert found["tiles"]["items"]["properties"]["distractions"]["maxItems"] == len(reply.DISTRACTIONS)


@logic
def test_a_reply_at_the_packaged_limits_can_be_quoted_whole_for_repair() -> None:
    """The longest description the limits allow is within `repair_max_chars`, so a repair loses no tile."""
    settings = packaged_settings()
    longest = {name: max(values, key=len) for name, values in reply.TILE_CHOICES.items()}
    tile = _tile(**longest, camera_on=False, distractions=list(reply.DISTRACTIONS))
    text = json.dumps(_scene("speaker_view", [tile] * settings.max_tiles, notes="x" * settings.max_notes_chars))
    assert len(text) <= settings.prompt.repair_max_chars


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
    schema = reply.schema(LIMITS)["properties"]
    keys = set(schema) | set(schema["tiles"]["items"]["properties"])
    quoted = set(TEMPLATE["schema_text"].split('"')[1::2]) - {"<one short sentence>"}
    assert quoted == words | keys


@logic
def test_the_schema_asks_for_the_keys_in_the_order_of_the_prompt() -> None:
    """The constrained model writes the keys in the schema's order, which is the one the prompt shows it."""
    assert schema_keys(reply.schema(LIMITS)) == shown_keys(TEMPLATE["schema_text"])


OVERLISTED = json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=1))


@logic
@pytest.mark.parametrize(
    "text",
    [
        OVERLISTED,
        json.dumps(_scene(tiles=[_tile()] * 30, n_tiles=1)),
        json.dumps(_scene(tiles=[_tile(), _tile(lighting="bright"), _tile()], n_tiles=1)),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=1, layout="grid")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=1, comment="x")),
        json.dumps(_scene(tiles=[1, 2], n_tiles=1)),
        OVERLISTED[: OVERLISTED.rindex("camera_on") + 14],
        OVERLISTED.replace("}, {", ", {"),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="1")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=1.0)),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=-1)),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="1"))[:-1],
    ],
    ids=[
        "only",
        "over-max-tiles",
        "bad-tile",
        "bad-layout",
        "unknown-key",
        "no-tiles",
        "cut-off",
        "broken",
        "count-as-text",
        "count-as-float",
        "negative-count",
        "broken-count-as-text",
    ],
)
def test_a_reply_that_lists_more_tiles_than_it_counts_is_absent_without_a_repair(text: str) -> None:
    """Which of the two is right only the frame tells, so the text is not sent back, whatever else is wrong with it."""
    model = _Canned(text, GOOD)
    result = _described(model)
    assert len(model.asked) == 1 and _counts(result) == {"invalid_replies": 1, "repaired": 0, "cut_off": 0}
    assert {form["cause"] for form in result["outputs"].values()} == {"invalid-reply"}


@logic
@pytest.mark.parametrize(
    "text",
    [
        json.dumps(_scene(tiles=[_tile(lighting="bright")])),
        json.dumps(_scene(n_tiles="1")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="three")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="1 or 3")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="2-3")),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles=1e16)),
        json.dumps(_scene(tiles=[_tile()] * 3, n_tiles="1 or 3"))[:-1],
        json.dumps(_scene(tiles=[_tile()], notes='he said "camera_on": "camera_on": twice'))[:-1],
    ],
    ids=[
        "bad-tile",
        "count-as-text",
        "count-as-word",
        "two-counts",
        "range",
        "power",
        "broken-two-counts",
        "keys-in-the-remark",
    ],
)
def test_an_invalid_reply_with_as_many_tiles_as_it_counts_is_repaired(text: str) -> None:
    """The rule on tiles does not take replies whose text can be corrected."""
    assert _counts(_described(_Canned(text, GOOD))) == {"invalid_replies": 1, "repaired": 1, "cut_off": 0}


@logic
def test_a_reply_that_quotes_a_placeholder_is_quoted_as_it_is() -> None:
    """`{schema}` inside an invalid reply is not filled in; long texts are cut."""
    assert "Text:\n{schema}\n" in reply.repair_prompt(TEMPLATE, "{schema}", "e")
    limit = TEMPLATE["repair_max_chars"]
    assert "x" * (limit + 1) not in reply.repair_prompt(TEMPLATE, "x" * (limit + 9), "e")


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
        ),
        LIMITS,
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

    def __init__(self, *replies: str | describe.Reply | Exception) -> None:
        self.replies = list(replies)
        self.asked: list[tuple[str, tuple[int, ...] | None]] = []

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Any) -> describe.Reply:  # noqa: ANN401, ARG002
        self.asked.append((prompt, None if image is None else image.shape))
        found = self.replies.pop(0)
        if isinstance(found, Exception):
            raise found
        return found if isinstance(found, describe.Reply) else describe.Reply(found, cut_off=False)


def _video(count: int = 3) -> Video:
    return synth_video(scratch_directory() / f"scene-{count}.avi", frames=count)


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    return DescribeSceneParams.model_validate(given).model_dump(mode="json")


def _mode(deterministic: bool) -> dict[str, Any]:
    return {"backend_params": {"deterministic": deterministic}}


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
    assert notes == PlainText(content="ok") and _counts(result) == {"invalid_replies": 0, "repaired": 0, "cut_off": 0}


@logic
def test_an_invalid_reply_is_sent_back_once_as_text() -> None:
    """The second question carries no image, quotes the reply and its error, and its valid answer is used."""
    model = _Canned("{broken", GOOD)
    result = _described(model)
    question, image = model.asked[1]
    assert image is None and "{broken" in question and "no JSON object" in question
    assert _counts(result) == {"invalid_replies": 1, "repaired": 1, "cut_off": 0}
    assert isinstance(from_wire_form(result["outputs"]["scene"]), Intervals)


@logic
@pytest.mark.parametrize("second", ["still nope", describe.TooLong("the repair")])
def test_two_invalid_replies_are_an_absence_never_a_description(second: str | Exception) -> None:
    """With no valid reply every output is `Absent` (`invalid-reply`) and a third question is not asked."""
    model = _Canned("nope", second)
    result = _described(model)
    assert len(model.asked) == 2 and _counts(result) == {"invalid_replies": 2, "repaired": 0, "cut_off": 0}
    for form in result["outputs"].values():
        found = from_wire_form(form)
        assert isinstance(found, Absent) and (found.cause_class, found.cause) == ("content", "invalid-reply")


@logic
@pytest.mark.parametrize("text", ['{"layout": "si', GOOD[:-1], GOOD], ids=["early", "late", "whole"])
def test_a_reply_cut_off_at_the_token_limit_is_absent_without_a_repair(text: str) -> None:
    """What was cut is not in the text, so a correction would invent it; the provenance says it was cut off."""
    model = _Canned(describe.Reply(text, cut_off=True), GOOD)
    result = _described(model)
    assert len(model.asked) == 1 and _counts(result) == {"invalid_replies": 1, "repaired": 0, "cut_off": 1}
    assert {form["cause"] for form in result["outputs"].values()} == {"invalid-reply"}


@logic
def test_a_correction_cut_off_at_the_token_limit_is_absent() -> None:
    """The reply to the repair is held to the same rule."""
    result = _described(_Canned("{broken", describe.Reply(GOOD, cut_off=True)))
    assert _counts(result) == {"invalid_replies": 2, "repaired": 0, "cut_off": 1}
    assert {form["cause"] for form in result["outputs"].values()} == {"invalid-reply"}


@logic
@pytest.mark.parametrize("given", NO_REMARK)
def test_a_description_without_a_remark_has_absent_notes(given: dict[str, Any]) -> None:
    """The rows are kept, and `notes` says that the valid reply stated none, never an empty text."""
    text = json.dumps({**{k: v for k, v in _scene().items() if k != "notes"}, **given})
    result = _described(_Canned(text))
    notes = from_wire_form(result["outputs"]["notes"])
    assert isinstance(notes, Absent) and (notes.cause_class, notes.cause) == ("content", "not-stated")
    assert isinstance(from_wire_form(result["outputs"]["scene"]), Intervals)


class _Counted(frames.StubFrames):
    """The stub reader, recording what is read of a file: each is a decode of its own."""

    def __init__(self) -> None:
        self.reads: list[str] = []

    def __getattribute__(self, name: str) -> Any:  # noqa: ANN401 - any attribute
        if name in {"timeline", "pixels", "visit", "roots"}:
            self.reads.append(name)
        return super().__getattribute__(name)


@logic
@pytest.mark.parametrize("clip", [False, True])
def test_the_frame_is_read_in_one_pass(clip: bool) -> None:
    """The item is decoded once, for a video and for a clip whose root is checked."""
    video = wire_form(_video())
    if clip:
        [(_, root)] = frames.StubFrames().roots(video, [(STEP, 3 * STEP)])
        bound = from_wire_form(clip_wire(video, (STEP, 3 * STEP), str(root), None))
        assert isinstance(bound, Video)
        video = wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))
    reader = _Counted()
    [result] = describe.describe_items(
        "test", _Canned(GOOD), reader, [{"id": "a", "inputs": {"video": video}}], _params()
    )
    scene = from_wire_form(result["outputs"]["scene"])
    assert isinstance(scene, Intervals) and (scene.start_ns.tolist(), scene.end_ns.tolist()) == ([0], [STEP])
    assert reader.reads == ["visit"]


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
    [a] = transformers_worker.handle(transformers_worker.load(init), [item], {**_params(), **_mode(True)})
    settings = {"backend_params": {"settings": vllm_backend.VllmParams().settings.model_dump()}}
    [b] = vllm_worker.handle(vllm_worker.load(init), [item], {**_params(), **settings})
    for port in ("scene", "tiles", "notes"):
        assert from_wire_form(a["outputs"][port]) == from_wire_form(b["outputs"][port])
    assert (a["notes"][0]["backend"], b["notes"][0]["backend"]) == ("transformers", "vllm")
    with pytest.raises(ValueError, match="are not .'deterministic'."):
        transformers_worker.handle(transformers_worker.load(init), [item], {**_params(), **settings})


@logic
@pytest.mark.parametrize("ends", [7, [7, 8]])
def test_a_transformers_answer_ran_out_when_its_last_token_ends_nothing(ends: int | list[int]) -> None:
    """An answer of as many tokens as allowed ran out unless the last one is an end token."""
    assert transformers_worker.ran_out([1, 2, 3], 3, ends)
    assert not transformers_worker.ran_out([1, 2, 7], 3, ends) and not transformers_worker.ran_out([1, 7], 3, ends)


class _Tokens(list[Any]):
    """A token array of one row: enough of a tensor for `Model.reply`."""

    shape = (1, 1)

    def __getitem__(self, at: Any) -> Any:  # noqa: ANN401 - an index or the reply's slice
        return self if isinstance(at, tuple) else SimpleNamespace(tolist=lambda: [7])


@logic
def test_each_request_of_a_worker_sets_its_own_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode is set when the model generates, both ways round, and none is left for the next request."""
    seen: list[tuple[bool, str]] = []
    torch: Any = SimpleNamespace(on=False, bfloat16="bf16", inference_mode=nullcontext)
    torch.use_deterministic_algorithms = lambda on: setattr(torch, "on", on)
    torch.are_deterministic_algorithms_enabled = lambda: torch.on
    loaded: Any = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    loaded.set_attn_implementation = lambda name: setattr(loaded.config, "_attn_implementation", name)
    loaded.parameters = lambda: [SimpleNamespace(dtype="torch.bfloat16", is_floating_point=lambda: True)]
    loaded.to, loaded.eval = lambda _: loaded, lambda: loaded
    loaded.generation_config = SimpleNamespace(eos_token_id=7)

    def generate(**_: Any) -> _Tokens:  # noqa: ANN401 - transformers' signature
        seen.append((torch.on, loaded.config._attn_implementation))
        return _Tokens()

    class Inputs(dict[str, Any]):
        """The processor's output."""

        def to(self, _: str) -> "Inputs":
            return self

    class Processor:
        """A processor whose reply is always the same."""

        def __call__(self, **_: Any) -> Inputs:  # noqa: ANN401 - transformers' signature
            return Inputs(input_ids=_Tokens())

        def apply_chat_template(self, *_: Any, **__: Any) -> str:  # noqa: ANN401 - as above
            return "chat"

        def batch_decode(self, *_: Any, **__: Any) -> list[str]:  # noqa: ANN401 - as above
            return [GOOD]

    loaded.generate = generate
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=SimpleNamespace(fromarray=lambda image: image)))
    library = SimpleNamespace(
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *_, **__: loaded),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda *_, **__: Processor()),
    )
    monkeypatch.setitem(sys.modules, "transformers", library)
    state = transformers_worker.State(
        transformers_worker.Model({"id": "m", "identity": "c"}, "cuda", "bfloat16"), frames.StubFrames()
    )
    item = {"id": "a", "inputs": {"video": wire_form(_video())}}
    for on in (True, False, True, False):
        [result] = transformers_worker.handle(state, [item], {**_params(), **_mode(on)})
        assert "outputs" in result, result
        assert (torch.on, loaded.config._attn_implementation) == (False, "sdpa")
    assert seen == [(True, "eager"), (False, "sdpa")] * 2


@logic
def test_the_mode_is_given_alone_and_described() -> None:
    """The packaged choice is the deterministic one; `describe` shows the param and what each choice costs."""
    configured = sl.video.DescribeScene.from_mapping(backend_params={"transformers": {"deterministic": False}})
    assert configured.backend_params == {"transformers": {"deterministic": False}}
    assert transformers_backend.TransformersParams().deterministic
    published = json_schema(REGISTRY.spec("video.describe_scene"), REGISTRY)["backend_params"]["transformers"]
    shown = published["properties"]["deterministic"]
    assert shown["default"] is True and "20 GB" in shown["description"]


@logic
def test_the_transformers_worker_starts_with_reproducible_matrix_products() -> None:
    """CUDA reads the variable when it starts, so the launch sets it, for this backend."""
    [backend] = [b for b in REGISTRY.backends("video.describe_scene") if b.name == "transformers"]
    assert backend.launch_variables == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def _host(card_gb: float | None, *, apple: bool = False) -> HardwareInfo:
    gpus = () if card_gb is None else (GpuInfo(name="GPU", memory_bytes=int(card_gb * 1e9), driver="1"),)
    system = "macos-arm64" if apple else "linux-x86_64"
    return HardwareInfo(cpu_count=1, memory_bytes=2**34, gpus=gpus, apple_silicon=apple, platform=system)


@logic
@pytest.mark.parametrize(
    ("devices", "host", "on", "placed"),
    [
        (("cuda",), _host(8), True, None),
        (("cuda",), _host(12), True, "cuda"),
        (("cuda",), _host(11), True, None),
        (("cuda",), _host(11), False, "cuda"),
        (("cuda",), _host(8), False, None),
        (("cuda", "cpu"), _host(8), True, "cpu"),
        (("cpu",), _host(None), True, "cpu"),
        (("mps", "cpu"), _host(None, apple=True), True, "mps"),
    ],
    ids=["small-card", "card", "between", "between-not-deterministic", "small-card-too", "cpu-too", "cpu", "mps"],
)
def test_transformers_is_placed_only_on_a_card_that_holds_the_default_frame(
    devices: tuple[str, ...], host: HardwareInfo, on: bool, placed: str | None
) -> None:
    """A card under the memory its mode needs is refused, or passed over for the CPU; the CPU and mps are not held."""
    laptop = ExecutionProfile.load("laptop", {"stack_preferences": {"video.describe_scene": ["transformers"]}})
    classes = {name: c for name, c in laptop.resource_classes.items() if c.device in devices}
    profile = laptop.model_copy(update={"devices": devices, "resource_classes": classes})
    task, entry = REGISTRY.spec("video.describe_scene"), CATALOGUE.entry(describe.QWEN3_VL)

    def place() -> str:
        params = transformers_backend.TransformersParams(deterministic=on)
        return resolve_execution(task, entry, profile, host, REGISTRY, CATALOGUE, lambda _: params).device

    if placed is None:
        with pytest.raises(DeviceTooSmall):
            place()
    else:
        assert place() == placed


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

        def generate(self, request: Any, schema: Any, max_new_tokens: int, what: str) -> vllm_engine.Generated:  # noqa: ANN401
            asked.append((request, schema))
            if max_new_tokens == 1:
                raise vllm_engine.Refused(what)
            return vllm_engine.Generated(GOOD, "length" if max_new_tokens == 8 else "stop")

    engine = Engine()
    assert engine.reply("x", None, _params(max_new_tokens=8)) == describe.Reply(GOOD, cut_off=True)
    assert engine.reply("x", None, _params(max_new_tokens=9)) == describe.Reply(GOOD, cut_off=False)
    settings = packaged_settings()
    limits = reply.Limits(settings.max_tiles, settings.max_notes_chars)
    assert asked == [({"prompt": "text"}, reply.schema(limits))] * 2
    with pytest.raises(describe.TooLong, match="a repair"):
        engine.reply("x", None, _params(max_new_tokens=1))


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
    none = {**settings.model_dump(), "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}}
    with pytest.raises(ValidationError, match="image"):
        vllm_backend.VllmParams.model_validate({"settings": none})


@logic
def test_neither_backend_claims_that_a_batch_changes_no_reply() -> None:
    """The formation of a batch is part of a result's key on both backends, and each request holds one video."""
    task = REGISTRY.spec("video.describe_scene")
    for backend in REGISTRY.backends(task.name):
        assert not backend.batch_invariant and backend.output_affecting == ("batch_formation",)
        assert request_components(backend)["batch_formation"] == SINGLE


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
