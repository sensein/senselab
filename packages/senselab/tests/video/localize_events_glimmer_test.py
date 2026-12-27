"""Backend `glimmer` of `video.localize_events`: what the model is sent, how its reply is read, and failed windows."""

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab.multimodal.vllm_engine import EngineStartFailed, Generated, Refused
from senselab.video.tasks.localize_events import glimmer as worker
from senselab.video.tasks.localize_events.api import LocalizeEventsParams
from senselab.video.tasks.localize_events.glimmer_backend import GlimmerParams, glimmer_settings
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

logic = pytest.mark.logic

NS = 1_000_000_000
LABELS = {"square": "a red square is on screen", "tone": "a light flashes"}
SPECS = {b.name: b for b in REGISTRY.backends("video.localize_events")}
BASELINE_KEYED = {
    "version": "5",
    "models": ("Qwen/Qwen3-Omni-30B-A3B-Instruct",),
    "batch_invariant": True,
    "output_affecting": (),
}


def _params(backend: dict[str, Any] | None = None, **given: Any) -> dict[str, Any]:  # noqa: ANN401
    task = LocalizeEventsParams.model_validate({"instruction": "List them.", "labels": LABELS, "fps": 5, **given})
    own = GlimmerParams.model_validate(backend or {})
    return {**task.model_dump(mode="json"), "backend_params": own.model_dump(mode="json")}


def _item(name: str = "a", frames: int = 2 * AVI_FPS) -> dict[str, Any]:
    video = synth_video(scratch_directory() / f"glimmer-{name}-{frames}.avi", frames=frames)
    return {
        "id": name,
        "inputs": {"video": wire_form(video), "audio": wire_form(Absent(cause_class="content", cause="no-audio"))},
    }


def _framed(answer: str) -> str:
    return f' to=self<|message|>I see {{"events": 1}}.<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>'


def _events(*rows: tuple[str, float, float]) -> str:
    return json.dumps({"events": [{"label": n, "start_s": a, "end_s": b} for n, a, b in rows]})


class Said(worker.StubGlimmer):
    """An engine that gives set replies, one for each question, or refuses it; it keeps what it was asked."""

    def __init__(self, *replies: Generated | Exception) -> None:
        """Hold the replies to give, in order."""
        super().__init__()
        self.set, self.asked = list(replies), list[worker.Question]()

    def ask(self, question: worker.Question, given: Any) -> str:  # noqa: ANN401
        """Queue the next reply for `question`, or raise it."""
        reply = self.set[len(self.asked)]
        self.asked.append(question)
        if isinstance(reply, Exception):
            raise reply
        self.held[str(len(self.asked))] = reply
        return str(len(self.asked))


def _run(engine: Said, items: list[dict[str, Any]], params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    state = worker.load({"stub": True, "device": "cpu"})
    params = params or _params()
    state.engine, state.settings = engine, params["backend_params"]["settings"]
    return worker.handle(state, items, params)


def _segments(result: dict[str, Any]) -> Intervals | Absent:
    assert "outputs" in result, result.get("error")
    found = from_wire_form(result["outputs"]["segments"])
    assert isinstance(found, Intervals | Absent)
    return found


@logic
def test_the_time_of_each_frame_stands_before_its_picture_and_the_task_comes_last() -> None:
    """One user message: a frame's own time, then the picture, for every frame, and the prompt at the end."""
    engine = Said(Generated(_framed(_events()), "stop"))
    _run(engine, [_item()])
    [question] = engine.asked
    assert [p["type"] for p in question.content] == ["text", "image"] * 10 + ["text"]
    assert [p["text"] for p in question.content[:6:2]] == ["0.00 s", "0.20 s", "0.40 s"]
    assert question.pictures.shape[0] == 10
    prompt = question.content[-1]["text"]
    assert prompt.startswith(
        "You are shown 2.0 seconds of a recording, from 0.00 to 2.00 seconds, as 10 pictures, 5 a second."
    )
    assert "\nList them.\n\nLabels:\n- square: a red square is on screen\n- tone: a light flashes\n\nRules:" in prompt


@logic
def test_a_point_label_is_asked_as_an_instant_only_when_there_is_one() -> None:
    """The paragraph on instants is sent only with point labels, whose items go to `points`."""
    answer = Generated(_framed(_events(("square", 0.5, 1.0), ("tone", 1.2, 1.2))), "stop")
    engine = Said(answer)
    [result] = _run(engine, [_item()], _params(point_labels=["tone"]))
    points = from_wire_form(result["outputs"]["points"])
    assert isinstance(points, Events) and points.time_ns.tolist() == [1_200_000_000]
    assert "instant" in engine.asked[0].content[-1]["text"]
    plain = Said(Generated(_framed(_events()), "stop"))
    _run(plain, [_item()])
    assert "instant" not in plain.asked[0].content[-1]["text"]


@logic
@pytest.mark.parametrize(
    ("answer", "rows"),
    [
        (_events(("square", 12.5, 13.0)), [("square", 417_000_000, 917_000_000)]),
        (_events(("square", 12.08, 14.08)), [("square", 0, 1_997_000_000)]),
        (_events(), []),
        (_events(("square", 12.05, 13.0)), None),
        (_events(("square", 13.0, 14.2)), None),
        (_events(("square", 13.0, 12.5)), None),
        (_events(("circle", 12.5, 13.0)), None),
        (_events(("square", 12.5, 13.0), ("circle", 12.5, 13.0)), None),
        ('{"events": [{"label": "square", "start_s": 12.5}]}', None),
        ("I could not tell.", None),
        ("", None),
    ],
)
def test_a_reply_is_read_whole_or_not_at_all(answer: str, rows: list[tuple[str, int, int]] | None) -> None:
    """Times are the recording's, to the hundredth the prompt writes; one invalid item makes the reply invalid."""
    window = (12_083_000_000, 14_083_000_000)
    assert worker.read(Generated(_framed(answer), "stop"), list(LABELS), (), window, strict=True)[0] == rows


@logic
@pytest.mark.parametrize(
    "reply",
    [
        Generated(_framed(_events()).removesuffix("<|eot|>"), "length"),
        Generated(' to=self<|message|>{"events": []}<|eom|>', "stop"),
    ],
)
def test_a_reply_cut_off_or_without_an_answer_is_invalid(reply: Generated) -> None:
    """A reply that ends at the token limit is not read, and what the model tells itself is no answer."""
    assert worker.read(reply, list(LABELS), (), (0, 2 * NS), strict=True)[0] is None


@logic
def test_a_failed_window_is_absent_and_never_an_empty_one() -> None:
    """In one request: an unreadable and a refused window are `Absent` with their cause, an empty list is empty."""
    engine = Said(Generated(_framed("nonsense"), "stop"), Refused("too long"), Generated(_framed(_events()), "stop"))
    results = _run(engine, [_item("a"), _item("b"), _item("c")])
    unread, refused, empty = map(_segments, results)
    assert isinstance(unread, Absent) and (unread.cause_class, unread.cause) == ("content", "invalid-reply")
    assert isinstance(refused, Absent) and refused.cause == "too-long"
    assert isinstance(empty, Intervals) and empty.start_ns.size == 0
    assert all(isinstance(from_wire_form(r["outputs"]["points"]), Absent) for r in results[:2])
    assert [r["notes"][0]["counts"]["unparsed"] for r in results] == [1, 0, 0]


@logic
def test_a_clip_of_more_pictures_than_a_request_may_carry_is_refused_with_what_to_change() -> None:
    """The refusal comes before the engine is asked, and leaves the other items of the request."""
    engine = Said(Generated(_framed(_events()), "stop"))
    settings = GlimmerParams().settings.model_dump()
    settings["limit_mm_per_prompt"]["image"] = 10
    long, short = _run(engine, [_item("a", 3 * AVI_FPS), _item("b")], _params({"settings": settings}))
    assert "15 pictures" in str(long["error"]) and "limit_mm_per_prompt.image" in str(long["error"])
    assert isinstance(_segments(short), Intervals)


@logic
def test_sound_that_was_given_is_noted_as_not_used() -> None:
    """The result's note counts a sound the model was not given."""
    item = _item()
    item["inputs"]["audio"] = {"format": "audio@3.0"}
    [result] = _run(Said(Generated(_framed(_events()), "stop")), [item])
    assert result["notes"][0]["counts"][worker.AUDIO_UNUSED] == 1


@logic
def test_a_vllm_without_the_picture_order_of_the_model_is_refused(tmp_path: Path) -> None:
    """An engine that never reads the setting would swap height and width without an error."""
    source = tmp_path / "models" / "muse_glimmer" / "common" / "model.py"
    source.parent.mkdir(parents=True)
    source.write_text("class MuseGlimmer: ...")
    with pytest.raises(EngineStartFailed, match="use_ij_pos_encoding"):
        worker.check_picture_order(tmp_path)
    source.write_text('ij = getattr(config, "use_ij_pos_encoding", False)')
    worker.check_picture_order(tmp_path)


@logic
def test_the_settings_of_the_model_are_the_trials_and_enter_the_key() -> None:
    """The packaged backend params, which a call identity holds whole."""
    given = GlimmerParams().request
    assert (given.long_side_px, given.reasoning_effort, given.max_reply_tokens) == (640, "high", 12_000)
    assert (given.temperature, given.top_p, given.top_k, given.seed) == (1.0, 0.95, 64, 0)
    assert SPECS["glimmer"].output_affecting == ("batch_formation",)
    with pytest.raises(ValidationError):
        GlimmerParams.model_validate({"long_side_px": 5})


@logic
@pytest.mark.parametrize("name", ["min_window_s", "max_new_tokens", "audio_tolerance_s"])
def test_a_task_param_the_backend_does_not_use_is_refused_unless_left_alone(name: str) -> None:
    """A changed value that would do nothing is refused; the defaults pass."""
    default = LocalizeEventsParams.model_validate({"instruction": "List them.", "labels": LABELS})
    assert not SPECS["glimmer"].unsupported(default)
    [refused] = SPECS["glimmer"].unsupported(default.model_copy(update={name: getattr(default, name) + 1}))
    assert refused.startswith(name)


@logic
def test_the_first_backend_is_the_one_there_was_and_its_keyed_fields_are_unchanged() -> None:
    """`vllm` is still the default, with the version, model and batching its keys are made of."""
    first = next(iter(REGISTRY.backends("video.localize_events")))
    assert first.name == "vllm"
    assert {k: getattr(first, k) for k in BASELINE_KEYED} == BASELINE_KEYED


@logic
def test_every_picture_is_reduced_to_the_long_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame reader is asked for pictures of the backend param's size."""
    sides: list[int | None] = []
    state = worker.load({"stub": True, "device": "cpu"})
    read = state.frames.pixels

    def pixels(video: Any, indices: numpy.ndarray, long_side: int | None = None) -> numpy.ndarray:  # noqa: ANN401
        sides.append(long_side)
        return read(video, indices, long_side)

    monkeypatch.setattr(state.frames, "pixels", pixels)
    worker.handle(state, [_item()], _params({"request": {**GlimmerParams().request.model_dump(), "long_side_px": 320}}))
    assert sides == [320]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith("glimmer::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()


class Template:
    """A processor that keeps what its chat template is given."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **given: Any) -> str:  # noqa: ANN401
        """Keep the arguments and return a text."""
        self.messages, self.given = messages, given
        return "the prompt"


@logic
def test_the_models_template_is_given_the_form_of_the_reply_and_the_settings() -> None:
    """The model reads the reply's JSON schema, with its labels, and the pinned date."""
    pictures = numpy.zeros((1, 4, 6, 3), dtype=numpy.uint8)
    params, given = _params(), GlimmerParams().model_dump(mode="json")["request"]
    asked = worker.question(pictures, [0], (0, NS), Fraction(1), params, given["prompt"])
    template = Template()
    assert worker.chat(template, asked, given) == "the prompt"
    form = template.given["response_format"]
    assert form["type"] == "json_schema"
    item = form["json_schema"]["schema"]["properties"]["events"]["items"]
    assert item["properties"]["label"]["enum"] == list(LABELS)
    assert template.given["current_date"] == given["current_date"]
    assert template.given["reasoning_effort"] == given["reasoning_effort"]


@logic
def test_a_window_of_the_sweep_fits_the_default_limit_of_pictures() -> None:
    """A clip is cut at its frames, so it may last a little longer than its window and hold one picture more."""
    own = GlimmerParams().model_dump(mode="json")
    sweep = glimmer_settings().sweep
    assert own["settings"]["limit_mm_per_prompt"]["image"] == sweep.length_s * Fraction(str(sweep.fps)) + 1
