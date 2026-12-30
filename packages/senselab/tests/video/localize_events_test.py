"""`video.localize_events` and its backend `vllm`: the reply's validation, the stub worker, keys and contracts."""

import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import localize_requests_fixture
import numpy
import pytest
from huggingface_hub import constants
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.evaluation import detection_report
from senselab.multimodal import frame_notes, frames, vllm_engine, vllm_settings
from senselab.signal.tasks import merge_windows
from senselab.video.tasks.localize_events import reply, vllm_backend
from senselab.video.tasks.localize_events import vllm as worker
from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, InconsistentInputs, InputsAgree
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import clips, video_io
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.compare import compare
from senselab_core.runtime.execution.nodes import input_refs, plan_nodes
from senselab_core.runtime.execution.outputs import InputClocks, job_clocks
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.keys import call_identity_of
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.planner import plan
from senselab_core.testing import synth
from senselab_core.testing.contracts import base_call, contract_cases, probe_request
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, InfrastructureFault, UnsupportedInput
from senselab_worker.files import clip_wire
from senselab_worker.precision import PrecisionMismatch
from senselab_worker.units import frame_at

logic = pytest.mark.logic

LOCK_RECORDS = packaged_lock_records("senselab")
TASK = "video.localize_events"
NS = 1_000_000_000
STEP = NS // AVI_FPS
RATE = worker.STUB_AUDIO_RATE
LABELS = {"square": "a red square is on screen", "tone": "a beep is heard"}
WINDOW_NS = 10 * NS
COUNTS = (
    *reply.COUNT_KEYS,
    worker.AUDIO_FILLED,
    worker.AUDIO_ABSENT,
    frame_notes.HELD_FRAMES,
    frame_notes.LATE_FRAMES,
    frame_notes.PASSED_OVER,
    worker.FIRST_FRAME_GAP,
    worker.UPSCALED_FRAMES,
)


def _video(count: int, name: str = "a") -> Video:
    return synth_video(scratch_directory() / f"{name}-{count}.avi", frames=count)


def _audio(seconds: float, rate: int = RATE, channels: int = 1) -> dict[str, Any]:
    samples = numpy.zeros((channels, round(seconds * rate)), dtype=numpy.float32)
    return {
        "format": "audio@5.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": samples}},
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    task = REGISTRY.spec(TASK)
    backend = next(iter(REGISTRY.backends(TASK)))
    base = LocalizeEventsParams.model_validate({"instruction": "List them.", "labels": LABELS, **given})
    return {**probe_request(task, backend), **base.model_dump(mode="json")}


def _run(items: list[dict[str, Any]], **given: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    return worker.handle(worker.load({"stub": True, "device": "cpu"}), items, _params(**given))


def _item(video: Video, audio: Any = None, name: str = "a") -> dict[str, Any]:  # noqa: ANN401
    sound = wire_form(Absent(cause_class="content", cause="no-video")) if audio is None else audio
    return {"id": name, "inputs": {"video": wire_form(video), "audio": sound}}


def _outputs(result: dict[str, Any]) -> tuple[Any, Any]:
    assert "outputs" in result, result.get("error")
    return from_wire_form(result["outputs"]["segments"]), from_wire_form(result["outputs"]["points"])


# The reply


@logic
def test_reply_labels_outside_set_dropped_and_counted() -> None:
    """A label outside the set is dropped and counted; a case or spelling variant is folded and counted."""
    text = json.dumps(
        [
            {"label": "square", "start_s": 1.0, "end_s": 2.0},
            {"label": "circle", "start_s": 1.0, "end_s": 2.0},
            {"label": "Square", "start_s": 3.0, "end_s": 4.0},
        ]
    )
    rows, counts = reply.parse(text, list(LABELS), WINDOW_NS)
    assert rows == [("square", NS, 2 * NS), ("square", 3 * NS, 4 * NS)]
    assert (counts["bad_label"], counts["folded"]) == (1, 1)


@logic
def test_reversed_and_out_of_window_times_clamped_or_dropped() -> None:
    """A reversed item is dropped; times past the window move to its edges; a zero-length span needs a point label."""
    text = json.dumps(
        [
            {"label": "square", "start_s": 5.0, "end_s": 3.0},
            {"label": "square", "start_s": -1.0, "end_s": 12.0},
            {"label": "square", "start_s": 4.0, "end_s": 4.0},
            {"label": "tone", "start_s": 4.0, "end_s": 4.0},
        ]
    )
    rows, counts = reply.parse(text, list(LABELS), WINDOW_NS, point_labels=("tone",))
    assert rows == [("square", 0, WINDOW_NS), ("tone", 4 * NS, 4 * NS)]
    assert (counts["bad_order"], counts["clamped"]) == (2, 1)


@logic
@pytest.mark.parametrize(("end", "clamped"), [(20.0, 0), (20.1, 1)])
def test_an_event_up_to_the_end_the_prompt_states_is_not_counted_as_changed(end: float, clamped: int) -> None:
    """A window of 19.967 s is 20.0 s in its prompt: an event up to there ends with the window."""
    window = 19_967_000_000
    assert "20.0" in reply.prompt({"head": "{win}", "rules": ""}, "", [("square", "")], window)
    rows, counts = reply.parse(json.dumps([{"label": "square", "start_s": 5, "end_s": end}]), list(LABELS), window)
    assert (rows, counts["clamped"]) == ([("square", 5 * NS, window)], clamped)


@logic
def test_truncated_reply_salvaged() -> None:
    """A list cut off by the token limit keeps its whole objects and is counted as salvaged."""
    text = '[{"label": "square", "start_s": 1.0, "end_s": 2.0}, {"label": "tone", "start_s": 3.0, "end'
    rows, counts = reply.parse(text, list(LABELS), WINDOW_NS)
    assert rows == [("square", NS, 2 * NS)] and counts["salvaged"] == 1


@logic
@pytest.mark.parametrize(
    ("text", "count"),
    [("no list here", "unparsed"), ("[]", "empty"), ("None.", "empty"), ("<think>x</think>[]", "empty")],
)
def test_a_reply_with_no_items_says_why(text: str, count: str) -> None:
    """No list at all is `unparsed`; an empty list or an explicit none is `empty`."""
    rows, counts = reply.parse(text, list(LABELS), WINDOW_NS)
    assert rows == [] and counts[count] == 1 and sum(counts.values()) == 1


@logic
def test_strict_accepts_exact_labels_only() -> None:
    """Under `strict` a folded label and a time under another key are not read."""
    text = json.dumps([{"label": "Square", "start_s": 1, "end_s": 2}, {"label": "tone", "start": 1, "end": 2}])
    assert reply.parse(text, list(LABELS), WINDOW_NS)[0] == [("square", NS, 2 * NS), ("tone", NS, 2 * NS)]
    rows, counts = reply.parse(text, list(LABELS), WINDOW_NS, strict=True)
    assert rows == [] and (counts["bad_label"], counts["bad_item"]) == (1, 1)


@logic
def test_reply_times_are_exact_ns_of_the_seconds_written() -> None:
    """`0.1000000005` s is 100 000 000 ns, half to even, not its binary float's 100 000 001; clock text reads too."""
    text = json.dumps([{"label": "square", "start_s": 0.1000000005, "end_s": "1:02.5"}])
    assert reply.parse(text, list(LABELS), 100 * NS)[0] == [("square", 100_000_000, 62_500_000_000)]


@logic
def test_schema_enum_is_the_label_set() -> None:
    """The schema is a list of objects whose label is an enum of the labels in order; times are numbers."""
    found = reply.schema(["b", "a"])
    item = found["items"]
    assert found["type"] == "array" and item["properties"]["label"]["enum"] == ["b", "a"]
    assert item["required"] == ["label", "start_s", "end_s"] and item["additionalProperties"] is False


@logic
def test_the_prompt_is_the_template_around_the_instruction_and_the_labels_in_order() -> None:
    """The window's length is in the head and the rules; labels appear as given, the first one in the example."""
    template = packaged_settings().prompt
    text = reply.prompt(
        {"head": template.head, "rules": template.rules}, "List them.", [("b", "B"), ("a", "A")], 30 * NS
    )
    assert text.count("30.0") >= 2 and text.index("- b: B") < text.index("- a: A")
    assert '"label": "b"' in text and "List them." in text


# Params and keys


@logic
def test_labels_keep_their_order_and_point_labels_are_labels() -> None:
    """A mapping of labels keeps its order; a repeated label and a point label outside the set are refused."""
    params = LocalizeEventsParams.model_validate({"instruction": "x", "labels": {"b": "B", "a": "A"}})
    assert [label.name for label in params.labels] == ["b", "a"]
    for bad in (
        {"instruction": "x", "labels": {}},
        {"instruction": "", "labels": LABELS},
        {"instruction": "x", "labels": [{"name": "a", "definition": "A"}] * 2},
        {"instruction": "x", "labels": LABELS, "point_labels": ["circle"]},
        {"instruction": "x", "labels": LABELS, "fps": "9.99x"},
    ):
        with pytest.raises(ValidationError):
            LocalizeEventsParams.model_validate(bad)


def _key(params: LocalizeEventsParams) -> str:
    task = REGISTRY.spec(TASK)
    call, placement = base_call(task, next(iter(REGISTRY.backends(TASK))))
    return call_identity_of(replace(call, params=params), placement).digest()


@logic
def test_prompt_template_enters_the_key() -> None:
    """The template, the label order and each label's definition are in the call's key."""
    base = LocalizeEventsParams.model_validate({"instruction": "x", "labels": LABELS})
    head = base.prompt.model_copy(update={"head": base.prompt.head + " Watch closely."})
    swapped = dict(reversed(LABELS.items()))
    variants = [
        base.model_copy(update={"prompt": head}),
        LocalizeEventsParams.model_validate({"instruction": "x", "labels": swapped}),
        LocalizeEventsParams.model_validate({"instruction": "x", "labels": {**LABELS, "tone": "a whistle"}}),
    ]
    keys = {_key(base), *(_key(v) for v in variants)}
    assert len(keys) == 4


# The worker on the stub engine


@logic
def test_localized_times_state_the_models_temporal_grid_step() -> None:
    """The step is the temporal patch over `fps`, or the reply's resolution when that is coarser."""
    assert worker.time_step_ns(2, Fraction(2), 0.1) == NS
    assert worker.time_step_ns(2, Fraction(25), 0.1) == NS // 10
    assert worker.time_step_ns(2, Fraction(5), 0.1) == 400_000_000
    [result] = _run([_item(_video(10), _audio(0.4))], fps="5")
    segments, points = _outputs(result)
    assert isinstance(segments, Intervals) and isinstance(points, Events)
    assert segments.time_step_ns == points.time_step_ns == 400_000_000


@logic
def test_segments_and_points_are_relative_to_the_item_and_split_by_point_labels() -> None:
    """A whole video of 0.4 s at 5 fps: the stub's first label spans half, the point label sits at the midpoint."""
    video = _video(10)
    [result] = _run([_item(video, _audio(0.4))], fps="5", point_labels=["tone"])
    segments, points = _outputs(result)
    assert segments.clock_id == points.clock_id == video.anchor.clock_id
    assert list(zip(segments.label.tolist(), segments.start_ns.tolist(), segments.end_ns.tolist(), strict=True)) == [
        ("square", 0, 200_000_000)
    ]
    assert (points.label.tolist(), points.time_ns.tolist(), points.value) == (["tone"], [200_000_000], None)
    assert result["notes"] == [{"backend": "vllm", "counts": dict.fromkeys(COUNTS, 0)}]


@logic
def test_refused_window_halved_then_absent() -> None:
    """A window over the stub's limit is halved at an instant, its halves rebased; below `min_window_s` it is Absent."""
    video = _video(96)
    [result] = _run([_item(video, _audio(3.84))], fps="5", min_window_s=0.5)
    segments, _ = _outputs(result)
    assert segments.start_ns.tolist() == [0, NS, 2 * NS, 3 * NS]
    assert result["notes"][0]["counts"]["refused"] == 3
    [refused] = _run([_item(video, _audio(3.84))], fps="5", min_window_s=1.0)
    assert refused["outputs"]["segments"]["cause"] == refused["outputs"]["points"]["cause"] == "too-long"


LENGTH_REFUSALS = [
    "The decoder prompt (length 40000) is longer than the maximum model length of 32768. Make sure that ...",
    "The decoder prompt (length 32768) plus the number of requested output tokens (at least 1) is longer than the "
    "maximum model length of 32768. Make sure that ...",
    "The decoder prompt contains a(n) video item with 30000 embedding tokens, which exceeds the pre-allocated encoder "
    "cache size 25088. Please reduce the input size or increase the encoder cache size by setting ...",
]
"""vLLM 0.32's refusals of a request too long for its context or its encoder cache (`input_processor.py`)."""
OTHER_REFUSALS = [
    "max_tokens must be at least 1, got 0.",
    "This model does not support generation",
    "The prompt's multimodal items need 30000 encoder cache tokens, more than the encoder cache size of 25088. "
    "They must fit together when chunked prefill is disabled.",
]
"""vLLM validation errors that are not a window too long: a fault of the request, never halved."""


@logic
@pytest.mark.parametrize(
    ("message", "too_long"), [(m, True) for m in LENGTH_REFUSALS] + [(m, False) for m in OTHER_REFUSALS]
)
def test_only_a_length_or_encoder_cache_refusal_is_a_window_too_long(message: str, too_long: bool) -> None:
    """The three length refusals of the pinned vLLM are `too_long`; any other validation error is not."""
    assert vllm_engine.too_long(message) is too_long


@logic
def test_a_request_the_engine_refuses_otherwise_is_a_typed_fault_and_never_halved() -> None:
    """A refusal that is not a length one fails its item, naming the window; no window is halved or made absent."""
    seen: list[worker.Window] = []

    class Rejecting(worker.StubEngine):
        def answer(self, window: worker.Window) -> str:
            seen.append(window)
            raise vllm_engine.RequestRefused("the engine refused the request: max_tokens must be at least 1")

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5")
    state.engine, state.settings = Rejecting(), params["backend_params"]["settings"]
    [result] = worker.handle(state, [_item(_video(96), _audio(3.84))], params)
    assert isinstance(result.get("error"), vllm_engine.RequestRefused) and len(seen) == 1


class _Template:
    """A processor whose chat template is the content's types and texts."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> str:  # noqa: ANN401
        return json.dumps(messages)


@logic
def test_the_engine_request_names_fps_as_a_scalar_and_the_audio_as_the_videos_own() -> None:
    """`fps` is one number for the one video; with audio the processor reads it as the video's, at the model's rate."""
    frames = numpy.zeros((4, 8, 8, 3), dtype=numpy.uint8)
    audio = numpy.zeros(RATE, dtype=numpy.float32)
    window = worker.Window("List them.", {}, frames, Fraction(5, 2), audio, 8, frozenset())
    request = worker.engine_request(_Template(), window, RATE)
    assert request["mm_processor_kwargs"] == {"fps": 2.5, "use_audio_in_video": True}
    assert request["multi_modal_data"]["audio"][1] == RATE and request["multi_modal_data"]["video"] is frames
    silent = worker.engine_request(_Template(), worker.Window("x", {}, frames, Fraction(2), None, 8, frozenset()), RATE)
    assert silent["mm_processor_kwargs"] == {"fps": 2.0} and "audio" not in silent["multi_modal_data"]


@logic
def test_a_video_with_no_audio_is_localized_alone_and_its_absence_counted() -> None:
    """An `Absent` audio (demux's `no-audio`) sends the video alone and sets `audio_absent` 1 in the validation note."""
    [result] = _run(
        [_item(_video(10), {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio"})], fps="5"
    )
    assert result["notes"][0]["counts"][worker.AUDIO_ABSENT] == 1
    [heard] = _run([_item(_video(10), _audio(0.4))], fps="5")
    assert heard["notes"][0]["counts"][worker.AUDIO_ABSENT] == 0


@logic
@pytest.mark.parametrize("left_out", [False, True])
def test_an_absent_audio_sends_the_video_alone_and_says_so_in_the_prompt(left_out: bool) -> None:
    """With an `Absent` audio, or none given, the window carries none and the prompt's head is the one without sound."""
    seen: list[worker.Window] = []

    class Recording(worker.StubEngine):
        def answer(self, window: worker.Window) -> str:
            seen.append(window)
            return "[]"

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5")
    state.engine, state.settings = Recording(), params["backend_params"]["settings"]
    silent = _item(_video(10))
    if left_out:
        silent["inputs"]["audio"] = None
    [result] = worker.handle(state, [silent], params)
    assert result["notes"][0]["counts"][worker.AUDIO_ABSENT] == 1
    worker.handle(state, [_item(_video(10), _audio(0.4))], params)
    assert seen[0].audio is None and "silent" in seen[0].prompt
    assert seen[1].audio is not None and seen[1].audio.shape == (round(0.4 * RATE),) and "soundtrack" in seen[1].prompt


@logic
def test_each_window_carries_its_own_span_of_the_audio() -> None:
    """A halved clip's windows each carry the audio of their own span, at the model's rate."""
    seen: list[worker.Window] = []

    class Recording(worker.StubEngine):
        def answer(self, window: worker.Window) -> str:
            seen.append(window)
            return super().answer(window)

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5", min_window_s=0.5)
    state.engine, state.settings = Recording(), params["backend_params"]["settings"]
    audio = _audio(3.84)
    audio["groups"]["audio"]["data"] = numpy.arange(round(3.84 * RATE), dtype=numpy.float32)[None, :]
    worker.handle(state, [_item(_video(96), audio)], params)
    answered = [w for w in seen if w.frames.shape[0] <= worker.STUB_MAX_FRAMES]
    assert [w.audio.shape[0] for w in answered if w.audio is not None] == [RATE, RATE, RATE, round(0.84 * RATE)]
    assert [int(w.audio[0]) for w in answered if w.audio is not None] == [k * RATE for k in range(4)]


@logic
@pytest.mark.parametrize(
    ("audio", "step"),
    [(_audio(0.4, channels=2), "signal.channels"), (_audio(0.4, rate=8000), "signal.resample")],
    ids=["stereo", "8k"],
)
def test_audio_the_model_does_not_take_is_refused(audio: dict[str, Any], step: str) -> None:
    """Stereo audio and another sampling rate are refused, naming the task that mixes or resamples it."""
    [result] = _run([_item(_video(10), audio)], fps="5")
    assert isinstance(result["error"], ContentFault)
    assert step in str(result["error"])


@logic
def test_the_requests_at_every_rate_that_divides_a_constant_frame_rate_are_those_recorded() -> None:
    """The prompts, frames, rate and audio sent are those of backend version 4.

    `data/localize_requests.json` is what `localize_requests_fixture.py` prints, over standard rates,
    container ticks, whole videos and clips, stated and unstated rates, and windows halved.
    """
    recorded = json.loads((Path(__file__).parent / "data" / "localize_requests.json").read_text())
    found = localize_requests_fixture.digests()
    assert len(recorded) > 150 and {name: found.get(name) for name in recorded} == recorded


MS = 1_000_000
GAP_MS = [*range(0, 1000, 40), *range(3000, 4000, 40)]
"""Frames at 25 fps for 1 s, none for 2 s, then 1 s more."""


def _sent(
    line: frames.Timeline, fps: str, reply: str = "[]", limit: int = 99, audio: bool = True
) -> tuple[list[worker.Window], Any]:
    engine = localize_requests_fixture.Recorder(limit, reply)
    result = localize_requests_fixture.sent(line, fps, engine, audio=audio)
    assert "outputs" in result, result.get("error")
    return engine.windows, result


@logic
def test_an_instant_in_a_gap_is_sent_the_frame_on_screen() -> None:
    """Through a gap the frame before it is repeated, so a frame's place in the request stays its time."""
    [window], result = _sent(frames.timeline_of([t * MS for t in GAP_MS], None), "5")
    assert window.frames.tolist() == [0, 5, 10, 15, 20, *[24] * 10, 25, 30, 35, 40, 45] and window.fps == 5
    assert window.audio is not None and window.audio.size == round(4.0 * RATE)
    [note] = result["notes"]
    assert note["counts"][frame_notes.HELD_FRAMES] == 10 and note["spans_ns"] == {
        frame_notes.HELD_FRAMES: [[NS, 3 * NS]]
    }


@logic
def test_a_reply_after_a_gap_is_at_the_time_the_model_wrote() -> None:
    """An event the model places after a gap keeps its time: the frames and the audio run on one clock."""
    reply = '[{"label": "square", "start_s": 3.2, "end_s": 3.8}, {"label": "tone", "start_s": 3.4, "end_s": 3.4}]'
    _, result = _sent(frames.timeline_of([t * MS for t in GAP_MS], None), "5", reply)
    segments, points = _outputs(result)
    assert (segments.start_ns.tolist(), segments.end_ns.tolist()) == ([3200 * MS], [3800 * MS])
    assert points.time_ns.tolist() == [3400 * MS]


@logic
def test_a_window_inside_a_gap_holds_the_frame_on_screen() -> None:
    """A halved window with no frame of its own is sent the repeated one."""
    windows, _ = _sent(frames.timeline_of([t * MS for t in GAP_MS], None), "5", limit=5)
    assert [w.frames.tolist() for w in windows if len(w.frames) <= 5] == [
        [0, 5, 10, 15, 20],
        [24] * 5,
        [24] * 5,
        [25, 30, 35, 40, 45],
    ]


@logic
@pytest.mark.parametrize("clip", [False, True])
def test_nothing_is_sent_before_the_first_frame_and_a_clip_holds_its_last_to_its_end(clip: bool) -> None:
    """Instant 0 is the first frame; after the last one a clip repeats it to its end, a whole video has ended."""
    times = [(2000 + t) * MS for t in (0, 210, 390, 600, 1010)]
    line = frames.clip_timeline(times, (1500 * MS, 4100 * MS)) if clip else frames.timeline_of(times, None)
    windows, result = _sent(line, "5")
    held = [[900, 1100], [1300, 1500], [1700, 2500]] if clip else [[2400, 2600], [2800, 3000]]
    assert windows[0].frames.tolist() == ([0, 1, 2, 3, 3, 4, 4, 4, 4, 4] if clip else [0, 1, 2, 3, 3, 4])
    assert result["notes"][0]["spans_ns"] == {
        frame_notes.HELD_FRAMES: [[a * MS, b * MS] for a, b in held],
        worker.FIRST_FRAME_GAP: [[0, (500 if clip else 2000) * MS]],
    }


@logic
def test_a_rate_that_does_not_divide_the_frame_rate_is_taken_by_the_frames_times() -> None:
    """6 fps of 25 takes the first frame at or after each sixth of a second, none repeated."""
    [window], result = _sent(frames.timeline_of([i * STEP for i in range(25)], Fraction(25)), "6")
    assert (
        window.frames.tolist() == [0, 5, 9, 13, 17, 21] and result["notes"][0]["counts"][frame_notes.HELD_FRAMES] == 0
    )


@logic
def test_an_instant_whose_frame_may_be_one_too_late_is_recorded() -> None:
    """The note names the instant and the frame sent for it: 200.6 ms, after a frame that reads 200 ms on 1 ms ticks."""
    times = [t * MS for t in (0, 100, 200, 301, 402)]
    _, result = _sent(frames.timeline_of(times, None, tick_ns=MS), "5000/1003")
    [note] = result["notes"]
    assert note["counts"][frame_notes.LATE_FRAMES] == 1 and note["counts"][frame_notes.HELD_FRAMES] == 0
    assert note["spans_ns"] == {frame_notes.LATE_FRAMES: [[200_600_000, 301 * MS]]}


@logic
def test_a_frame_that_reads_just_beyond_the_tolerance_is_recorded_as_passed_over() -> None:
    """On 90 kHz ticks the frame of 1 s reads 0.103 ms early: the next one is sent, and the note says where."""
    tick = Fraction(NS, 90_000)
    times = [round(t * tick) for t in (0, 45_000, 60_000, 90_000 - Fraction(37, 4), 93_600, 135_000)]
    [window], result = _sent(frames.timeline_of(times, None, tick_ns=tick), "2")
    [note] = result["notes"]
    assert window.frames.tolist()[:4] == [0, 1, 4, 5]
    assert (note["counts"][frame_notes.PASSED_OVER], note["counts"][frame_notes.LATE_FRAMES]) == (1, 0)
    assert note["spans_ns"][frame_notes.PASSED_OVER] == [[NS, 1040 * MS]]


@logic
def test_a_first_frame_one_period_after_the_start_is_recorded() -> None:
    """At 5 fps the period is 200 000 000 ns: a first frame at it is sent from the start, and the gap is in the note."""
    [window], result = _sent(frames.timeline_of([200_000_000 + i * STEP for i in range(11)], None), "5")
    assert window.audio is not None and int(window.audio[0]) == 0
    [note] = result["notes"]
    assert note["counts"][worker.FIRST_FRAME_GAP] == 1
    assert note["spans_ns"] == {worker.FIRST_FRAME_GAP: [[0, 200_000_000]]}


@logic
def test_a_first_frame_more_than_one_period_after_the_start_starts_at_the_first_frame() -> None:
    """One ns over a period, the window's sound starts at the first frame, and so does an event at its 0 s."""
    line = frames.timeline_of([200_000_001 + i * STEP for i in range(11)], None)
    [window], result = _sent(line, "5", '[{"label": "square", "start_s": 0.0, "end_s": 0.1}]')
    assert window.audio is not None and int(window.audio[0]) == frame_at(200_000_001, RATE)
    assert _outputs(result)[0].start_ns.tolist() == [200_000_001]
    [note] = result["notes"]
    assert note["counts"][worker.FIRST_FRAME_GAP] == 1
    assert note["spans_ns"] == {worker.FIRST_FRAME_GAP: [[0, 200_000_001]]}


@logic
def test_a_first_frame_more_than_one_period_after_the_start_without_sound_starts_at_the_first_frame() -> None:
    """Without sound, too, an event at 0 s of the window is at the first frame."""
    line = frames.timeline_of([200_000_001 + i * STEP for i in range(11)], None)
    _, result = _sent(line, "5", '[{"label": "square", "start_s": 0.0, "end_s": 0.1}]', audio=False)
    assert _outputs(result)[0].start_ns.tolist() == [200_000_001]
    [note] = result["notes"]
    assert note["counts"][worker.FIRST_FRAME_GAP] == 1
    assert note["spans_ns"] == {worker.FIRST_FRAME_GAP: [[0, 200_000_001]]}


@logic
def test_a_first_frame_at_the_start_has_no_gap_record() -> None:
    """A first frame at 0 ns counts no gap and gives no span for it."""
    _, result = _sent(frames.timeline_of([i * STEP for i in range(11)], None), "5")
    [note] = result["notes"]
    assert note["counts"][worker.FIRST_FRAME_GAP] == 0
    assert worker.FIRST_FRAME_GAP not in note.get("spans_ns", {})


def _uneven_20s(early_ns: int, tick: Fraction) -> frames.Timeline:
    """25 fps for 20 s with no frame from 3 to 4 s, the frame of 10 s reading `early_ns` before it."""
    times = [i * STEP for i in range(500) if not 75 < i < 100]
    times[times.index(10 * NS)] -= early_ns
    return frames.timeline_of(times, None, tick_ns=tick)


SQUARE_AT_START = '[{"label": "square", "start_s": 0.0, "end_s": 0.1}]'


@logic
def test_a_frame_that_reads_early_is_in_the_half_of_its_instant() -> None:
    """Halved at a frame that reads 44 us early, each half holds its own 20 frames and starts with its audio."""
    windows, result = _sent(_uneven_20s(44_444, Fraction(NS, 90_000)), "2", SQUARE_AT_START, limit=21)
    assert [len(w.frames) for w in windows] == [40, 20, 20]
    assert windows[2].audio is not None and int(windows[2].audio[0]) == 10 * RATE
    assert _outputs(result)[0].start_ns.tolist() == [0, 10 * NS]


@logic
def test_a_clip_that_ends_on_an_instant_is_not_sent_that_instants_frame() -> None:
    """A clip of 10 s at 2 fps is sent 20 frames, though it holds a frame that reads early of the instant at its end."""
    tick = Fraction(NS, 600)
    source = _uneven_20s(700_000, tick).times_ns
    line = frames.clip_timeline(source[source < 10 * NS].tolist(), (0, 10 * NS), tick_ns=tick)
    [window], _ = _sent(line, "2")
    assert len(window.frames) == 20 and window.audio is not None and window.audio.size == 10 * RATE


@logic
def test_a_60000_1001_clip_is_halved_at_an_instant() -> None:
    """On 1 ms ticks its middle, 1012 ms, lies between instants: it is split at the nearest, and the sound follows."""
    rate = Fraction(60000, 1001)
    times = [round(i * 1000 / rate) * MS for i in range(5, 126)]
    line = frames.clip_timeline(times, (times[0] - 5 * MS, times[-1] + 17 * MS), rate=rate, tick_ns=MS)
    windows, result = _sent(line, str(rate), SQUARE_AT_START, limit=70)
    assert [len(w.frames) for w in windows] == [121, 60, 61]
    boundary = 5 * MS + round(60 * NS / rate)
    assert _outputs(result)[0].start_ns.tolist() == [0, boundary]
    first, second = (w.audio for w in windows[1:])
    assert first is not None and second is not None and second[0] == first[-1] + 1
    assert first.size == frame_at(boundary, RATE)


@logic
@settings(max_examples=150)
@given(
    rate=st.sampled_from([Fraction(24000, 1001), Fraction(25), Fraction(30000, 1001), Fraction(60000, 1001)]),
    tick=st.sampled_from([Fraction(1), Fraction(NS, 90_000), Fraction(MS), Fraction(NS, 600)]),
    dropped=st.sets(st.integers(1, 118), max_size=60),
    cut_ms=st.none() | st.integers(0, 30),
    fps=st.sampled_from(["2", "5", "15/2", "10", "30000/1001", "50"]),
    limit=st.integers(1, 40),
)
def test_every_half_starts_at_an_instant_and_its_sound_there(  # noqa: PLR0913 - the parts of an item
    rate: Fraction, tick: Fraction, dropped: set[int], cut_ms: int | None, fps: str, limit: int
) -> None:
    """The windows answered hold every frame and sample once, and each after the first starts at its frame's instant."""
    times = [round(round(i * NS / rate / tick) * tick) for i in range(120) if i not in dropped]
    if cut_ms is None:
        line = frames.timeline_of(times, rate, tick_ns=tick)
    else:
        later = [t + cut_ms * MS for t in times]
        line = frames.clip_timeline(later, (0, later[-1] + STEP), rate=rate, tick_ns=tick)
    engine = localize_requests_fixture.Recorder(limit, SQUARE_AT_START)
    result = localize_requests_fixture.sent(line, fps, engine)
    if "segments" not in result.get("outputs", {}) or result["outputs"]["segments"]["format"] == "absent@1.0":
        return
    whole, answered = engine.windows[0], [w for w in engine.windows if len(w.frames) <= limit]
    sounds = [w.audio for w in answered if w.audio is not None]
    assert whole.audio is not None and numpy.array_equal(numpy.concatenate(sounds), whole.audio)
    assert numpy.concatenate([w.frames for w in answered]).tolist() == whole.frames.tolist()
    sent_frames = numpy.cumsum([len(w.frames) for w in answered[:-1]])
    starts = [int(line.times_ns[0]) + round(k * NS / Fraction(fps)) for k in sent_frames.tolist()]
    first = int(line.times_ns[0]) if Fraction(int(line.times_ns[0])) * Fraction(fps) > NS else 0
    samples = numpy.cumsum([frame_at(first, RATE), *(a.size for a in sounds[:-1])])[1:].tolist()
    assert samples == [frame_at(t, RATE) for t in starts]
    assert _outputs(result)[0].start_ns.tolist() == [first, *starts]
    least = localize_requests_fixture.MIN_WINDOW_S - 1 / (2 * float(Fraction(fps)))
    assert all(w.audio is not None and w.audio.size >= least * RATE - 1 for w in engine.windows[1:])


@logic
def test_an_event_across_the_split_is_one_item_in_each_half() -> None:
    """The halves' items are put together as they are: an interval becomes two that touch, an instant there is twice."""
    reply = json.dumps(
        [{"label": "square", "start_s": 0, "end_s": 99}]
        + [{"label": "tone", "start_s": t, "end_s": t} for t in (0, 99)]
    )
    _, result = _sent(frames.timeline_of([i * STEP for i in range(500)], Fraction(25)), "2", reply, limit=20)
    segments, points = _outputs(result)
    assert (segments.start_ns.tolist(), segments.end_ns.tolist()) == ([0, 10 * NS], [10 * NS, 20 * NS])
    assert points.time_ns.tolist() == [0, 10 * NS, 10 * NS, 20 * NS]


@logic
@pytest.mark.parametrize(
    ("least_s", "halves_s"), [(4.0, [3.75, 4.25]), (4.01, None)], ids=["twice-the-least", "under-twice-the-least"]
)
def test_a_half_is_at_most_half_a_period_shorter_than_min_window_s(
    least_s: float, halves_s: list[float] | None
) -> None:
    """An 8 s clip whose first frame is 0.25 s in has its middle halfway between two instants of 2 fps."""
    line = frames.clip_timeline([250 * MS + i * STEP for i in range(193)], (0, 8 * NS))
    engine = localize_requests_fixture.Recorder(12)
    result = localize_requests_fixture.sent(line, "2", engine, min_window_s=least_s)
    sizes = [w.audio.size / RATE for w in engine.windows if w.audio is not None]
    assert sizes == [8.0, *(halves_s or [])]
    assert (result["outputs"]["segments"].get("cause") == "too-long") == (halves_s is None)


@logic
def test_a_window_of_one_instant_that_is_refused_is_too_long() -> None:
    """There is nothing to split it at, however long it lasts."""
    engine = localize_requests_fixture.Recorder(0)
    result = localize_requests_fixture.sent(frames.clip_timeline([0, STEP], (0, 10 * NS)), "1/10", engine)
    assert result["outputs"]["segments"]["cause"] == "too-long" and len(engine.windows) == 1


@logic
def test_a_rate_above_the_frame_rate_repeats_frames_and_says_so() -> None:
    """50 fps of 25 sends each frame twice, the repeats counted, so its place is still its time."""
    [window], result = _sent(frames.timeline_of([i * STEP for i in range(4)], Fraction(25)), "50")
    assert window.frames.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert result["notes"][0]["counts"][frame_notes.HELD_FRAMES] == 4


@logic
def test_a_clip_is_read_from_its_span_alone() -> None:
    """A clip of frames 20 to 30 gives the stub the clip's frames, its times on the clip's own clock."""
    clip = _clip(_video(40), 20, 30)
    [result] = _run([_item(clip, _audio(1.6))], fps="5")
    segments, _ = _outputs(result)
    assert segments.clock_id == clip.anchor.clock_id and segments.end_ns.tolist() == [200_000_000]


def _clip(video: Video, first: int, stop: int) -> Video:
    span = (first * STEP, stop * STEP)
    [(_, root)] = frames.StubFrames().roots(wire_form(video), [span])
    clip = from_wire_form(clip_wire(wire_form(video), span, str(root), None))
    assert isinstance(clip, Video)
    return clip.model_copy(update={"stamp": video_io.stamp(clip.source)})


@logic
def test_the_agreement_of_the_clips_gives_the_events_an_average_precision() -> None:
    """The square both clips see ranks above the one only the first sees; without scores there is no ranking."""

    class Canned(worker.StubEngine):
        answers = iter(
            (
                '[{"label": "square", "start_s": 0.2, "end_s": 0.4}, '
                '{"label": "square", "start_s": 0.8, "end_s": 1.2}]',
                '[{"label": "square", "start_s": 0.6, "end_s": 1.0}]',
            )
        )

        def answer(self, window: worker.Window) -> str:
            return next(self.answers)

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5")
    state.engine, state.settings = Canned(), params["backend_params"]["settings"]
    video, spans = _video(45), [(0, 40), (5, 45)]
    clips = [_item(_clip(video, *span), name=str(i)) for i, span in enumerate(spans)]
    elements = [_outputs(result)[0] for result in worker.handle(state, clips, params)]
    windows = Intervals(
        start_ns=numpy.array([a for a, _ in spans]) * STEP,
        end_ns=numpy.array([b for _, b in spans]) * STEP,
        label=numpy.array(["", ""]),
        clock_id="video",
        time_step_ns=STEP,
    )
    true = windows.model_copy(
        update={
            "start_ns": numpy.array([8 * NS // 10]),
            "end_ns": numpy.array([12 * NS // 10]),
            "label": numpy.array(["square"]),
        }
    )
    precision, scores = {}, {}
    for score in (None, "agreement"):
        merged = merge_windows.merge(elements, windows, NS // 10, 0, score)
        assert isinstance(merged, Intervals) and merged.start_ns.tolist() == [2 * NS // 10, 8 * NS // 10]
        precision[score] = detection_report({"a": merged}, {"a": true}).metrics["map"].value
        scores[score] = None if merged.values is None else merged.values[:, 0].tolist()
    assert scores == {None: None, "agreement": [0.5, 1.0]}
    assert precision == {None: None, "agreement": 1.0}


def _counting(seconds: float) -> dict[str, Any]:
    """The recording's audio as sample indices, so a window's first sample names where it was cut."""
    audio = _audio(seconds)
    audio["groups"]["audio"]["data"] = numpy.arange(round(seconds * RATE), dtype=numpy.float32)[None, :]
    return audio


@logic
def test_a_clip_takes_its_span_of_the_recordings_audio() -> None:
    """Given the whole recording's audio, a clip of frames 20 to 30 is sent samples 12 800 to 19 200, as crop cuts."""
    seen: list[worker.Window] = []

    class Recording(worker.StubEngine):
        def answer(self, window: worker.Window) -> str:
            seen.append(window)
            return "[]"

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5")
    state.engine, state.settings = Recording(), params["backend_params"]["settings"]
    worker.handle(state, [_item(_clip(_video(40), 20, 30), _counting(1.6))], params)
    [window] = seen
    assert window.audio is not None and window.audio.shape == (6400,) and int(window.audio[0]) == 12_800


@logic
def test_audio_ending_far_before_the_clip_is_refused() -> None:
    """Audio that stops 200 ms inside the clip's span, beyond `audio_tolerance_s`, is a content fault."""
    [result] = _run([_item(_clip(_video(40), 20, 30), _audio(1.0))], fps="5")
    assert isinstance(result["error"], ContentFault) and "ends" in str(result["error"])


@logic
def test_audio_ending_within_the_tolerance_is_filled_with_silence_and_counted() -> None:
    """Audio 40 ms short of the clip's end is zero-filled to the span, and the fill is in the validation note."""
    seen: list[worker.Window] = []

    class Recording(worker.StubEngine):
        def answer(self, window: worker.Window) -> str:
            seen.append(window)
            return "[]"

    state, params = worker.load({"stub": True, "device": "cpu"}), _params(fps="5")
    state.engine, state.settings = Recording(), params["backend_params"]["settings"]
    [result] = worker.handle(state, [_item(_clip(_video(40), 20, 30), _counting(1.16))], params)
    [window] = seen
    short = round(0.04 * RATE)
    assert window.audio is not None and window.audio.shape == (6400,)
    assert not window.audio[-short:].any() and int(window.audio[-short - 1]) == round(1.16 * RATE) - 1
    assert result["notes"][0]["counts"][worker.AUDIO_FILLED] == short


GPU_HOST = HardwareInfo(
    cpu_count=2,
    memory_bytes=2**36,
    gpus=(GpuInfo(name="planning GPU", memory_bytes=2**37, driver=None),),
    apple_silicon=False,
    platform="linux-x86_64",
)
"""A host with one GPU, so the cuda backend places; planning starts no worker."""


def _planned_key(video: Video, audio: Audio, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    assert video.span is not None and video.frames_root is not None
    clips.record(video.stamp.content, (video.span.start_ns, video.span.end_ns), video.frames_root)
    call = TaskCall(
        task=TASK,
        task_version="1",
        inputs={"video": video, "audio": audio},
        params={"instruction": "List them.", "labels": LABELS},
    )
    placed = plan(call, config=RunConfig(), hardware=GPU_HOST)
    [planned] = plan_nodes(placed, input_refs(placed, bind_sources(placed))).values()
    [key] = planned.keys
    return key


@logic
def test_equal_frames_with_other_audio_do_not_share_a_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recording's audio is in the key beside the clip's frames: one clip with two audios is two jobs."""
    clip = _clip(_video(40), 20, 30)
    first = synth.tone(440.0, duration_s=1.6)
    second = synth.tone(880.0, duration_s=1.6)
    keys = [_planned_key(clip, a, tmp_path / str(i), monkeypatch) for i, a in enumerate((first, second, first))]
    assert keys[0] != keys[1] and keys[0] == keys[2]


@logic
def test_equal_frames_at_two_positions_with_one_audio_are_two_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clip's span on its source's clock is in the key: equal frames cut at two places of a recording are two jobs.

    The two clips share their frames' identity, as two windows of a still scene do; the audio each is sent differs.
    """
    here = _clip(_video(40), 10, 20)
    assert here.span is not None
    there = here.model_copy(update={"span": here.span.model_copy(update={"start_ns": 20 * STEP, "end_ns": 30 * STEP})})
    assert there.identity == here.identity
    audio = synth.tone(440.0, duration_s=1.6)
    keys = [_planned_key(c, audio, tmp_path / str(i), monkeypatch) for i, c in enumerate((here, there, here))]
    assert keys[0] != keys[1] and keys[0] == keys[2]


@logic
def test_declaring_the_clip_and_its_sources_audio_on_one_clock_would_refuse_the_pipelines_job() -> None:
    """A clip's clock is its own identity, so `InputsAgree(video, audio)` would refuse a clip with its source's audio.

    The task therefore declares no agreement (clock_agreement_test lists it clock-agnostic).
    """
    source = _video(40)
    clip = _clip(source, 20, 30)
    audio = synth.tone(440.0, duration_s=1.6).model_copy(update={"anchor": source.anchor})
    agreeing = REGISTRY.spec(TASK).model_copy(
        update={"constraints": (InputsAgree(ports=("video", "audio"), property="clock_id"),)}
    )
    with pytest.raises(InconsistentInputs, match="different clocks"):
        job_clocks(agreeing, {"video": [InputClocks.held(clip)], "audio": [InputClocks.held(audio)]})
    assert not REGISTRY.spec(TASK).constraints


@logic
def test_a_fault_of_one_item_leaves_the_others() -> None:
    """An injected content fault fails its item alone."""
    items = [_item(_video(10, "a"), _audio(0.4), "a"), _item(_video(10, "b"), _audio(0.4), "b")]
    results = worker.handle(
        worker.load({"stub": True, "device": "cpu"}), items, {**_params(fps="5"), FAULT_KEY: {"fail_items": ["a"]}}
    )
    assert "error" in results[0] and "outputs" in results[1]


@logic
def test_an_engine_that_does_not_start_is_an_infrastructure_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """An engine that fails to start (here: no model files offline) is a typed infrastructure fault naming the model."""
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    state = worker.State({"source": "hf", "id": "nobody/none", "identity": "0" * 40}, "bfloat16", frames.StubFrames())
    with pytest.raises(vllm_engine.EngineStartFailed, match="nobody/none") as raised:
        state.started(_params(fps="5")["backend_params"]["settings"])
    assert isinstance(raised.value, InfrastructureFault) and state.engine is None


@logic
@pytest.mark.parametrize(
    ("dtype", "quantization", "refusal"),
    [("bfloat16", None, None), ("float16", None, "built in float16"), ("bfloat16", "awq", "is quantized")],
)
def test_an_engine_is_started_in_the_declared_dtype_and_refused_in_another(
    dtype: str, quantization: str | None, refusal: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VLLM is given the declared dtype; an engine that settled on another, or on quantized weights, is shut down."""
    given: dict[str, Any] = {}
    stopped: list[bool] = []

    def start(**kwargs: Any) -> SimpleNamespace:  # noqa: ANN401 - vLLM's signature
        given.update(kwargs)
        settled = SimpleNamespace(dtype=f"torch.{dtype}", quantization=quantization)
        core = SimpleNamespace(shutdown=lambda: stopped.append(True))
        return SimpleNamespace(llm_engine=SimpleNamespace(model_config=settled, engine_core=core))

    vision = SimpleNamespace(vision_config=SimpleNamespace(temporal_patch_size=2))
    loaded = SimpleNamespace(
        feature_extractor=SimpleNamespace(sampling_rate=16000),
        thinker_config=vision,
        valid_processor_kwargs=None,
        video_processor=SimpleNamespace(patch_size=16, merge_size=2),
        tokenizer=SimpleNamespace(init_kwargs={}),
        _merge_kwargs=lambda *_, **__: {"videos_kwargs": {"size": {"shortest_edge": 131072}}},
    )
    auto = SimpleNamespace(from_pretrained=lambda name, revision: loaded)  # noqa: ARG005
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoProcessor=auto, AutoConfig=auto))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=start))
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    state = worker.State({"source": "hf", "id": "org/m", "identity": "0" * 40}, "bfloat16", frames.StubFrames())
    settings = _params(fps="5")["backend_params"]["settings"]
    if refusal is None:
        engine = state.started(settings)
        assert engine is state.engine and engine.video_limit == (131072, 32)
    else:
        with pytest.raises(PrecisionMismatch, match=refusal):
            state.started(settings)
    assert given["dtype"] == "bfloat16" and stopped == ([True] if refusal else [])


@logic
def test_the_engine_runs_without_the_multimodal_processor_cache() -> None:
    """The packaged engine sets `mm_processor_cache_gb` 0, and any other value is refused.

    A cached audio would reach the processor without its video.
    """
    assert vllm_backend.VllmParams().settings.mm_processor_cache_gb == 0
    settings = vllm_backend.VllmParams().settings.model_dump()
    none = {**settings, "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 1}}
    with pytest.raises(ValidationError, match="video"):
        vllm_backend.VllmParams.model_validate({"settings": none})
    with pytest.raises(ValidationError, match="mm_processor_cache_gb"):
        vllm_settings.EngineSettings.model_validate({**settings, "mm_processor_cache_gb": 4})


@logic
def test_the_contract_probe_asks_for_what_every_contract_item_holds() -> None:
    """The probe asks for a picture on screen and the instant it first appears, which every contract item shows.

    The point label comes first, where the model attends most: so asked, 63 of the 64 replies to the contract items
    in ORCD job 34610199 gave both the instant (0.0 s) and the picture; listed second, 11 of 64 gave the instant.
    """
    params = probe_request(REGISTRY.spec(TASK), next(iter(REGISTRY.backends(TASK))))
    assert [lab["name"] for lab in params["labels"]] == ["picture appears", "picture"]
    assert params["point_labels"] == ["picture appears"]
    [result] = worker.handle(worker.load({"stub": True, "device": "cpu"}), [_item(_video(10), _audio(0.4))], params)
    segments, points = _outputs(result)
    assert segments.start_ns.size and points.time_ns.size


@logic
def test_the_prompt_names_the_point_labels_as_instants_only_when_a_call_has_them() -> None:
    """With point labels, the template's `points` line follows the rules and names them; without, it is unchanged."""
    template = packaged_settings().prompt.model_dump()
    labels = [("square", "a red square is on screen"), ("beep", "a beep is heard")]
    plain = reply.prompt(template, "List them.", labels, 30 * NS)
    pointed = reply.prompt(template, "List them.", labels, 30 * NS, ["beep"])
    line = template["points"].format(points="beep", point="beep")
    assert pointed == f"{plain}\n\n{line}" and '"start_s": 0.4, "end_s": 0.4' in line


@logic
@pytest.mark.parametrize(("side", "refused"), [(16, True), (55, True), (56, False), (320, False)])
def test_a_frame_smaller_than_the_processor_reads_unscaled_is_refused(side: int, refused: bool) -> None:
    """A frame whose smaller side is below 56 px, which the pinned processor would upsample, is refused."""
    frames = numpy.zeros((2, side, 320, 3), dtype=numpy.uint8)
    if refused:
        with pytest.raises(UnsupportedInput, match="56 px"):
            worker.check_frame_size(frames)
    else:
        worker.check_frame_size(frames)


@logic
@pytest.mark.parametrize(
    ("width", "height", "counted"),
    [(16, 8, True), (24, 11, True), (16, 16, False)],
    ids=["below", "below-once-rounded", "at"],
)
def test_the_frames_the_processor_enlarges_are_counted_once(width: int, height: int, counted: bool) -> None:
    """Frames are counted when their sides, rounded to the processor's step, are below its area; halving adds none."""
    video = synth_video(scratch_directory() / f"upscaled-{width}-{height}.avi", frames=100, side=width, height=height)
    [result] = _run([_item(video, _audio(4.0))], fps="5", min_window_s=0.5)
    counts = result["notes"][0]["counts"]
    assert counts["refused"] > 0
    assert counts[worker.UPSCALED_FRAMES] == (20 if counted else 0)


@logic
def test_one_worker_holds_one_engine() -> None:
    """A request with other engine settings than the started engine's is refused."""
    state = worker.load({"stub": True, "device": "cpu"})
    params = _params(fps="5")
    worker.handle(state, [_item(_video(10), _audio(0.4))], params)
    other = {**params, "backend_params": {"settings": {**params["backend_params"]["settings"], "max_num_seqs": 2}}}
    with pytest.raises(ValueError, match="other settings"):
        worker.handle(state, [_item(_video(10), _audio(0.4))], other)


@logic
@pytest.mark.parametrize("backend", [{}, {"settings": {}, "extra": 1}])
def test_a_request_carries_the_engine_settings_alone(backend: dict[str, Any]) -> None:
    """Backend params without `settings`, or with another key, are refused before any engine starts."""
    state = worker.load({"stub": True, "device": "cpu"})
    with pytest.raises(ValueError, match="settings"):
        worker.handle(state, [_item(_video(10), _audio(0.4))], {**_params(fps="5"), "backend_params": backend})
    assert state.engine is None


@logic
def test_batch_invariant_vllm_omni() -> None:
    """Each item is answered alone: an item's outputs and notes are the same in a batch and on its own."""
    items = [_item(_video(n, f"v{n}"), _audio(n / AVI_FPS), f"v{n}") for n in (10, 15, 40)]
    together = _run(items, fps="5", min_window_s=0.5)
    alone = [_run([item], fps="5", min_window_s=0.5)[0] for item in items]
    for a, b in zip(together, alone, strict=True):
        assert json.dumps(a["notes"]) == json.dumps(b["notes"])
        assert _outputs(a)[0] == _outputs(b)[0] and _outputs(a)[1] == _outputs(b)[1]


@logic
def test_localized_events_within_a_frame_match_under_close() -> None:
    """Two results one model grid step apart agree under the run config's comparison; two steps apart do not."""
    step = 400_000_000

    def events(t: int) -> dict[str, Any]:
        found = Events(
            time_ns=numpy.array([t], dtype=numpy.int64),
            label=numpy.array(["tone"]),
            value=None,
            clock_id="c",
            time_step_ns=step,
        )
        return {"points": wire_form(found)}

    thresholds = RunConfig().thresholds
    assert compare(events(NS), events(NS + step), thresholds).agree
    assert not compare(events(NS), events(NS + 2 * step + 1), thresholds).agree


# Declarations


@logic
def test_the_backend_is_the_pinned_model_in_its_own_env_reading_clips() -> None:
    """Backend `vllm` runs the catalogue's Qwen3-Omni, pinned by commit with its license, on cuda, reading clips."""
    [spec] = [b for b in REGISTRY.backends(TASK) if b.name == "vllm"]
    assert (spec.name, spec.stack, spec.env.kind, spec.env.name, spec.devices) == (
        "vllm",
        "vllm",
        "isolated",
        "vllm-video",
        ("cuda",),
    )
    assert spec.reads_clips and spec.batch_invariant
    entry = CATALOGUE.entry(worker.QWEN3_OMNI)
    assert len(entry.revision) == 40 and entry.default_for == (TASK,)
    assert entry.license is not None and entry.license.expression == "Apache-2.0"
    assert vllm_backend.VllmParams().settings.limit_mm_per_prompt.video == 1


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith((f"{TASK}::", f"{TASK}/vllm::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


MEMBERS = Path(__file__).parents[1] / "consolidation" / "members.yaml"
