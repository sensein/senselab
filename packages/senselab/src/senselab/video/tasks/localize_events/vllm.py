"""Worker of backend `vllm` of `video.localize_events`: one `segments` and one `points` wire form per clip.

The item is a `video@3.0` clip (or a whole video) and its source recording's `audio@3.0` audio, or an absent one, of
which the worker takes the clip's span. Frames are taken at `fps` (`frames.at_rate`) from the clip's span alone, and an
instant no frame falls in is sent the frame on screen then (`fill`); the audio is mono at the model's rate. The engine
answers one window at a time, greedy, its reply constrained to the label set by a JSON schema, then validated
(`reply.parse`); a window it refuses as too long is halved, at an instant, down to `min_window_s`, and one still
refused makes both outputs `Absent` (`too-long`). The validation counts are the item's `validation` note. `load` takes
the pinned model in `init["model"]` (or `"stub": True` for the stub engine and the stub frame reader); the engine
starts at the first request, with the request's engine settings. `vllm`, `transformers` and `av` load there.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final, NamedTuple

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S, frame_at

from senselab.item_faults import absent, init_model, per_item, wire_audio
from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline, at_rate, native_rate
from senselab.multimodal.vllm_engine import EngineState, OfflineEngine, Refused, settings_of
from senselab.signal.tasks.windowing import intervals_wire
from senselab.video.tasks.localize_events.reply import COUNT_KEYS, Row, parse, prompt, schema

WORKER_MODULE = "senselab.video.tasks.localize_events.vllm"
QWEN3_OMNI = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
MIN_FRAME_PX: Final = 56  # invariant: the side of the pinned processor's min_pixels (3136 = 56 * 56)
"""The smallest frame side the model reads as given; a smaller frame the processor would upsample."""
EMPTY_OUTPUTS_ALLOWED: Final = 1  # invariant: derivation in config-derivations.md, under vllm_backend.py
"""How many contract items the model may leave a port empty on in the batch-invariance case."""
AUDIO_FILLED = "audio_filled_samples"
"""The validation count of the zero samples that filled audio ending before the clip, within the tolerance."""
AUDIO_ABSENT = "audio_absent"
"""The validation count that is 1 when the item had no audio (an `Absent` audio) and the video was sent alone."""
HELD_FRAMES = "held_frames"
"""The count of the instants sent the frame on screen because no frame falls in them; the note's spans of this name
say which."""
LATE_FRAMES = "late_frames"
"""The count of the instants whose frame may be one too late, by the rounding of the frame times (`Taken.late`); the
note's spans of this name run from each instant to its frame."""
PASSED_OVER = "passed_over"
"""The count of the instants that a frame reads just too early for, so that the next one is sent (`Taken.passed_over`);
the note's spans of this name run from each instant to its frame."""
FIRST_FRAME_GAP = "first_frame_gap"
"""The count that is 1 when the item's first frame is after its start; the note's span of this name runs from the
item's start to its first frame."""
UPSCALED_FRAMES = "upscaled_frames"
"""The count of the frames answered about that the processor enlarges, their area being below its limit for video."""
BACKEND = "vllm"
STUB_TEMPORAL_PATCH = 2
STUB_AUDIO_RATE = 16_000
STUB_MAX_FRAMES = 8
"""The stub engine refuses a window holding more frames than this, as the real one refuses one too long."""
OUTPUTS = ("segments", "points")
"""The output ports of the task."""
TOO_LONG = absent("too-long")
"""Both outputs of an item whose shortest window is still refused."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


@dataclass(frozen=True)
class Window:
    """What the engine is asked about one window: the prompt, the label schema, frames at `fps`, mono audio.

    `points` are the labels the prompt asks as instants.
    """

    prompt: str
    schema: dict[str, Any]
    frames: numpy.ndarray
    fps: Fraction
    audio: numpy.ndarray | None
    max_new_tokens: int
    points: frozenset[str]


class VideoLimit(NamedTuple):
    """The size below which a processor enlarges a video's frames: an area in pixels, and the step of a side.

    The processor rounds each side to a multiple of `step`, then compares the area with `px`.
    """

    px: int
    step: int

    def enlarges(self, height: int, width: int) -> bool:
        """Return whether a frame of `height` by `width` pixels is enlarged for its area."""
        return round(height / self.step) * round(width / self.step) * self.step**2 < self.px


def check_frame_size(frames: numpy.ndarray) -> None:
    """Refuse frames whose smaller side is below `MIN_FRAME_PX`, which the model's processor would upsample.

    Raises:
        UnsupportedInput: naming the size and the least side.
    """
    height, width = frames.shape[1:3]
    if min(height, width) < MIN_FRAME_PX:
        raise UnsupportedInput(
            f"frames of {width}x{height} px are below the {MIN_FRAME_PX} px side the model reads without upsampling; "
            "give a larger video"
        )


def video_limit(processor: Any) -> VideoLimit:  # noqa: ANN401 - a processor
    """Return the size below which `processor` enlarges a frame of a video.

    The area is the one a call merges from the processor's defaults; `video_processor.size` holds the limit of an image.
    """
    merged = processor._merge_kwargs(
        processor.valid_processor_kwargs, tokenizer_init_kwargs=processor.tokenizer.init_kwargs
    )
    reader = processor.video_processor
    return VideoLimit(int(merged["videos_kwargs"]["size"]["shortest_edge"]), reader.patch_size * reader.merge_size)


def engine_request(processor: Any, window: Window, audio_rate: int) -> dict[str, Any]:  # noqa: ANN401 - a processor
    """Return the engine's request of `window`: the chat prompt, the frames and the audio, and the processor's kwargs.

    The frames are one video at `window.fps` (a scalar); with audio, the audio is the video's own
    (`use_audio_in_video`), at `audio_rate`.
    """
    content: list[dict[str, Any]] = [{"type": "video"}, {"type": "text", "text": window.prompt}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
    )
    data: dict[str, Any] = {"video": window.frames}
    kwargs: dict[str, Any] = {"fps": float(window.fps)}
    if window.audio is not None:
        data["audio"] = (window.audio, audio_rate)
        kwargs["use_audio_in_video"] = True
    return {"prompt": text, "multi_modal_data": data, "mm_processor_kwargs": kwargs}


STUB_VIDEO_LIMIT = VideoLimit(px=256, step=8)


class StubEngine:
    """The fake stack's engine: refuses more than `STUB_MAX_FRAMES` frames; else one item per label over the window.

    The first label that is not a point label spans the window's first half, every other label's item is its
    midpoint, so replies depend on the window and the labels only.
    """

    temporal_patch = STUB_TEMPORAL_PATCH
    audio_rate = STUB_AUDIO_RATE
    video_limit = STUB_VIDEO_LIMIT

    def answer(self, window: Window) -> str:
        """Return the reply to `window`.

        Raises:
            Refused: if the window holds more than `STUB_MAX_FRAMES` frames.
        """
        if window.frames.shape[0] > STUB_MAX_FRAMES:
            raise Refused(f"{window.frames.shape[0]} frames")
        length = round(float(window.frames.shape[0] / window.fps), 1)
        labels = window.schema["items"]["properties"]["label"]["enum"]
        spans = [name for name in labels if name not in window.points][:1]
        items = [{"label": name, "start_s": 0.0, "end_s": round(length / 2, 1)} for name in spans]
        items += [{"label": name, "start_s": length / 2, "end_s": length / 2} for name in labels if name not in spans]
        return str(items).replace("'", '"')


class Engine(OfflineEngine):
    """vLLM's offline engine over the pinned Qwen3-Omni, its reply to a window under the window's schema."""

    def __init__(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> None:
        """Start the engine of hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` with the `settings`."""
        super().__init__(model, dtype, settings)
        from transformers import AutoConfig  # noqa: PLC0415 - loads with the engine

        config = AutoConfig.from_pretrained(str(model["id"]), revision=str(model["identity"]))
        self.temporal_patch = int(config.thinker_config.vision_config.temporal_patch_size)
        self.audio_rate = int(self.processor.feature_extractor.sampling_rate)
        self.video_limit = video_limit(self.processor)

    def answer(self, window: Window) -> str:
        """Return the engine's reply to `window`.

        Raises:
            Refused, RequestRefused: as `OfflineEngine.generate`.
        """
        check_frame_size(window.frames)
        request = engine_request(self.processor, window, self.audio_rate)
        what = f"a window of {window.frames.shape[0]} frames"
        return self.generate(request, window.schema, window.max_new_tokens, what).text


@dataclass
class State(EngineState["StubEngine | Engine"]):
    """A loaded backend: the model to start (None for the stub), its engine once started, and the frame reader."""

    frames: StubFrames | PyAvFrames

    def stub_engine(self) -> StubEngine:
        """Return the fake stack's engine."""
        return StubEngine()

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> Engine:
        """Return the started Qwen3-Omni engine."""
        return Engine(model, dtype, settings)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True` for the stub engine and the stub frame reader; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    return State(None, None, StubFrames()) if model is None else State(dict(model), str(init["dtype"]), PyAvFrames())


def state_bytes(state: State) -> int:  # noqa: ARG001 - the engine holds its own device memory
    """Return 0: the engine's weights live in its own process, outside this worker's accounting."""
    return 0


def time_step_ns(temporal_patch: int, fps: Fraction, resolution_s: float) -> int:
    """Return the coarser of the model's temporal grid (`temporal_patch` frames at `fps`) and the reply's resolution."""
    return max(round(Fraction(temporal_patch) / fps * NS_PER_S), round(Fraction(str(resolution_s)) * NS_PER_S))


class Shown(NamedTuple):
    """The frames sent for an item, one per instant of the rate from its first frame."""

    frames: numpy.ndarray
    """The index of the frame of each instant; an instant without one repeats the frame on screen."""
    times_ns: numpy.ndarray
    """The instant of each, in ns from the item's start."""
    counts: dict[str, int]
    """How many are repeated (`HELD_FRAMES`), may be a frame late (`LATE_FRAMES`) or had a frame `PASSED_OVER`."""
    spans_ns: dict[str, list[tuple[int, int]]]
    """Where: consecutive repeated ones from the first instant to the next that has a frame; each of the
    others from its instant to its frame."""


def fill(line: Timeline, fps: Fraction) -> Shown:
    """Return the frames of `line` sent at `fps`: those `at_rate` takes, and the frame on screen at every other instant.

    So the `k`th frame sent is `k / fps` after the first one, through a gap too. Instant 0 is the item's first frame:
    nothing is sent for the time before it. After the last frame it stays on screen while whole periods fit before the
    item's end, which a clip may have long after it; a whole video ends one frame step after it, and an item at a
    constant rate ends with its last frame.
    """
    taken = at_rate(line, fps)
    count = max(int(taken.instants[-1]) + 1, taken.whole)
    source = line.on_source()[0]
    period = NS_PER_S / fps
    after = numpy.array([round(k * period) for k in range(count + 1)], dtype=numpy.int64)
    frames = numpy.searchsorted(source, source[0] + after[:-1], side="right") - 1
    frames[taken.instants] = taken.frames
    held = numpy.ones(count, dtype=bool)
    held[taken.instants] = False
    edges = numpy.flatnonzero(numpy.diff(held, prepend=False, append=False)).reshape(-1, 2)
    spans = [(int(line.times_ns[0] + after[a]), int(line.times_ns[0] + after[b])) for a, b in edges]
    late, passed_over = (
        [(int(line.times_ns[0] + after[k]), int(line.times_ns[0] + source[frames[k]] - source[0])) for k in instants]
        for instants in (taken.late, taken.passed_over)
    )
    return Shown(
        numpy.maximum.accumulate(frames),
        line.times_ns[0] + after[:-1],
        {HELD_FRAMES: int(held.sum()), LATE_FRAMES: len(late), PASSED_OVER: len(passed_over)},
        {HELD_FRAMES: spans, LATE_FRAMES: late, PASSED_OVER: passed_over},
    )


@dataclass
class _Item:
    """One item being answered: its frames, audio, the request's params, and the counts so far."""

    state: State
    engine: StubEngine | Engine
    video: Mapping[str, Any]
    shown: Shown
    fps: Fraction
    audio: numpy.ndarray | None
    params: Mapping[str, Any]
    counts: dict[str, int]

    def ask(self, start_ns: int, end_ns: int) -> list[Row]:
        """Return the validated items of window `[start_ns, end_ns)` on the item's clock, halving a refused window.

        It is split at its instant nearest the middle, so each half's sound starts where its first frame is shown.

        Raises:
            Refused: if a refused window is shorter than twice `min_window_s` or holds one instant.
        """
        within = (self.shown.times_ns >= start_ns) & (self.shown.times_ns < end_ns)
        chosen, later = self.shown.frames[within], self.shown.times_ns[within][1:]
        audio = None
        if self.audio is not None:
            rate = self.engine.audio_rate
            audio = self.audio[frame_at(start_ns, rate) : frame_at(end_ns, rate)]
        labels = [(lab["name"], lab["definition"]) for lab in self.params["labels"]]
        head = self.params["prompt"]["head" if audio is not None else "head_without_audio"]
        template = {"head": head, "rules": self.params["prompt"]["rules"], "points": self.params["prompt"]["points"]}
        window = Window(
            prompt(template, self.params["instruction"], labels, end_ns - start_ns, self.params["point_labels"]),
            schema([name for name, _ in labels]),
            self.state.frames.pixels(self.video, chosen),
            self.fps,
            audio,
            int(self.params["max_new_tokens"]),
            frozenset(self.params["point_labels"]),
        )
        try:
            text = self.engine.answer(window)
        except Refused:
            half = (end_ns - start_ns) // 2
            if half < round(Fraction(str(self.params["min_window_s"])) * NS_PER_S) or not later.size:
                raise
            self.counts["refused"] += 1
            split = int(later[numpy.abs(later - (start_ns + half)).argmin()])
            return self.ask(start_ns, split) + self.ask(split, end_ns)
        if self.engine.video_limit.enlarges(*window.frames.shape[1:3]):
            self.counts[UPSCALED_FRAMES] += len(window.frames)
        rows, counts = parse(
            text,
            [name for name, _ in labels],
            end_ns - start_ns,
            self.params["point_labels"],
            bool(self.params["strict"]),
        )
        for name, n in counts.items():
            self.counts[name] += n
        return [(label, start + start_ns, end + start_ns) for label, start, end in rows]


def _events_wire(rows: list[Row], clock_id: str, step_ns: int) -> dict[str, Any]:
    return {
        "format": "events@2.0",
        "time_ns": numpy.array([start for _, start, _ in rows], dtype=numpy.int64),
        "label": numpy.array([label for label, _, _ in rows], dtype=str),
        "value": None,
        "clock_id": clock_id,
        "time_step_ns": step_ns,
    }


def clip_audio(
    value: Any,  # noqa: ANN401 - a wire form
    rate: int,
    line: Timeline,
    tolerance_s: float,
) -> tuple[numpy.ndarray | None, int]:
    """Return the mono samples of the recording's audio `value` over the clip's span and how many were zero-filled.

    The audio is the demux of the clip's source, its sample 0 at the source's zero; the span's samples are those from
    the first at or after its start to the first at or after its end (`signal.crop`'s rule). A whole video's span is
    its timeline (`Timeline.on_source`). Audio that ends at most `tolerance_s` before the span does is filled with
    zeros to the span's end. An absent audio is None, with nothing filled.

    Raises:
        ContentFault: the audio is not mono at `rate`, naming `signal.channels` and `signal.resample`, or it ends
            more than `tolerance_s` before the span does.
    """
    if isinstance(value, Mapping) and str(value.get("format", "")).startswith("absent@"):
        return None, 0
    samples, sampling_rate, _ = wire_audio(value)
    if samples.shape[0] != 1 or sampling_rate != rate:
        raise ContentFault(
            f"{BACKEND} takes mono {rate} Hz audio, got {samples.shape[0]} channels at {sampling_rate:g} Hz: mix it "
            f"to one channel with `signal.channels` and resample it with `signal.resample` first"
        )
    start, end = line.on_source()[1]
    first, stop = frame_at(start, rate), frame_at(end, rate)
    short = stop - max(samples.shape[1], first)
    if short > round(Fraction(str(tolerance_s)) * rate):
        raise ContentFault(
            f"the audio holds {samples.shape[1]} samples and the clip ends at sample {stop}, {short} samples later "
            f"than the {tolerance_s:g} s the audio may end early by"
        )
    taken = numpy.asarray(samples[0, first:stop], dtype=numpy.float32)
    filled = max(short, 0)
    return (numpy.concatenate([taken, numpy.zeros(filled, numpy.float32)]) if filled else taken), filled


def _fps(line: Timeline, given: str | None) -> Fraction:
    """Return the rate frames are taken at: `given`, or the item's own rate when None."""
    rate = native_rate(line) if given is None else Fraction(given)
    if rate is None:
        raise ContentFault("the item's frame rate is not a ratio its frame times tell; give fps")
    return rate


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"segments": ..., "points": ...}, "notes": [<validation>]}` per item, or its fault.

    `params` holds the task's params and `backend_params` `{"settings": <engine settings>}`.

    Raises:
        ValueError: if the backend params are not exactly `settings`.
    """
    engine = state.started(settings_of(params))
    points = set(params["point_labels"])
    counted: dict[str, dict[str, int]] = {}
    where: dict[str, dict[str, list[tuple[int, int]]]] = {}

    def localize(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        line = state.frames.timeline(video)
        fps = _fps(line, params["fps"])
        shown = fill(line, fps)
        counts = (
            dict.fromkeys((*COUNT_KEYS, AUDIO_FILLED, AUDIO_ABSENT, FIRST_FRAME_GAP, UPSCALED_FRAMES), 0) | shown.counts
        )
        counted[str(item["id"])], where[str(item["id"])] = counts, shown.spans_ns
        audio, counts[AUDIO_FILLED] = clip_audio(
            item["inputs"]["audio"], engine.audio_rate, line, float(params["audio_tolerance_s"])
        )
        counts[AUDIO_ABSENT] = int(audio is None)
        gap = int(line.times_ns[0])
        if gap > 0:
            counts[FIRST_FRAME_GAP] = 1
            where[str(item["id"])][FIRST_FRAME_GAP] = [(0, gap)]
        start = gap if Fraction(gap) * fps > NS_PER_S else 0
        answered = _Item(state, engine, video, shown, fps, audio, params, counts)
        try:
            rows = sorted(answered.ask(start, line.end_ns), key=lambda r: (r[1], r[2], r[0]))
        except Refused:
            return dict.fromkeys(OUTPUTS, TOO_LONG)
        step = time_step_ns(engine.temporal_patch, fps, params["reply_resolution_s"])
        clock = video["anchor"]["clock_id"]
        spans = [r for r in rows if r[0] not in points]
        segments = intervals_wire([r[1] for r in spans], [r[2] for r in spans], [r[0] for r in spans], clock, step)
        segments["label"] = numpy.array([r[0] for r in spans], dtype=str)
        return {"segments": segments, "points": _events_wire([r for r in rows if r[0] in points], clock, step)}

    results = per_item(items, injected(params), localize, OUTPUTS)
    for item, result in zip(items, results, strict=True):
        key = str(item["id"])
        if "outputs" in result and key in counted:
            result["notes"] = [validation(BACKEND, counted[key], where[key])]
    return results
