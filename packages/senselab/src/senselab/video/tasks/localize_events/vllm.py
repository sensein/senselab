"""Worker of backend `vllm` of `video.localize_events`: one `segments` and one `points` wire form per clip.

The item is a `video@3.0` clip (or a whole video) and its source recording's `audio@3.0` audio, or an absent one,
of which the worker takes the clip's span. Frames are taken every
`d`th, `fps` dividing the frame rate exactly (`frames.stride_or_refuse`), from the clip's span alone; the audio is
mono at the model's rate. The engine answers one window at a time, greedy, its reply constrained to the label set by
a JSON schema, then validated (`reply.parse`); a window it refuses as too long is halved down to `min_window_s`, and
one still refused makes both outputs `Absent` (`too-long`). The validation counts are the item's `validation` note.
`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub engine and the stub frame reader);
the engine starts at the first request, with the request's engine settings. `vllm`, `transformers` and `av` load
there.
"""

import collections
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S, frame_at

from senselab.item_faults import init_model, per_item, wire_audio
from senselab.multimodal.frames import PyAvFrames, StubFrames, Timeline, native_rate, stride_or_refuse
from senselab.signal.tasks.windowing import intervals_wire
from senselab.video.tasks.localize_events.reply import COUNT_KEYS, Row, parse, prompt, schema

WORKER_MODULE = "senselab.video.tasks.localize_events.vllm"
QWEN3_OMNI = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
AUDIO_FILLED = "audio_filled_samples"
"""The validation count of the zero samples that filled audio ending before the clip, within the tolerance."""
BACKEND = "vllm"
STUB_TEMPORAL_PATCH = 2
STUB_AUDIO_RATE = 16_000
STUB_MAX_FRAMES = 8
"""The stub engine refuses a window holding more frames than this, as the real one refuses one too long."""
TOO_LONG: dict[str, Any] = {"format": "absent@1.0", "cause_class": "content", "cause": "too-long", "source": None}
"""Both outputs of an item whose shortest window is still refused."""
_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})


LENGTH_REFUSALS = (
    re.compile(
        r"The (?:encoder|decoder) prompt \(length \d+\) (?:is|plus the number of requested output tokens "
        r"\(at least 1\) is) longer than the maximum model length of \d+\."
    ),
    re.compile(
        r"The (?:encoder|decoder) prompt contains a\(n\) \w+ item with \d+ embedding tokens, which exceeds the "
        r"pre-allocated encoder cache size \d+\."
    ),
)
"""The refusals of the pinned vLLM (0.32, `v1/engine/input_processor.py`) of a request too long for the model's context
or one item too large for the encoder cache; no other validation error is a window too long."""


class Refused(Exception):  # noqa: N818 - the engine's answer, as its callers name it
    """The engine refused a window as too long for its context or its encoder cache."""


class EngineStartFailed(InfrastructureFault):
    """The engine did not start: its env, the device or the model files, never an item's content."""


class RequestRefused(ValueError):
    """The engine refused a request for another reason than its length: a fault of the request, never halved."""


def too_long(message: str) -> bool:
    """Return whether a vLLM validation error's `message` refuses a request as too long (`LENGTH_REFUSALS`)."""
    return any(pattern.match(message) for pattern in LENGTH_REFUSALS)


@dataclass(frozen=True)
class Window:
    """What the engine is asked about one window: the prompt, the label schema, frames at `fps`, mono audio."""

    prompt: str
    schema: dict[str, Any]
    frames: numpy.ndarray
    fps: Fraction
    audio: numpy.ndarray | None
    max_new_tokens: int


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


class StderrTee:
    """fd 2 through a pipe: every byte still reaches the original stderr, and the last `lines` lines are kept.

    vLLM's engine core runs in a child process that inherits fd 2, so its error at start is in the tail.
    """

    def __init__(self, lines: int = 200) -> None:
        """Keep the last `lines` lines once started."""
        self._kept: collections.deque[str] = collections.deque(maxlen=lines)
        self._lock = threading.Lock()
        self._marker = f"senselab-stderr-mark-{os.getpid()}-{id(self)}".encode()
        self._marked = threading.Event()
        self._saved = -1
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Point fd 2 at the pipe; a thread copies what arrives to the original stderr and keeps its lines."""
        read, write = os.pipe()
        self._saved = os.dup(2)
        os.dup2(write, 2)
        os.close(write)
        self._thread = threading.Thread(target=self._pump, args=(read,), daemon=True)
        self._thread.start()

    def _pump(self, read: int) -> None:
        partial = b""
        while chunk := os.read(read, 65536):
            *lines, partial = (partial + chunk).split(b"\n")
            if self._marker in lines:
                lines.remove(self._marker)
                self._marked.set()
            os.write(self._saved, b"".join(line + b"\n" for line in lines))
            with self._lock:
                self._kept.extend(line.decode(errors="replace") for line in lines)
        with self._lock:
            if partial:
                self._kept.append(partial.decode(errors="replace"))
        os.close(read)

    def stop(self) -> None:
        """Point fd 2 back at the original stderr and wait for the pipe's last writer to close it."""
        os.dup2(self._saved, 2)
        if self._thread is not None:
            self._thread.join()
        os.close(self._saved)

    def __enter__(self) -> "StderrTee":
        """Start the tee."""
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the tee."""
        self.stop()

    def tail(self) -> str:
        """Return the kept lines, oldest first."""
        with self._lock:
            return "\n".join(self._kept)

    def settled(self) -> str:
        """Return the tail once every byte written to fd 2 before the call is read: a marker line passes after them.

        The marker is neither kept nor written on.
        """
        self._marked.clear()
        os.write(2, self._marker + b"\n")
        self._marked.wait()
        return self.tail()


_TEE: StderrTee | None = None


def engine_stderr() -> StderrTee:
    """Return the worker's one stderr tee, started on first use and kept for the worker's life."""
    global _TEE  # noqa: PLW0603 - one tee per process, as fd 2 is one per process
    if _TEE is None:
        _TEE = StderrTee()
        _TEE.start()
    return _TEE


class StubEngine:
    """The fake stack's engine: refuses more than `STUB_MAX_FRAMES` frames; else one item per label over the window.

    The first label's item spans the window's first half, every other label's is its midpoint, so replies depend on
    the window and the labels only.
    """

    temporal_patch = STUB_TEMPORAL_PATCH
    audio_rate = STUB_AUDIO_RATE

    def answer(self, window: Window) -> str:
        """Return the reply to `window`.

        Raises:
            Refused: if the window holds more than `STUB_MAX_FRAMES` frames.
        """
        if window.frames.shape[0] > STUB_MAX_FRAMES:
            raise Refused(f"{window.frames.shape[0]} frames")
        length = round(float(window.frames.shape[0] / window.fps), 1)
        labels = window.schema["items"]["properties"]["label"]["enum"]
        items = [{"label": labels[0], "start_s": 0.0, "end_s": round(length / 2, 1)}]
        items += [{"label": name, "start_s": length / 2, "end_s": length / 2} for name in labels[1:]]
        return str(items).replace("'", '"')


class Engine:
    """vLLM's offline engine over the pinned model, one request at a time, greedy, its reply under a JSON schema."""

    def __init__(self, model: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
        """Start the engine of hub model `model` (`id`, `identity` a 40-hex commit) with the engine `settings`."""
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if settings["flashinfer_sampler"] else "0"
        from transformers import AutoConfig, AutoProcessor  # noqa: PLC0415 - loads with the engine
        from vllm import LLM  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        processors: Any = AutoProcessor  # untyped in some transformers releases
        self.processor = processors.from_pretrained(name, revision=commit)
        config = AutoConfig.from_pretrained(name, revision=commit)
        self.temporal_patch = int(config.thinker_config.vision_config.temporal_patch_size)
        self.audio_rate = int(self.processor.feature_extractor.sampling_rate)
        engine = {k: v for k, v in settings.items() if k != "flashinfer_sampler"}
        tee = engine_stderr()
        try:
            self.llm = LLM(model=name, revision=commit, tokenizer_revision=commit, seed=0, **engine)
        except Exception as error:
            raise EngineStartFailed(
                f"the engine of {name}@{commit} did not start: {type(error).__name__}: {error}\n"
                f"its stderr, last lines:\n{tee.settled()}"
            ) from error

    def answer(self, window: Window) -> str:
        """Return the engine's reply to `window`.

        Raises:
            Refused: if the engine refuses the request as too long for its context or encoder cache (`too_long`).
            RequestRefused: if it refuses the request for any other reason.
        """
        from vllm import SamplingParams  # noqa: PLC0415 - loads with the engine
        from vllm.exceptions import VLLMValidationError  # noqa: PLC0415 - as above
        from vllm.sampling_params import StructuredOutputsParams  # noqa: PLC0415 - as above

        sampling = SamplingParams(
            temperature=0,
            max_tokens=window.max_new_tokens,
            structured_outputs=StructuredOutputsParams(json=window.schema),
        )
        try:
            [out] = self.llm.generate(engine_request(self.processor, window, self.audio_rate), sampling, use_tqdm=False)
        except VLLMValidationError as error:
            if too_long(str(error)):
                raise Refused(str(error)) from error
            raise RequestRefused(
                f"the engine refused the request of a window of {window.frames.shape[0]} frames: {error}"
            ) from error
        return str(out.outputs[0].text)


@dataclass
class State:
    """A loaded backend: the model to start (None for the stub), the frame reader, and the engine once started."""

    model: Mapping[str, Any] | None
    frames: StubFrames | PyAvFrames
    engine: StubEngine | Engine | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    def started(self, settings: Mapping[str, Any]) -> StubEngine | Engine:
        """Return the engine, started with `settings` on the first call.

        Raises:
            ValueError: if `settings` differ from those it started with: a worker holds one engine.
            EngineStartFailed: if the engine does not start, with the model and the error that stopped it.
        """
        if self.engine is None:
            if self.model is None:
                self.engine = StubEngine()
            else:
                try:
                    self.engine = Engine(self.model, settings)
                except EngineStartFailed:
                    raise
                except Exception as error:
                    raise EngineStartFailed(
                        f"the engine of {self.model['id']}@{self.model['identity']} did not start: "
                        f"{type(error).__name__}: {error}"
                    ) from error
            self.settings = dict(settings)
        elif dict(settings) != self.settings:
            raise ValueError("this worker's engine started with other settings; a new worker starts the new engine")
        return self.engine


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True` for the stub engine and the stub frame reader; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    return State(None, StubFrames()) if model is None else State(dict(model), PyAvFrames())


def state_bytes(state: State) -> int:  # noqa: ARG001 - the engine holds its own device memory
    """Return 0: the engine's weights live in its own process, outside this worker's accounting."""
    return 0


def time_step_ns(temporal_patch: int, fps: Fraction, resolution_s: float) -> int:
    """Return the coarser of the model's temporal grid (`temporal_patch` frames at `fps`) and the reply's resolution."""
    return max(round(Fraction(temporal_patch) / fps * NS_PER_S), round(Fraction(str(resolution_s)) * NS_PER_S))


@dataclass
class _Item:
    """One item being answered: its frames, audio, the request's params, and the counts so far."""

    state: State
    engine: StubEngine | Engine
    video: Mapping[str, Any]
    line: Timeline
    taken: numpy.ndarray
    fps: Fraction
    audio: numpy.ndarray | None
    params: Mapping[str, Any]
    counts: dict[str, int]

    def ask(self, start_ns: int, end_ns: int) -> list[Row]:
        """Return the validated items of window `[start_ns, end_ns)` on the item's clock, halving a refused window.

        Raises:
            Refused: if a window no shorter than `min_window_s` twice over is still refused.
        """
        times = self.line.times_ns[self.taken]
        chosen = self.taken[(times >= start_ns) & (times < end_ns)]
        audio = None
        if self.audio is not None:
            rate = self.engine.audio_rate
            audio = self.audio[frame_at(start_ns, rate) : frame_at(end_ns, rate)]
        labels = [(lab["name"], lab["definition"]) for lab in self.params["labels"]]
        head = self.params["prompt"]["head" if audio is not None else "head_without_audio"]
        template = {"head": head, "rules": self.params["prompt"]["rules"]}
        window = Window(
            prompt(template, self.params["instruction"], labels, end_ns - start_ns),
            schema([name for name, _ in labels]),
            self.state.frames.pixels(self.video, chosen),
            self.fps,
            audio,
            int(self.params["max_new_tokens"]),
        )
        try:
            text = self.engine.answer(window)
        except Refused:
            half = (end_ns - start_ns) // 2
            if half < round(Fraction(str(self.params["min_window_s"])) * NS_PER_S):
                raise
            self.counts["refused"] += 1
            return self.ask(start_ns, start_ns + half) + self.ask(start_ns + half, end_ns)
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


def _fps(line: Timeline, given: str | None) -> tuple[int, Fraction]:
    """Return the frame stride and the rate frames are taken at: `given`, or the item's own rate when None."""
    if given is not None:
        fps = Fraction(given)
        return stride_or_refuse(line, fps), fps
    rate = native_rate(line)
    if rate is None:
        raise ContentFault("the item's frame rate is not a ratio its frame times tell; give fps")
    return 1, rate


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"segments": ..., "points": ...}, "notes": [<validation>]}` per item, or its fault.

    `params` holds the task's params and `backend_params` `{"settings": <engine settings>}`.

    Raises:
        ValueError: if the backend params are not exactly `settings`.
    """
    backend = dict(params.get("backend_params") or {})
    if set(backend) != {"settings"}:
        raise ValueError(f"the backend params are the engine's `settings` alone, got {sorted(backend)}")
    engine = state.started(backend["settings"])
    points = set(params["point_labels"])
    counted: dict[str, dict[str, int]] = {}

    def localize(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        line = state.frames.timeline(video)
        stride, fps = _fps(line, params["fps"])
        counts = counted[str(item["id"])] = dict.fromkeys((*COUNT_KEYS, AUDIO_FILLED), 0)
        audio, counts[AUDIO_FILLED] = clip_audio(
            item["inputs"]["audio"], engine.audio_rate, line, float(params["audio_tolerance_s"])
        )
        answered = _Item(
            state,
            engine,
            video,
            line,
            numpy.arange(0, line.times_ns.size, stride),
            fps,
            audio,
            params,
            counts,
        )
        try:
            rows = sorted(answered.ask(0, line.end_ns), key=lambda r: (r[1], r[2], r[0]))
        except Refused:
            return {"segments": TOO_LONG, "points": TOO_LONG}
        step = time_step_ns(engine.temporal_patch, fps, params["reply_resolution_s"])
        clock = video["anchor"]["clock_id"]
        spans = [r for r in rows if r[0] not in points]
        segments = intervals_wire([r[1] for r in spans], [r[2] for r in spans], [r[0] for r in spans], clock, step)
        segments["label"] = numpy.array([r[0] for r in spans], dtype=str)
        return {"segments": segments, "points": _events_wire([r for r in rows if r[0] in points], clock, step)}

    results = per_item(items, injected(params), localize)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result:
            result["notes"] = [validation(BACKEND, counted[str(item["id"])])]
    return results
