"""Worker of backend `glimmer` of `video.localize_events`: one `segments` and one `points` wire form per clip.

A clip is one question: its frames at `fps` as pictures, each after its own time in the recording, then the prompt.
The items of a request are queued, `queued_at_once` at a time, and answered together. A reply is read whole or not at
all (`read`): one that is cut off or not exactly what was asked for makes both outputs `Absent` (`invalid-reply`), and
a question refused as too long makes them `Absent` (`too-long`); a fault of the engine is that item's fault. The sound
is not used. The counts are the item's `validation` note. `load` takes the pinned model in `init["model"]` (or
`"stub": True`); the engine starts at the first request.
"""

import importlib.util
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import InfrastructureFault, UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.item_faults import absent, init_model, per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.multimodal.vllm_engine import (
    EngineStartFailed,
    EngineState,
    Generated,
    OfflineEngine,
    Refused,
    RequestRefused,
    too_long,
)
from senselab.signal.tasks.windowing import intervals_wire
from senselab.video.tasks.localize_events.reply import COUNT_KEYS, Row, _seconds, schema
from senselab.video.tasks.localize_events.vllm import (  # noqa: F401 - `state_bytes` is the worker's too
    OUTPUTS,
    TOO_LONG,
    _events_wire,
    _fps,
    fill,
    state_bytes,
    time_step_ns,
)

WORKER_MODULE = "senselab.video.tasks.localize_events.glimmer"
MUSE_GLIMMER = "meta-models/Muse-Glimmer-1.5-30B"
BACKEND = "glimmer"
AUDIO_UNUSED = "audio_unused"
"""The validation count that is 1 when the item had a sound, which the model is not given."""
CUT_OFF = "cut_off"
"""The validation count of a reply that did not end by itself, as at the token limit."""
CUT_SHORT: Final = ("length", "repetition")
"""The finish reasons of a reply that vLLM cut off."""
OUTSIDE = "outside"
"""The validation count of the items with a time outside the window."""
INVALID_REPLY = absent("invalid-reply")
PICTURE_ORDER = "use_ij_pos_encoding"
"""The setting of the model's config that says in which order a picture's positions are counted."""
EXAMPLE: Final = (Fraction(5, 28), Fraction(3, 7))  # invariant: 2.5 and 6 s of a 14 s window, the prompt's example
FIELDS: Final = frozenset({"label", "start_s", "end_s"})
"""What an item of a reply holds, and nothing else."""
_MESSAGE = re.compile(r"to=(\w+)\s*<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|\Z)", re.S)
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


@dataclass(frozen=True)
class Question:
    """What the model is asked about one clip.

    `content` is the message's parts, `pictures` the frames of its image parts, `window_ns` the clip on its recording's
    clock.
    """

    content: list[dict[str, str]]
    pictures: numpy.ndarray
    labels: tuple[str, ...]
    points: frozenset[str]
    window_ns: tuple[int, int]


def seconds(at_ns: int) -> str:
    """Return a time as the prompt writes it: seconds to the hundredth."""
    return f"{at_ns / NS_PER_S:.2f}"


def question(  # noqa: PLR0913 - the parts of a question
    pictures: numpy.ndarray,
    times_ns: Iterable[int],
    window_ns: tuple[int, int],
    fps: Fraction,
    params: Mapping[str, Any],
    template: Mapping[str, Any],
) -> Question:
    """Return the question of `pictures`, taken at `times_ns` in the recording, under the task's `params`."""
    (start, end), names = window_ns, tuple(label["name"] for label in params["labels"])
    points = [name for name in names if name in params["point_labels"]]
    example = [f"{float((start + share * (end - start)) / NS_PER_S):.1f}" for share in EXAMPLE]
    text = template["text"].format(
        win=f"{(end - start) / NS_PER_S:.1f}",
        a=seconds(start),
        b=seconds(end),
        n=len(pictures),
        fps=f"{float(fps):g}",
        instruction=params["instruction"],
        labels="\n".join(f"- {label['name']}: {label['definition']}" for label in params["labels"]),
        label=names[0],
        ex_a=example[0],
        ex_b=example[1],
    )
    if points:
        text += "\n" + template["points"].format(points=", ".join(points))
    shown = [part for at in times_ns for part in ({"type": "text", "text": f"{seconds(at)} s"}, {"type": "image"})]
    return Question([*shown, {"type": "text", "text": text}], pictures, names, frozenset(points), window_ns)


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a JSON object with a key given twice")
    return found


def _items(text: str) -> list[Any] | None:
    """Return the events of the one message to the user in `text`, None unless it is `{"events": [...]}` alone."""
    answers = [body for to, body in _MESSAGE.findall(text) if to == "user"]
    if len(answers) != 1:
        return None
    try:
        value = json.loads(answers[0], object_pairs_hook=_once)
    except (RecursionError, ValueError):
        return None
    events = value["events"] if isinstance(value, dict) and value.keys() == {"events"} else None
    return events if isinstance(events, list) else None


def _row(item: object, labels: Sequence[str], points: Iterable[str], window_ns: tuple[int, int]) -> Row | str:
    """Return a reply's `item` as `read` does, or the count of what is wrong with it."""
    if not isinstance(item, dict) or item.keys() != FIELDS:
        return "bad_item"
    start, end = (_seconds(v) if isinstance(v := item[k], int | float) else None for k in ("start_s", "end_s"))
    if start is None or end is None:
        return "bad_item"
    label = item["label"]
    if label not in labels:
        return "bad_label"
    first, last = (Fraction(seconds(edge)) for edge in window_ns)
    if start < first or end > last:
        return OUTSIDE
    begin, stop = window_ns
    a, b = (min(max(round(at * NS_PER_S), begin), stop) - begin for at in (start, end))
    if (a, start) != (b, end) if label in points else b <= a:
        return "bad_order"
    return str(label), a, b


def read(
    reply: Generated, labels: Sequence[str], points: Iterable[str], window_ns: tuple[int, int]
) -> tuple[list[Row] | None, dict[str, int]]:
    """Return the items of a `reply` in ns from the window's start, None for an invalid one, and what was counted.

    A valid reply ended by itself and says one thing to the user, after its reasoning: a JSON object that holds
    `events` alone, each with a `label` of `labels`, a `start_s` and an `end_s`. Times are numbers, in seconds of the
    recording; both are the same for a label in `points`, else the end is the later. One counts as in the window up to
    the edges as the prompt writes them, and is moved to the edge itself. Nothing is repaired or left out.

    Raises:
        InfrastructureFault: if the engine failed or gave the request up, which says nothing of the window.
    """
    counts = dict.fromkeys((*COUNT_KEYS, CUT_OFF, OUTSIDE), 0)
    if reply.finish_reason in CUT_SHORT:
        return None, {**counts, CUT_OFF: 1}
    if reply.finish_reason != "stop":
        raise InfrastructureFault(f"the engine ended a request with {reply.finish_reason!r}")
    items = _items(reply.text)
    if items is None:
        return None, {**counts, "unparsed": 1}
    rows = list[Row]()
    for item in items:
        found = _row(item, labels, points, window_ns)
        if isinstance(found, str):
            counts[found] += 1
        else:
            rows.append(found)
    counts["empty"] = int(not items)
    return (rows if len(rows) == len(items) else None), counts


def check_picture_order(root: Path) -> None:
    """Refuse the vLLM at `root` unless its code of the model reads `use_ij_pos_encoding`.

    Raises:
        EngineStartFailed: it does not, so it would swap height and width in every picture without an error.
    """
    files = [f for f in root.rglob("*.py") if "muse_glimmer" in f.relative_to(root).as_posix()]
    if not any(PICTURE_ORDER in f.read_text(encoding="utf-8") for f in files):
        raise EngineStartFailed(
            f"this vLLM does not read `{PICTURE_ORDER}`, so it would swap height and width in the pictures of "
            f"{MUSE_GLIMMER}; use the vLLM locked for backend `{BACKEND}`"
        )


class StubGlimmer:
    """The fake stack's engine: the first label that is no point label over the first half, the others at the middle."""

    def __init__(self) -> None:
        """Hold no reply."""
        self.held: dict[str, Generated] = {}

    def ask(self, question: Question, given: Mapping[str, Any]) -> str:  # noqa: ARG002 - the engine's interface
        """Queue `question` and return its name."""
        first, last = (Fraction(seconds(edge)) for edge in question.window_ns)
        middle = float(seconds(round((first + last) / 2 * NS_PER_S)))
        spans = [name for name in question.labels if name not in question.points][:1]
        items = [
            {"label": name, "start_s": float(first) if name in spans else middle, "end_s": middle}
            for name in question.labels
            if name in spans or name in question.points
        ]
        name = str(len(self.held))
        text = f" to=user<|message|>{json.dumps({'events': items})}<|eot|>"
        self.held[name] = Generated(text, "stop")
        return name

    def replies(self) -> dict[str, Generated]:
        """Return the reply to each question queued, by name."""
        held, self.held = self.held, {}
        return held


class GlimmerEngine(OfflineEngine):
    """vLLM's offline engine over the pinned Muse Glimmer, which answers the questions queued together."""

    def __init__(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> None:
        """Start the engine of hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` with the `settings`.

        Raises:
            EngineStartFailed: as `check_picture_order`.
        """
        found = importlib.util.find_spec("vllm")
        assert found is not None and found.origin is not None, "the backend's env locks vLLM"
        check_picture_order(Path(found.origin).parent)
        super().__init__(model, dtype, settings)
        from transformers import GenerationConfig  # noqa: PLC0415 - loads with the engine

        config = GenerationConfig.from_pretrained(str(model["id"]), revision=str(model["identity"]))
        ends = config.eos_token_id
        self.ends = ends if isinstance(ends, list) else [ends]
        self.asked: list[str] = []

    def ask(self, question: Question, given: Mapping[str, Any]) -> str:
        """Queue `question`, asked as `given` says (the `request` params), and return its name.

        Raises:
            Refused: if the engine refuses it as too long.
            RequestRefused: if it refuses it for any other reason.
        """
        from vllm import SamplingParams  # noqa: PLC0415 - loads with the engine
        from vllm.exceptions import VLLMValidationError  # noqa: PLC0415 - as above

        sampling = SamplingParams(
            temperature=given["temperature"],
            top_p=given["top_p"],
            top_k=given["top_k"],
            seed=given["seed"],
            max_tokens=given["max_reply_tokens"],
            stop_token_ids=self.ends,
            skip_special_tokens=False,
        )
        try:
            [name] = self.llm.enqueue(engine_request(self.processor, question, given), sampling, use_tqdm=False)
        except VLLMValidationError as error:
            refusal = Refused if too_long(str(error)) else RequestRefused
            raise refusal(f"a question of {len(question.pictures)} pictures: {error}") from error
        self.asked.append(str(name))
        return str(name)

    def replies(self) -> dict[str, Generated]:
        """Return the reply to each question queued, by name, once all are answered.

        vLLM gives a request's output another id than `enqueue` returned, and the outputs in the order of asking.

        Raises:
            InfrastructureFault: if there are not as many outputs as questions.
        """
        asked, self.asked = self.asked, []
        done = self.llm.wait_for_completion(use_tqdm=False)
        if len(done) != len(asked):
            raise InfrastructureFault(f"the engine answered {len(done)} of {len(asked)} requests")
        answers = [o.outputs[0] for o in done]
        return {n: Generated(str(a.text), a.finish_reason) for n, a in zip(asked, answers, strict=True)}


def chat(processor: Any, question: Question, given: Mapping[str, Any]) -> str:  # noqa: ANN401 - a processor
    """Return the prompt of `question`: one user message in the model's chat format.

    The model's template writes the JSON schema of the reply into it; the engine does not hold the reply to it.
    """
    events = {"events": schema(question.labels)}
    form = {"type": "object", "properties": events, "required": ["events"], "additionalProperties": False}
    text: str = processor.apply_chat_template(
        [{"role": "user", "content": question.content}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort=given["reasoning_effort"],
        current_date=given["current_date"],
        response_format={"type": "json_schema", "json_schema": {"name": "events", "schema": form}},
    )
    return text


def engine_request(processor: Any, question: Question, given: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ANN401 - a processor
    """Return the engine's request of `question`: its prompt and its pictures."""
    from PIL import Image  # noqa: PLC0415 - loads with the engine

    pictures = [Image.fromarray(p) for p in question.pictures]
    return {"prompt": chat(processor, question, given), "multi_modal_data": {"image": pictures}}


@dataclass
class State(EngineState["StubGlimmer | GlimmerEngine"]):
    """A loaded backend: the model to start (None for the stub), its engine once started, and the frame reader."""

    frames: StubFrames | PyAvFrames

    def stub_engine(self) -> StubGlimmer:
        """Return the fake stack's engine."""
        return StubGlimmer()

    def real_engine(self, model: Mapping[str, Any], dtype: str, settings: Mapping[str, Any]) -> GlimmerEngine:
        """Return the started Muse Glimmer engine."""
        return GlimmerEngine(model, dtype, settings)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: as `init_model`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    return State(None, None, StubFrames()) if model is None else State(dict(model), str(init["dtype"]), PyAvFrames())


@dataclass(frozen=True)
class _Asked:
    """An item's question once queued: its name (None when refused as too long), and what its outputs need."""

    name: str | None
    question: Question
    clock_id: str
    step_ns: int
    counts: dict[str, int]
    spans_ns: dict[str, list[tuple[int, int]]]


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"segments": ..., "points": ...}, "notes": [<validation>]}` per item, or its fault.

    `params` holds the task's params and `backend_params`, `{"request": ..., "settings": ...}`.
    """
    given, settings = (params["backend_params"][name] for name in ("request", "settings"))
    engine = state.started(settings)
    most = settings["limit_mm_per_prompt"]["image"]

    def ask(item: dict[str, Any]) -> Any:  # noqa: ANN401 - an `_Asked`, which `per_item` passes on
        video, audio = item["inputs"]["video"], item["inputs"]["audio"]
        line = state.frames.timeline(video)
        fps = _fps(line, params["fps"])
        shown = fill(line, fps)
        if shown.frames.size > most:
            raise UnsupportedInput(
                f"{shown.frames.size} pictures of one clip, more than the {most} of `limit_mm_per_prompt.image`: give "
                "shorter clips, a lower `fps` or a higher limit"
            )
        source, window = line.on_source()
        pictures = state.frames.pixels(video, shown.frames, given["long_side_px"])
        asked = question(pictures, source[shown.frames].tolist(), window, fps, params, given["prompt"])
        try:
            name = engine.ask(asked, given)
        except Refused:
            name = None
        sound = audio is not None and not str(audio["format"]).startswith("absent@")
        step = time_step_ns(1, fps, params["reply_resolution_s"])
        return _Asked(
            name, asked, video["anchor"]["clock_id"], step, {**shown.counts, AUDIO_UNUSED: int(sound)}, shown.spans_ns
        )

    def result(asked: _Asked, replies: Mapping[str, Generated]) -> dict[str, Any]:
        if asked.name is None:
            rows, counts, missing = None, {**dict.fromkeys(COUNT_KEYS, 0), "refused": 1}, TOO_LONG
        else:
            points, window = asked.question.points, asked.question.window_ns
            rows, counts = read(replies[asked.name], asked.question.labels, points, window)
            missing = INVALID_REPLY
        notes = [validation(BACKEND, counts | asked.counts, asked.spans_ns)]
        if rows is None:
            return {"outputs": dict.fromkeys(OUTPUTS, missing), "notes": notes}
        rows = sorted(rows, key=lambda r: (r[1], r[2], r[0]))
        spans = [r for r in rows if r[0] not in asked.question.points]
        labels = [name for name, _, _ in spans]
        segments = intervals_wire(
            [a for _, a, _ in spans], [b for _, _, b in spans], labels, asked.clock_id, asked.step_ns
        )
        segments["label"] = numpy.array(labels, dtype=str)
        instants = _events_wire([r for r in rows if r[0] in asked.question.points], asked.clock_id, asked.step_ns)
        return {"outputs": {"segments": segments, "points": instants}, "notes": notes}

    def answered(some: list[dict[str, Any]]) -> list[dict[str, Any]]:
        queued = per_item(some, injected(params), ask, OUTPUTS)
        replies = engine.replies()
        results = list[dict[str, Any]]()
        for q in queued:
            try:
                asked = q.get("outputs")
                results.append(result(asked, replies) if isinstance(asked, _Asked) else q)
            except InfrastructureFault as fault:
                results.append({"error": fault})
        return results

    size = given["queued_at_once"]
    return [done for at in range(0, len(items), size) for done in answered(items[at : at + size])]
