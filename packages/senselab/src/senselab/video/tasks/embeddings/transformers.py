"""Worker of backend `transformers` of `video.embeddings`: one `embedding@1.0` wire form per `video@3.0` item.

The item is one clip: `frames_per_clip` frames, or one more, after resampling to `fps` (every `d`th frame, `fps`
dividing the frame rate exactly, as 1.x takes them), read from the item's span alone when it is a clip; the first
`frames_per_clip` are embedded. The vector is the mean over tokens of the model's output layer, in float32. An item
with fewer frames is `Absent` (`too-short`); one with more, or a `fps` that does not divide the rate, is
`UnsupportedInput`. `load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model and the stub
frame reader); `handle` answers one wire form, or one typed fault, per item. Each item is encoded alone. `torch` and
`transformers` load when the encoder is built; `av` when a container is first read.
"""

import hashlib
import inspect
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.float32 import exact_float32
from senselab.item_faults import init_model, per_item
from senselab.multimodal.frames import RATE_DENOMINATOR_MAX, TIME_GRID_NS, PyAvFrames, StubFrames, Timeline

WORKER_MODULE = "senselab.video.tasks.embeddings.transformers"
VJEPA2_VITL = "facebook/vjepa2-vitl-fpc64-256"
VJEPA2_VITG = "facebook/vjepa2-vitg-fpc64-256"
STUB_DIMENSION = 192
DIVISORS = 6  # invariant: how many divisors of the native rate a refusal lists, as examples
REPRODUCE_NS = 2 * TIME_GRID_NS  # invariant: a clip's times carry two roundings to the grid, of up to half a cell each
STUB_FRAMES_PER_CLIP = 4
TOO_SHORT: dict[str, Any] = {
    "format": "absent@1.0",
    "cause_class": "content",
    "cause": "too-short",
    "source": None,
}
"""The output of an item with fewer frames than a clip."""
_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})


class StubModel:
    """The fake stack's model: a vector derived from the clip's pixels, so different frames give different vectors."""

    frames_per_clip = STUB_FRAMES_PER_CLIP

    def embed(self, clip: numpy.ndarray) -> numpy.ndarray:
        """Return a finite `STUB_DIMENSION` vector seeded by the digest of `clip`."""
        seed = int.from_bytes(hashlib.sha256(clip.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).standard_normal(STUB_DIMENSION).astype(numpy.float32)


class Encoder:
    """A transformers video model and its processor on one device, embedding one clip at a time.

    `frames_per_clip` is the model's own, from its config (None when it states none).
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401 - a transformers object
        processor: Any,  # noqa: ANN401 - a transformers video processor
        device: str,
    ) -> None:
        """Put `model` on `device` in eval mode; a model with a predictor runs without it."""
        self.frames_per_clip: int | None = getattr(model.config, "frames_per_clip", None)
        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self._extra = (
            {"skip_predictor": True} if "skip_predictor" in inspect.signature(model.forward).parameters else {}
        )

    @classmethod
    def pinned(cls, model: dict[str, Any], device: str) -> "Encoder":
        """Return the encoder of the hub model `model` (`id`, `identity` a 40-hex commit) as float32 on `device`."""
        import torch  # noqa: PLC0415 - loads when the encoder is built
        from transformers import AutoModel, AutoVideoProcessor  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        processors: Any = AutoVideoProcessor  # untyped in some transformers releases
        return cls(
            AutoModel.from_pretrained(name, revision=commit, dtype=torch.float32),
            processors.from_pretrained(name, revision=commit),
            device,
        )

    def preprocess(self, clip: numpy.ndarray) -> Any:  # noqa: ANN401 - a torch tensor
        """Return the processor's `pixel_values_videos` `(1, T, C, H, W)` of `clip` `(T, H, W, 3)` uint8."""
        import torch  # noqa: PLC0415 - loads when the encoder is built

        frames = torch.from_numpy(numpy.ascontiguousarray(clip)).permute(0, 3, 1, 2)
        return self.processor(frames, return_tensors="pt")["pixel_values_videos"]

    def embed(self, clip: numpy.ndarray) -> numpy.ndarray:
        """Return the 1-D float32 mean over tokens of the output layer of `clip` `(T, H, W, 3)` uint8."""
        import torch  # noqa: PLC0415 - loads when the encoder is built

        pixels = self.preprocess(clip).to(self.device)
        with exact_float32(), torch.inference_mode():
            states = self.model(pixel_values_videos=pixels, **self._extra).last_hidden_state
            pooled = states.mean(dim=1, dtype=torch.float64).squeeze(0)
        return numpy.asarray(pooled.cpu().numpy(), dtype=numpy.float32)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model (a stub or an `Encoder`), the frame reader, and the space its vectors live in."""

    model: Any  # noqa: ANN401 - a StubModel or an Encoder
    frames: StubFrames | PyAvFrames
    space: str


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True` for the stub model and the stub frame reader; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "transformers")
    if model is None:
        return State(StubModel(), StubFrames(), "stub:transformers")
    encoder = Encoder.pinned(dict(model), str(init.get("device", "cpu")))
    return State(encoder, PyAvFrames(), f"{model['id']}@{model['identity']}")


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def mean_step(line: Timeline) -> float:
    """Return the mean spacing of the item's frames in ns (its median step for one frame): grid rounding spares it."""
    times = line.times_ns
    return float(times[-1] - times[0]) / (times.size - 1) if times.size > 1 else float(line.step_ns)


def reproduces(times: numpy.ndarray, rate: Fraction) -> bool:
    """Return whether frames at `rate` from the first one's time lie within `REPRODUCE_NS` of every frame time."""
    ideal = times[0] + numpy.arange(times.size) * (NS_PER_S / float(rate))
    return bool(numpy.abs(times - ideal).max() <= REPRODUCE_NS)


def is_standard(rate: Fraction) -> bool:
    """Return whether `rate` is a whole rate or a whole rate over `RATE_DENOMINATOR_MAX` (the broadcast family)."""
    return rate.denominator == 1 or (rate * RATE_DENOMINATOR_MAX) % 1000 == 0


def native_rate(line: Timeline) -> Fraction | None:
    """Return the item's frame rate as a ratio that reproduces every frame time, or None.

    The candidates are the stream's stated ratio and, from the mean spacing, the whole rate and the whole number of
    1000/1001 nearest it; only those that reproduce the times stay. A stated standard rate is kept. A stated rate that
    is no standard rate (a container deriving it from coarse timestamps) gives way to the standard rate that
    reproduces the times and lies nearest it, and is kept when none does. Without a stated rate, two standard rates
    that both reproduce cannot be told apart.
    """
    times = line.times_ns
    stated = line.declared_rate if line.declared_rate is not None and reproduces(times, line.declared_rate) else None
    if stated is not None and is_standard(stated):
        return stated
    measured = NS_PER_S / mean_step(line)
    near = {Fraction(round(measured)), Fraction(round(measured * 1.001) * 1000, RATE_DENOMINATOR_MAX)}
    standard = [r for r in near if r > 0 and times.size > 1 and reproduces(times, r)]
    if stated is not None:
        return min(standard, key=lambda r: abs(r - stated), default=stated)
    return standard[0] if len(standard) == 1 else None


def stride(line: Timeline, fps: Fraction) -> int | None:
    """Return the whole number `d` of frames between the instants of `fps`, or None when `fps` is no divisor.

    `fps` divides the item's rate (`native_rate`) when `fps * d` is that rate for a whole `d`, exactly. None when the
    rate cannot be recovered.
    """
    rate = native_rate(line)
    if rate is None:
        return None
    ratio = rate / fps
    return int(ratio) if ratio.denominator == 1 else None


def stride_or_refuse(line: Timeline, fps: Fraction) -> int:
    """Return `stride(line, fps)`.

    Raises:
        UnsupportedInput: when `fps` is no divisor of the item's frame rate, or the rate cannot be recovered.
    """
    found = stride(line, fps)
    if found is None:
        raise UnsupportedInput(refusal(line, fps))
    return found


def refusal(line: Timeline, fps: Fraction) -> str:
    """Return the refusal of a sampling rate that is no divisor of the item's frame rate, naming the rates that are."""
    rate = native_rate(line)
    if rate is None:
        measured = NS_PER_S / mean_step(line)
        return (
            f"{fps} fps cannot be taken: the item's frame rate is not a ratio its frame times tell, measured "
            f"{measured:.5g} fps; give no fps, or resample the video to a constant rate first"
        )
    rates = ", ".join(str(rate / d) for d in range(1, DIVISORS + 1))
    return (
        f"{fps} fps is no exact divisor of the item's frame rate, {rate} fps; give the native rate or one that divides "
        f"it exactly, as a fraction ({rates}, ...): a clip holds only its span's frames"
    )


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": <embedding@1.0 wire form or absent@1.0>}}` per item, or its typed fault.

    `params` holds the task's `fps`, `frames_per_clip`, `layers` and `pool`; the backend takes no other param.

    Raises:
        ValueError: on a backend param, or when neither the call nor the model gives `frames_per_clip`.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    count = params["frames_per_clip"] or state.model.frames_per_clip
    if count is None:
        raise ValueError("the model states no frames_per_clip; give the call's")
    fps = None if params["fps"] is None else Fraction(params["fps"])

    def embed(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        line = state.frames.timeline(video)
        step = 1 if fps is None else stride_or_refuse(line, fps)
        taken = numpy.arange(line.times_ns.size // step) * step
        if taken.size < count:
            return {"embedding": TOO_SHORT}
        if taken.size > count + 1:
            raise UnsupportedInput(
                f"the item holds {taken.size} frames, a clip is {count}: window it by the clip's length with "
                "`signal.windows`, cut the clips with `signal.crop`, then `map(video.embeddings)`"
            )
        vector = state.model.embed(state.frames.pixels(video, taken[:count]))
        return {"embedding": {"format": "embedding@1.0", "vector": vector, "space": state.space}}

    return per_item(items, injected(params), embed)
