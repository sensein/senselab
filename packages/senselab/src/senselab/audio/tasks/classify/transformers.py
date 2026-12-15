"""Worker of backend `transformers` of `audio.classify`: a transformers audio classifier scoring each window.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`intervals@3.0` wire form per item, a row per window and a column per label, or one typed fault. Each window is
scored alone, so a window's scores do not depend on its neighbours or on the batch. `torch` and `transformers` load
when the classifier is built.
"""

import functools
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any, Final, Literal

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.signals import frame_at
from senselab_core.runtime.catalogue import Catalogue
from senselab_worker.fake import injected, without_fault
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab._api.declarations import ClassifyParams
from senselab.audio.tasks.classify.common import check_names, scores_wire
from senselab.audio.tasks.item_audio import mono_item_samples
from senselab.item_faults import init_model
from senselab.signal.tasks import series
from senselab.signal.tasks.windows import WindowsParams, windows_of

WORKER_MODULE = "senselab.audio.tasks.classify.transformers"
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
EMOTION_MODEL = "superb/wav2vec2-base-superb-er"
EXPECTED_RATE = 16_000
_INIT_KEYS = frozenset({"stub", "model", "device", "array_dir"})
FRAME_MS: Final = 25  # invariant: the kaldi fbank frame length of the AST feature extractor, fixed in its code
FRAME_SAMPLES = EXPECTED_RATE * FRAME_MS // 1000
"""One fbank frame of the AST extractor and the receptive field of the wav2vec2 feature encoder: 400 samples."""
MIN_INPUT_NS = FRAME_SAMPLES * NS_PER_S // EXPECTED_RATE
HEAD_PREFIXES = ("classifier.", "head.", "score.", "out_proj.", "projector.")
"""The weight names of a classification head; one the checkpoint did not fill leaves it random."""
Function = Literal["softmax", "sigmoid", "none"]
STUB_LABELS = 4


class TransformersParams(BackendParams):
    """Backend params of `transformers`: `function_to_apply`, the activation over the model's logits."""

    function_to_apply: Function = "softmax"


def apply_function(logits: numpy.ndarray, name: Function) -> numpy.ndarray:
    """Return the scores of `logits` under `name`: `softmax` over the labels, `sigmoid` each, or `none` as given."""
    scores: numpy.ndarray = logits
    if name == "softmax":
        shifted = numpy.exp(logits - logits.max())
        scores = shifted / shifted.sum()
    elif name == "sigmoid":
        scores = 1.0 / (1.0 + numpy.exp(-logits))
    return scores


def check_head(loading_info: Mapping[str, Any], who: str) -> None:
    """Check the checkpoint filled the classification head of `who`.

    Raises:
        ValueError: a head weight was missing from the checkpoint or of another shape, so the head is random.
    """
    missing = [k for k in loading_info.get("missing_keys", ()) if k.startswith(HEAD_PREFIXES)]
    names = (k[0] if isinstance(k, tuple) else k for k in loading_info.get("mismatched_keys", ()))
    wrong = [k for k in names if k.startswith(HEAD_PREFIXES)]
    if missing or wrong:
        raise ValueError(
            f"the checkpoint of {who} leaves its head random: missing {sorted(missing)}, shaped {sorted(wrong)}"
        )


@functools.cache
def _catalogue() -> Catalogue:
    return Catalogue.load(resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8"))


def catalogued_max_samples(model: str, revision: str) -> int | None:
    """Return the longest window in samples the catalogue declares for `model` at `revision`, None for none.

    Raises:
        ValueError: the limit is at another rate than `EXPECTED_RATE`.
    """
    catalogue = _catalogue()

    entry = next((e for e in catalogue.entries if (e.id, e.revision) == (model, revision)), None)
    if entry is None or entry.max_input is None:
        return None
    if entry.max_input.sampling_rate != EXPECTED_RATE:
        raise ValueError(
            f"{model} takes at most {entry.max_input.samples} samples at {entry.max_input.sampling_rate} Hz"
        )
    return entry.max_input.samples


class StubModel:
    """The fake stack's model: logits derived from the window's samples, so different audio scores differently."""

    names = tuple(f"stub_{i}" for i in range(STUB_LABELS))
    max_samples: int | None = None

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `STUB_LABELS` finite logits seeded by the digest of `samples`."""
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).standard_normal(STUB_LABELS).astype(numpy.float32)


class Classifier:
    """A transformers audio classifier and its feature extractor on one device, scoring one window at a time."""

    def __init__(  # noqa: PLR0913 - the model, its extractor, the device and the longest window
        self,
        model: Any,  # noqa: ANN401 - transformers objects
        extractor: Any,  # noqa: ANN401
        device: str,
        max_samples: int | None = None,
    ) -> None:
        """Put `model` on `device` in eval mode, name its labels by id and keep the longest window it takes.

        Raises:
            ValueError: when the extractor's rate is not `EXPECTED_RATE`, or two labels share a name.
        """
        if int(extractor.sampling_rate) != EXPECTED_RATE:
            raise ValueError(f"the feature extractor takes {extractor.sampling_rate} Hz, not {EXPECTED_RATE} Hz")
        id2label = model.config.id2label
        self.names = check_names([id2label[i] for i in sorted(id2label, key=int)], "the classifier")
        self.model = model.to(device).eval()
        self.extractor = extractor
        self.device = device
        self.max_samples = max_samples

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str) -> "Classifier":
        """Return the classifier of the hub model `model` (`id`, `identity` a 40-hex commit) as float32 on `device`.

        Raises:
            ValueError: the checkpoint leaves the head random (`check_head`), or as `__init__`.
        """
        import torch  # noqa: PLC0415 - loads when the classifier is built
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        loaded, info = AutoModelForAudioClassification.from_pretrained(
            name, revision=commit, dtype=torch.float32, output_loading_info=True
        )
        check_head(info, name)
        extractor = AutoFeatureExtractor.from_pretrained(name, revision=commit)  # type: ignore[no-untyped-call]
        return cls(loaded, extractor, device, catalogued_max_samples(name, commit))

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's float32 logits over the labels for one window of `samples`."""
        import torch  # noqa: PLC0415 - loads when the classifier is built

        inputs = self.extractor(samples, sampling_rate=EXPECTED_RATE, return_tensors="pt")
        with torch.inference_mode():
            out = self.model(**{key: value.to(self.device) for key, value in inputs.items()})
        return out.logits[0].float().cpu().numpy()  # type: ignore[no-any-return]


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a classifier."""

    model: Any  # noqa: ANN401 - a StubModel or a Classifier


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit) and `device`, or
    `"stub": True` for the stub model; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "transformers")
    if model is None:
        return State(StubModel())
    return State(Classifier.pinned(model, str(init.get("device", "cpu"))))


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))


def windows_of_item(frames: int, task: ClassifyParams, max_samples: int | None) -> tuple[list[int], list[int]]:
    """Return the start and end in ns of each window over `frames` samples.

    Given `win_length_s` the windows are its, with the hop half of it unless given. Without one, a model that takes at
    most `max_samples` gets tiling windows of that length, and a model with no limit one window over all.
    """
    if task.win_length_s is None:
        if max_samples is None:
            return [0], [series.ns_at(frames, EXPECTED_RATE)]
        return windows_of(frames, EXPECTED_RATE, WindowsParams(length_s=max_samples / EXPECTED_RATE))
    hop = task.win_length_s / 2 if task.hop_length_s is None else task.hop_length_s
    return windows_of(frames, EXPECTED_RATE, WindowsParams(length_s=task.win_length_s, hop_s=hop))


def _score(  # noqa: PLR0913 - the model, the audio and its clock, and the two sets of params
    model: Any,  # noqa: ANN401 - a StubModel or a Classifier
    samples: numpy.ndarray,
    clock_id: str,
    task: ClassifyParams,
    function: Function,
) -> dict[str, Any]:
    starts, ends = windows_of_item(samples.size, task, model.max_samples)
    rows = []
    for start, end in zip(starts, ends, strict=True):
        window = samples[frame_at(start, EXPECTED_RATE) : frame_at(end, EXPECTED_RATE)]
        if window.size < FRAME_SAMPLES:
            raise ContentFault(f"a window of {window.size} samples is shorter than the {FRAME_SAMPLES} the model needs")
        if model.max_samples is not None and window.size > model.max_samples:
            raise ContentFault(
                f"a window of {window.size} samples is longer than the {model.max_samples} the model takes; "
                "set win_length_s to cut the audio"
            )
        rows.append(apply_function(model.logits(window), function))
    return scores_wire(starts, ends, numpy.stack(rows), model.names, clock_id, series.step_ns(EXPECTED_RATE))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scores": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `win_length_s` and `hop_length_s` and `backend_params` (`function_to_apply`).

    Raises:
        ValueError: on an unknown or invalid param.
    """
    task = ClassifyParams.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    function = TransformersParams.model_validate(params.get("backend_params", {})).function_to_apply
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_item_samples(item, faults, EXPECTED_RATE, "transformers", MIN_INPUT_NS)
            results.append({"outputs": {"scores": _score(state.model, samples, clock_id, task, function)}})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
