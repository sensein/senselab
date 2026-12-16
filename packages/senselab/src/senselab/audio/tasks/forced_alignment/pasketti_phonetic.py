"""Worker of backend `pasketti-phonetic` of `audio.align`: IPA phones and word boundaries from a WavLM CTC model.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds it at once, in
float32 only; `handle` answers one `transcript@3.0` wire form, or one typed fault, per item, each item alone.
`torch` and `transformers` load when the model is built.

The model recognises phones: a segment's text is not read, only its span. Its output is a segment holding the IPA
words the model hears, each dividing into the phones it emits, on the model's frame grid.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.forced_alignment import ctc
from senselab.audio.tasks.forced_alignment.common import (
    DIAGNOSTICS_KEY,
    Region,
    State,
    TooLong,
    Word,
    loaded,
    model_bytes,
    serve,
)
from senselab.audio.tasks.item_audio import mono_item_samples

WORKER_MODULE = "senselab.audio.tasks.forced_alignment.pasketti_phonetic"
MODEL_ID = "drivendata/pasketti-phonetic"
EXPECTED_RATE = 16_000
RECEPTIVE_FIELD_SAMPLES = 400
"""The samples one output frame reads, the feature encoder's receptive field: fewer give no frame."""
MIN_INPUT_NS = RECEPTIVE_FIELD_SAMPLES * NS_PER_S // EXPECTED_RATE
MAX_INPUT_SAMPLES = 30 * EXPECTED_RATE
"""The longest span of one segment: 30 s, its training length."""
MARGIN_SAMPLES = EXPECTED_RATE // 2
"""The context decoded on each side of a segment: 0.5 s, whose frames are then discarded."""
NOISE_RMS = 1e-4
"""The rms of the noise that stands for context where the recording has none."""
NOISE_SEED = 0
"""The seed of that noise, so a segment is decoded the same every time."""
DTYPE = "float32"
"""The only precision the model runs in: its relative position bias gives NaNs in half precision."""
BLANK = "<blank>"
FILES = ("config.json", "model.safetensors", "preprocessor_config.json", "vocab.json")
STUB_STEP_SAMPLES = 320
STUB_SYMBOLS = (BLANK, ctc.WORD_DELIMITER, "a", "b", "c")


def step_samples(conv_stride: tuple[int, ...]) -> int:
    """Return the samples between two output frames: the product of the feature encoder's convolution strides."""
    return math.prod(conv_stride)


class StubModel:
    """The fake stack's model: logits derived from the samples, a symbol and a word boundary per few frames."""

    step_samples = STUB_STEP_SAMPLES
    symbols = STUB_SYMBOLS

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `(frames, symbols)` logits seeded by the digest of `samples`, each frame favouring one symbol."""
        frames = max(0, (samples.size - RECEPTIVE_FIELD_SAMPLES) // STUB_STEP_SAMPLES + 1)
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        favoured = numpy.random.default_rng(seed).integers(0, len(STUB_SYMBOLS), size=frames)
        logits = numpy.zeros((frames, len(STUB_SYMBOLS)), dtype=numpy.float32)
        logits[numpy.arange(frames), favoured] = 5.0
        return logits


class Library:
    """The pinned WavLM CTC model on one device in float32."""

    def __init__(self, model: Mapping[str, Any], device: str) -> None:
        """Download the model at its commit and load it from that local snapshot.

        Raises:
            ValueError: the loaded model is not float32.
        """
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above
        from transformers import Wav2Vec2FeatureExtractor, WavLMForCTC  # noqa: PLC0415 - as above

        path = Path(
            huggingface_hub.snapshot_download(
                str(model["id"]), revision=str(model["identity"]), allow_patterns=list(FILES)
            )
        )
        self.device = device
        self.model = WavLMForCTC.from_pretrained(path, dtype=torch.float32).to(device).eval()  # type: ignore[arg-type]
        check_float32(str(self.model.dtype))
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(path)
        self.step_samples = step_samples(tuple(self.model.config.conv_stride))
        by_symbol = json.loads((path / "vocab.json").read_text("utf-8"))
        self.symbols = tuple(
            next(s for s, i in by_symbol.items() if i == n) for n in range(self.model.config.vocab_size)
        )

    def logits(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the model's float32 logits `(frames, symbols)` for `samples`, normalised as its extractor does."""
        import torch  # noqa: PLC0415 - loads when the model is built

        inputs = self.extractor(samples, sampling_rate=EXPECTED_RATE, return_tensors="pt")
        with torch.inference_mode():
            return self.model(inputs["input_values"].to(self.device)).logits[0].float().cpu().numpy()  # type: ignore[no-any-return]


def check_float32(dtype: str) -> None:
    """Check `dtype`, as torch prints it, is float32.

    Raises:
        ValueError: it is another precision.
    """
    if dtype != f"torch.{DTYPE}":
        raise ValueError(f"pasketti-phonetic runs in {DTYPE} only, the model loaded as {dtype}")


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, both `stub` and `model`, or a model
            that does not load as float32.
    """
    return loaded(init, "pasketti-phonetic", StubModel, Library)


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    return model_bytes(state)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `language` (English or none) and `backend_params` (`dtype`, `float32` only). Each segment
    is recognised in its own span, or in all the audio when it has none, among up to `MARGIN_SAMPLES` of the real audio
    around it (noise where the recording ends), whose frames are discarded; a segment that holds no phone has no words,
    and a word that touches the segment's first or last frame has no span.

    Raises:
        ValueError: on a language other than English, a `dtype` other than `float32`, or an unknown backend param.
    """
    _check_params(params)

    def place(samples: numpy.ndarray, region: Region) -> tuple[str, list[Word]]:
        heard = _recognise(state.model, samples, region)
        return " ".join(w.text for w in heard), heard

    def read(item: dict[str, Any], faults: Any) -> tuple[numpy.ndarray, str]:  # noqa: ANN401 - the injected faults
        return mono_item_samples(item, faults, EXPECTED_RATE, "pasketti-phonetic", MIN_INPUT_NS)

    step_ns = state.model.step_samples * NS_PER_S // EXPECTED_RATE
    diagnostics = bool(params.get(DIAGNOSTICS_KEY))
    return serve(items, injected(params), read, place, EXPECTED_RATE, step_ns, diagnostics=diagnostics)


def _check_params(params: Mapping[str, Any]) -> None:
    if params.get("language") not in (None, "en"):
        raise ValueError(f"pasketti-phonetic takes English, got language {params['language']!r}")
    given = dict(params.get("backend_params") or {})
    unknown = sorted(set(given) - {"dtype"})
    if unknown:
        raise ValueError(f"unknown backend params {unknown}; known: ['dtype']")
    if given.get("dtype", DTYPE) != DTYPE:
        raise ValueError(f"pasketti-phonetic runs in {DTYPE} only, got dtype {given['dtype']!r}")


def context_window(samples: numpy.ndarray, region: Region) -> numpy.ndarray:
    """Return the samples of `region` with `MARGIN_SAMPLES` on each side: the real audio, then noise past its ends."""
    noise = numpy.random.default_rng(NOISE_SEED)
    real_before, real_after = min(MARGIN_SAMPLES, region.start), min(MARGIN_SAMPLES, samples.size - region.end)
    before = (NOISE_RMS * noise.standard_normal(MARGIN_SAMPLES - real_before)).astype(numpy.float32)
    after = (NOISE_RMS * noise.standard_normal(MARGIN_SAMPLES - real_after)).astype(numpy.float32)
    return numpy.concatenate([before, samples[region.start - real_before : region.end + real_after], after]).astype(
        numpy.float32
    )


def _recognise(model: Any, samples: numpy.ndarray, region: Region) -> list[Word]:  # noqa: ANN401 - a StubModel or a Library
    length = region.end - region.start
    if length < RECEPTIVE_FIELD_SAMPLES:
        raise ContentFault(
            f"a segment span holds {length} samples, under the {RECEPTIVE_FIELD_SAMPLES} pasketti-phonetic needs"
        )
    if length > MAX_INPUT_SAMPLES:
        raise TooLong(
            f"pasketti-phonetic takes at most {MAX_INPUT_SAMPLES * NS_PER_S // EXPECTED_RATE} ns of audio in a "
            f"segment, got {length * NS_PER_S // EXPECTED_RATE}"
        )
    logits = model.logits(context_window(samples, region))
    step, blank = model.step_samples, model.symbols.index(BLANK)
    starts = numpy.arange(logits.shape[0]) * step
    inside = (starts >= MARGIN_SAMPLES) & (starts < MARGIN_SAMPLES + length)
    logits = numpy.where(inside[:, None], logits, numpy.eye(logits.shape[1], dtype=logits.dtype)[blank] * 10.0)
    if not inside.any():
        return []
    first, last = int(inside.argmax()), int(inside.sum()) + int(inside.argmax())
    return [_scaled(w, step, first, last) for w in ctc.decode(logits, blank, model.symbols)]


def _scaled(word: Word, step: int, first: int, last: int) -> Word:
    """Return `word` in samples of the segment.

    A word whose frames touch `first` or `last`, the segment's edge frames in the window, has no span: the speech goes
    on beyond it.
    """
    assert word.start is not None and word.end is not None  # noqa: S101 - decoded words are placed
    edge = word.start <= first or word.end >= last
    return Word(
        word.text,
        None if edge else word.start * step - MARGIN_SAMPLES,
        None if edge else word.end * step - MARGIN_SAMPLES,
        None if word.confidence is None else min(1.0, word.confidence),
        tuple(_scaled(w, step, first, last) for w in word.children),
    )
