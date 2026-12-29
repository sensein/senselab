"""Worker of backend `qwen-aligner` of `audio.align`: Qwen3-ForcedAligner in the `qwen_asr` library.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds it at once; `handle`
answers one `transcript@3` wire form, or one typed fault, per item, each item alone. Imports are stdlib, numpy and
`senselab_worker`; `huggingface_hub`, `torch` and `qwen_asr` load when the model is built.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.forced_alignment.common import (
    INIT_KEYS,
    Region,
    State,
    TooLong,
    Word,
    loaded,
    samples_of,
    serve,
    shifted,
    window,
)
from senselab.item_faults import check_packaged, in_seconds, init_companion, mono_samples

WORKER_MODULE = "senselab.audio.tasks.forced_alignment.qwen_aligner"
MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
SPLITTER = "japanese_splitter"
"""The companion that splits Japanese text into words, which the `qwen_asr` library loads when it is imported."""
EXPECTED_RATE = 16_000
STEP_NS = 80_000_000
"""The time step of the aligner's spans, its `timestamp_segment_time` of 80 ms."""
MIN_INPUT_NS = 12_562_500
"""The shortest audio, 201 samples: the audio features reflect-pad 200 samples each side, so fewer fail."""
MAX_INPUT_SAMPLES = 180 * EXPECTED_RATE
"""The longest audio of one alignment: 180 s, the length the library hands the aligner at most."""
STUB_VOICED = 0.01
"""The amplitude above which the stub hears a frame as speech."""
STUB_FRAME = 320
"""The samples of the frames the stub hears, 20 ms."""
LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ko": "Korean",
    "ja": "Japanese",
}
"""The languages of the aligner with an ISO 639-1 code, by code; the library names them in English."""


class StubModel:
    """The fake stack's model: each word of the text placed in an even share of the audio's voiced part."""

    step_ns = STEP_NS

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:  # noqa: ARG002
        """Return the words of `text` spread evenly over the voiced part of `samples`, their times the model's own.

        The voiced part runs from the first 20 ms frame with a sample above `STUB_VOICED` to the end of the last, or is
        all the samples when no frame has one; there is no word for no word or no sample.
        """
        words = text.split()
        if not words or not samples.size:
            return []
        frames = [
            i for i in range(0, samples.size, STUB_FRAME) if numpy.abs(samples[i : i + STUB_FRAME]).max() > STUB_VOICED
        ]
        first, last = (frames[0], min(samples.size, frames[-1] + STUB_FRAME)) if frames else (0, samples.size)
        share = (last - first) / EXPECTED_RATE / len(words)
        return [
            (w, first / EXPECTED_RATE + i * share, first / EXPECTED_RATE + (i + 1) * share, True)
            for i, w in enumerate(words)
        ]


class Library:
    """Qwen3-ForcedAligner from a pinned snapshot, on one device and in one dtype."""

    def __init__(self, model: Mapping[str, Any], splitter: Mapping[str, str], device: str, dtype: str) -> None:
        """Download the model at its commit and load it from that local snapshot; the packaged `splitter` is checked."""
        check_packaged(splitter)
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above
        from qwen_asr import Qwen3ForcedAligner  # noqa: PLC0415 - as above

        path = huggingface_hub.snapshot_download(str(model["id"]), revision=str(model["identity"]))
        self.aligner = Qwen3ForcedAligner.from_pretrained(path, dtype=getattr(torch, dtype))
        self.aligner.model = self.aligner.model.to(device).eval()
        check_module(self.aligner.model, dtype, str(model["id"]))
        self.step_ns = round(self.aligner.timestamp_segment_time * 1_000_000)
        self._own: list[bool] = []
        self._repair = self.aligner.aligner_processor.fix_timestamp
        self.aligner.aligner_processor.fix_timestamp = self._repaired

    def _repaired(self, given: numpy.ndarray) -> list[int]:
        """Return the times the library makes of the model's `given` ones, and keep which it left as they were."""
        times: list[int] = self._repair(given)
        self._own = [a == b for a, b in zip(given.tolist(), times, strict=True)]
        return times

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:
        """Return `(word, start_s, end_s, own)` of the words the aligner places of `text` in `samples`.

        `own` is False where the library changed a time of the word, so that no time is before the one before it. A
        text without a letter or digit has no word, though the library gives it two times.
        """
        self._own = []
        [result] = self.aligner.align((samples, EXPECTED_RATE), text, language)
        if not len(result):
            return []
        return [
            (i.text, float(i.start_time), float(i.end_time), start and end)
            for i, start, end in zip(result, self._own[::2], self._own[1::2], strict=True)
        ]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
    """

    def build(model: Mapping[str, Any], device: str, dtype: str) -> Library:
        return Library(model, init_companion(init, SPLITTER, "qwen-aligner"), device, dtype)

    return loaded(init, "qwen-aligner", StubModel, build, INIT_KEYS | {"companions"})


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    `params` holds the task's `language` (an ISO 639-1 code of `LANGUAGES`; none is the transcript's). A segment is
    placed in its own span, or in all the audio when it has none; each of its words is the unit the aligner returns.

    Raises:
        ValueError: on a language outside `LANGUAGES` or an unknown backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"qwen-aligner takes no backend params, got {sorted(params['backend_params'])}")
    given = params.get("language")
    if given is not None and given not in LANGUAGES:
        raise ValueError(f"qwen-aligner takes language {sorted(LANGUAGES)}, got {given!r}")

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:
        return region.text, _place(state.model, samples, region, LANGUAGES[code])

    def read(item: dict[str, Any], faults: Any) -> tuple[numpy.ndarray, str]:  # noqa: ANN401 - the injected faults
        return mono_samples(item, faults, EXPECTED_RATE, "qwen-aligner", MIN_INPUT_NS)

    faults = injected(params)
    return serve(items, faults, read, place, "qwen-aligner", "aligner", EXPECTED_RATE, STEP_NS, given, LANGUAGES)


def _place(model: Any, samples: numpy.ndarray, region: Region, language: str) -> list[Word]:  # noqa: ANN401 - a model
    if not region.text.split():
        raise ContentFault("a segment has no word to place")
    length = region.end - region.start
    if length > MAX_INPUT_SAMPLES:
        raise TooLong(
            f"qwen-aligner places at most {in_seconds(MAX_INPUT_SAMPLES * NS_PER_S / EXPECTED_RATE)} of audio in a "
            f"segment, got {in_seconds(length * NS_PER_S / EXPECTED_RATE)}"
        )
    if length * NS_PER_S < MIN_INPUT_NS * EXPECTED_RATE:
        raise ContentFault(f"a segment span is under the {in_seconds(MIN_INPUT_NS)} qwen-aligner needs")
    around = window(samples, region, padded=False)
    found = model.align(around.samples, region.text, language)
    if not found:
        raise ContentFault("the aligner placed no word of a segment")
    size, whole = around.samples.size, around.samples.size / EXPECTED_RATE
    return [
        shifted(Word(text, _clamped(start, size), _clamped(end, size), own=own and end <= whole), around.origin)
        for text, start, end, own in found
    ]


def _clamped(seconds: float, length: int) -> int:
    return min(length, samples_of(round(seconds * NS_PER_S), EXPECTED_RATE))
