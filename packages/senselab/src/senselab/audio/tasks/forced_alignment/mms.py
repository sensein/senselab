"""Worker of backend `mms` of `audio.align`: MMS-1B-All with a per-language adapter, CTC forced alignment of words.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds the base model at
once; `handle` loads the adapter of each item's language and answers one `transcript@3` wire form, or one typed fault,
per item, each item alone. `torch` and `transformers` load when the model is built.

The model, its adapters and its vocabulary are for non-commercial use (CC-BY-NC-4.0).
"""

import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.forced_alignment import ctc
from senselab.audio.tasks.forced_alignment.common import (
    Region,
    State,
    TooLong,
    Word,
    loaded,
    model_bytes,
    serve,
    shifted,
    window,
)
from senselab.audio.tasks.item_audio import mono_item_samples
from senselab.item_faults import in_seconds

WORKER_MODULE = "senselab.audio.tasks.forced_alignment.mms"
MODEL_ID = "facebook/mms-1b-all"
EXPECTED_RATE = 16_000
RECEPTIVE_FIELD_SAMPLES = 400
"""The samples one output frame reads, the feature encoder's receptive field: fewer give no frame."""
MIN_INPUT_NS = RECEPTIVE_FIELD_SAMPLES * NS_PER_S // EXPECTED_RATE
"""The shortest audio with a frame. Text needs a frame for each character, so a segment may need more."""
MAX_INPUT_SAMPLES = 60 * EXPECTED_RATE
"""The longest span of one segment: 60 s, where one pass peaks about 3.5 GB above the loaded weights."""
LANGUAGES = {
    "en": "eng",
    "fr": "fra",
    "de": "deu",
    "es": "spa",
    "it": "ita",
    "pt": "por",
    "nl": "nld",
    "uk": "ukr",
    "ar": "ara",
    "cs": "ces",
    "ru": "rus",
    "pl": "pol",
    "hu": "hun",
    "fi": "fin",
    "fa": "fas",
    "el": "ell",
    "tr": "tur",
    "da": "dan",
    "he": "heb",
    "vi": "vie",
    "ko": "kor",
    "ur": "urd-script_arabic",
    "te": "tel",
    "hi": "hin",
    "ca": "cat",
    "ml": "mal",
    "no": "nob",
    "nn": "nno",
}
"""The languages the backend takes, ISO 639-1 to the code of the adapter, which names the script when there are several;
the scripts it needs no romanisation for. `no` is Bokmål."""
ADAPTER_FILES = ("config.json", "model.safetensors", "preprocessor_config.json", "tokenizer_config.json", "vocab.json")
STUB_STEP_SAMPLES = 16


class StubModel:
    """The fake stack's model: over a small vocabulary, blank grows with each frame, so a text aligns early."""

    step_samples = STUB_STEP_SAMPLES
    blank = 0
    vocabulary = {"<pad>": 0, "|": 1, **{chr(97 + i): 2 + i for i in range(26)}, "'": 28}

    def use(self, adapter: str) -> None:
        """Select the adapter `adapter`; the stub has one vocabulary."""

    def emission(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `(frames, vocabulary)` log-probabilities for `samples`: blank grows, the rest is even."""
        frames = max(0, (samples.size - RECEPTIVE_FIELD_SAMPLES) // STUB_STEP_SAMPLES + 1)
        logits = numpy.zeros((frames, len(self.vocabulary)), dtype=numpy.float32)
        logits[:, self.blank] = numpy.arange(1, frames + 1) / max(1, frames)
        return ctc.log_softmax(logits)


class Library:
    """MMS-1B-All from a pinned snapshot on one device and in one dtype, with the adapter of one language loaded."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the base files at the model's commit and load the base model from that local snapshot."""
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC  # noqa: PLC0415 - as above

        self.name, self.commit = str(model["id"]), str(model["identity"])
        self.download = huggingface_hub.snapshot_download
        self.path = self.download(self.name, revision=self.commit, allow_patterns=list(ADAPTER_FILES))
        self.device = device
        self.model = Wav2Vec2ForCTC.from_pretrained(self.path, dtype=getattr(torch, dtype)).to(device).eval()  # type: ignore[arg-type]
        check_module(self.model, dtype, self.name)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.path)
        self.step_samples = math.prod(self.model.config.conv_stride)
        self.adapter: str | None = None
        self.vocabulary: dict[str, int] = {}
        self.blank = 0

    def use(self, adapter: str) -> None:
        """Load the adapter `adapter` (a value of `LANGUAGES`) and its vocabulary, from the pinned snapshot."""
        if adapter == self.adapter:
            return
        from transformers import Wav2Vec2CTCTokenizer  # noqa: PLC0415 - loads when the model is built

        self.path = self.download(
            self.name, revision=self.commit, allow_patterns=[*ADAPTER_FILES, f"adapter.{adapter}.safetensors"]
        )
        self.model.load_adapter(adapter)
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(self.path, target_lang=adapter)
        self.vocabulary = dict(tokenizer.get_vocab())
        self.blank = int(tokenizer.pad_token_id)
        self.adapter = adapter

    def emission(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return the log-softmax of the model's logits for `samples`, `(frames, vocabulary)` float32.

        The samples are scaled as the model's extractor does.
        """
        import torch  # noqa: PLC0415 - loads when the model is built

        inputs = self.extractor(samples, sampling_rate=EXPECTED_RATE, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(inputs["input_values"].to(self.device)).logits
            return torch.log_softmax(logits, dim=-1)[0].cpu().numpy()


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    return loaded(init, "mms", StubModel, Library)


def state_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    return model_bytes(state)


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    `params` holds the task's `language` (an ISO 639-1 code of `LANGUAGES`; none is the transcript's). A segment is
    placed in its own span, or in all the audio when it has none. Each whitespace-separated word is placed from the
    first frame of its first character the vocabulary holds to the last frame of its last; a word with none is left
    unplaced.

    Raises:
        ValueError: on a language outside `LANGUAGES` or an unknown backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"mms takes no backend params, got {sorted(params['backend_params'])}")
    given = params.get("language")
    if given is not None and given not in LANGUAGES:
        raise ValueError(f"mms takes language {sorted(LANGUAGES)}, got {given!r}")

    def place(samples: numpy.ndarray, region: Region, code: str) -> tuple[str, list[Word]]:
        state.model.use(LANGUAGES[code])
        return region.text, _place(state.model, samples, region)

    def read(item: dict[str, Any], faults: Any) -> tuple[numpy.ndarray, str]:  # noqa: ANN401 - the injected faults
        return mono_item_samples(item, faults, EXPECTED_RATE, "mms", MIN_INPUT_NS)

    step_ns = state.model.step_samples * NS_PER_S // EXPECTED_RATE
    faults = injected(params)
    return serve(items, faults, read, place, "mms", "aligner", EXPECTED_RATE, step_ns, given, LANGUAGES)


def _place(model: Any, samples: numpy.ndarray, region: Region) -> list[Word]:  # noqa: ANN401 - a StubModel or a Library
    length = region.end - region.start
    if length < RECEPTIVE_FIELD_SAMPLES:
        raise ContentFault(f"a segment span holds {length} samples, under the {RECEPTIVE_FIELD_SAMPLES} mms needs")
    if length > MAX_INPUT_SAMPLES:
        raise TooLong(
            f"mms places at most {in_seconds(MAX_INPUT_SAMPLES * NS_PER_S / EXPECTED_RATE)} of audio in a segment, "
            f"got {in_seconds(length * NS_PER_S / EXPECTED_RATE)}"
        )
    words, ranges, target = ctc.targets(region.text, model.vocabulary)
    if not target:
        raise ContentFault(
            "no character of a segment is in the vocabulary of the language's adapter; "
            "check the language of the transcript"
        )
    around = window(samples, region, padded=False)
    emission = model.emission(around.samples)
    needed = len(target) + sum(a == b for a, b in itertools.pairwise(target))
    if emission.shape[0] < needed:
        raise ContentFault(
            f"a segment of {len(target)} characters needs {needed} frames, one more between two equal characters, and "
            f"its span has {emission.shape[0]}"
        )
    tokens = ctc.align(emission, target, model.blank, model.vocabulary.get(ctc.WORD_DELIMITER))
    if tokens is None:
        raise ContentFault("the text of a segment cannot be aligned to its audio")
    placed = ctc.aligned_words(words, ranges, tokens, model.step_samples)
    return [shifted(_within(word, around.samples.size), around.origin) for word in placed]


def _within(word: Word, length: int) -> Word:
    if word.start is None or word.end is None:
        return word
    return Word(word.text, min(length, word.start), min(length, word.end), word.confidence)
