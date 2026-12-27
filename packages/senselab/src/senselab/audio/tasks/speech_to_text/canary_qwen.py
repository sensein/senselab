"""Worker of backend `canary-qwen` of `audio.speech_to_text`: NVIDIA Canary-Qwen 2.5B in NeMo, untimed text per item.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model) and builds it at once;
`handle` answers one untimed `transcript@3` wire form, or one typed fault, per item, each item alone. Imports are
stdlib, numpy and `senselab_worker`; `huggingface_hub`, `torch` and NeMo load when the model is built.
"""

import hashlib
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.speech_to_text.transcript_wire import doc, node
from senselab.item_faults import in_seconds, init_companion, init_model, max_new_tokens_params, mono_samples
from senselab.languages import assumed_english

WORKER_MODULE = "senselab.audio.tasks.speech_to_text.canary_qwen"
MODEL_ID = "nvidia/canary-qwen-2.5b"
TOKENIZER = "tokenizer"
"""The companion whose tokenizer and language-model config the checkpoint's own `config.json` names."""
TOKENIZER_FILES = ("merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
CHECKPOINT_FILES = ("config.json", "model.safetensors")
BACKBONE_DIR = "llm_backbone"
EXPECTED_RATE = 16_000
MAX_INPUT_SAMPLES = 40 * EXPECTED_RATE
"""The longest audio the model takes: 40 s, its training maximum."""
ENCODER_FRAME_NS = 80_000_000
"""The encoder's frame: `perception.encoder.subsampling_factor` 8 mel hops of `preprocessor.window_stride` 10 ms."""
MIN_INPUT_NS = ENCODER_FRAME_NS
"""The shortest audio, one encoder frame; the model runs on less but answers a word the audio does not hold."""
MAX_NEW_TOKENS = 512
PROMPT = "Transcribe the following:"
LANGUAGES = (None, "en")
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})


def decode_ids(ids: Sequence[int], eos_id: int, limit: int, to_text: Callable[[list[int]], str]) -> str:
    """Return the text of the generated `ids` up to the first `eos_id`, stripped.

    Raises:
        ContentFault: `limit` ids and no `eos_id`: the answer was cut off, so its text is not the transcript.
    """
    tokens = list(ids)
    if eos_id in tokens:
        return to_text(tokens[: tokens.index(eos_id)]).strip()
    if len(tokens) >= limit:
        raise ContentFault(f"the transcript was cut off at {limit} tokens; raise max_new_tokens or shorten the audio")
    return to_text(tokens).strip()


def stage(model: Mapping[str, Any], tokenizer: Mapping[str, str], target: Path, download: Callable[..., str]) -> Path:
    """Return `target`, the checkpoint at the model's commit with the pinned tokenizer and backbone config beside it.

    `download(repo, revision=, allow_patterns=)` returns the local snapshot of a hub repository at a commit. The
    checkpoint's `config.json` names the tokenizer's repository; laying its files in `target` and the backbone
    config in `BACKBONE_DIR` makes NeMo read them there, so no file is fetched by a ref.
    """
    checkpoint = Path(
        download(str(model["id"]), revision=str(model["identity"]), allow_patterns=list(CHECKPOINT_FILES))
    )
    pinned = Path(
        download(tokenizer["id"], revision=tokenizer["identity"], allow_patterns=[*TOKENIZER_FILES, "config.json"])
    )
    (target / BACKBONE_DIR).mkdir(parents=True, exist_ok=True)
    for name in CHECKPOINT_FILES:
        (target / name).symlink_to(checkpoint / name)
    for name in TOKENIZER_FILES:
        (target / name).symlink_to(pinned / name)
    (target / BACKBONE_DIR / "config.json").symlink_to(pinned / "config.json")
    return target


class StubModel:
    """The fake stack's model: a word derived from the samples."""

    def transcribe(self, samples: numpy.ndarray, max_new_tokens: int) -> str:  # noqa: ARG002
        """Return `w` and four hex digits of the samples' digest, nothing for empty audio."""
        if not samples.size:
            return ""
        return f"w{hashlib.sha256(samples.astype(numpy.float32).tobytes()).hexdigest()[:4]}"


class Model:
    """Canary-Qwen restored from a staged copy of the pinned commit onto one device."""

    def __init__(self, model: Mapping[str, Any], tokenizer: Mapping[str, str], device: str, dtype: str) -> None:
        """Stage the checkpoint and tokenizer at their pinned commits, close the hub, and load them from the stage."""
        import huggingface_hub  # noqa: PLC0415 - loads when the model is built
        import torch  # noqa: PLC0415 - as above
        from nemo.collections.speechlm2.models import SALM  # noqa: PLC0415 - as above

        self._staging = tempfile.TemporaryDirectory(prefix="senselab-canary-qwen-")
        path = stage(model, tokenizer, Path(self._staging.name), huggingface_hub.snapshot_download)
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        self.device = torch.device(device)
        self.model = SALM.from_pretrained(str(path)).to(self.device).eval()
        check_module(self.model, dtype, str(model["id"]))

    def transcribe(self, samples: numpy.ndarray, max_new_tokens: int) -> str:
        """Return the transcript text of `samples`, decoded greedily."""
        import torch  # noqa: PLC0415 - loads when the model is built

        prompt = [[{"role": "user", "content": f"{PROMPT} {self.model.audio_locator_tag}"}]]
        with torch.no_grad():
            ids = self.model.generate(
                prompts=prompt,
                audios=torch.from_numpy(samples)[None, :].to(self.device),
                audio_lens=torch.tensor([samples.size], device=self.device),
                max_new_tokens=max_new_tokens,
            )
        return decode_ids(
            ids[0].tolist(), self.model.tokenizer.eos_id, max_new_tokens, self.model.tokenizer.ids_to_text
        )


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the loaded one."""

    model: Any  # noqa: ANN401 - a StubModel or a Model


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), the companion `TOKENIZER`,
    `device` and `dtype`, or `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "canary-qwen")
    if model is None:
        return State(StubModel())
    return State(
        Model(model, init_companion(init, TOKENIZER, "canary-qwen"), str(init.get("device", "cpu")), str(init["dtype"]))
    )


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"transcript": <transcript@3 wire form>}}` per item, or its typed fault.

    `params` holds the task's `language` and `timestamps` and `backend_params` (`max_new_tokens`). The transcript is
    one untimed segment at every `timestamps` level: the model emits text only. It cannot detect a language: with none
    given the transcript names none, and a note says that English was assumed.

    Raises:
        ValueError: on an unknown backend param, a `max_new_tokens` under 1, or a language other than English.
    """
    tuning = _backend_params(params.get("backend_params", {}))
    if params.get("language") not in LANGUAGES:
        raise ValueError(f"canary-qwen takes English, got language {params['language']!r}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, _ = mono_samples(item, faults, EXPECTED_RATE, "canary-qwen", MIN_INPUT_NS)
            if samples.size > MAX_INPUT_SAMPLES:
                raise ContentFault(
                    f"canary-qwen takes at most {in_seconds(MAX_INPUT_SAMPLES * NS_PER_S / EXPECTED_RATE)} of audio, "
                    f"got {in_seconds(samples.size * NS_PER_S / EXPECTED_RATE)}; cut it first"
                )
            text = state.model.transcribe(samples, tuning["max_new_tokens"])
            notes = {} if params.get("language") else {"notes": [assumed_english("canary-qwen")]}
            results.append({"outputs": {"transcript": transcript(text, params.get("language"))}, **notes})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results


def transcript(text: str, language: str | None = None) -> dict[str, Any]:
    """Return the untimed `transcript@3` wire form of `text` in `language`: one segment, none for empty text."""
    return doc([node(text, None, None, [])] if text else [], extent=None, step_ns=None, language=language)


def _backend_params(given: Mapping[str, Any]) -> dict[str, Any]:
    return max_new_tokens_params(given, MAX_NEW_TOKENS)
