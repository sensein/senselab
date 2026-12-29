"""Worker of backends `clairic` and `clairic-flash` of `text.pii_spans`: an extraction model asked for typed fields.

The model's repository holds the code that runs it, loaded from the snapshot at the pinned commit. Each category of the
profile is one field, a list of texts; every listed value is marked wherever the text has it. `load` takes the pinned
model in `init["model"]` (or `"stub": True`). `torch` loads when the model is built.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.text.tasks.pii_spans.engine import digit_runs, each_text, guidance_of, located

__all__ = ["MODEL_ID", "FLASH_MODEL_ID", "WORKER_MODULE", "Extractor", "State", "handle", "load"]

MODEL_ID = "Cloudflare/clairic"
FLASH_MODEL_ID = "Cloudflare/clairic-flash"
WORKER_MODULE = "senselab.text.tasks.pii_spans.clairic"
ENTRY = "clairic_model"
"""The module of the model's repository that loads and asks it."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
_JIT_CACHES = ("DG_JIT_CACHE_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE")


def require_nvcc() -> None:
    """Check that `nvcc` is found as the model's kernel libraries look for it: `CUDA_HOME`, `CUDA_PATH`, or `PATH`.

    Raises:
        ValueError: it is not.
    """
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not (Path(home, "bin", "nvcc").is_file() if home else shutil.which("nvcc")):
        raise ValueError(
            f"clairic compiles its kernels with nvcc when it starts, and none is at {home or 'PATH'}: "
            "set CUDA_HOME to a CUDA 13 toolkit"
        )


class Extractor:
    """The model and its typed extraction head, loaded by the code of its pinned repository."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the snapshot at the model's commit, import its loader from it and load the weights.

        The kernels the model's libraries compile, and Python's bytecode, go to a directory of this process, so nothing
        is written into the snapshot and nothing already compiled there is run. Attention is PyTorch's, so that the
        model's code fetches no compiled kernel from the hub.

        Raises:
            ValueError: no `nvcc` is found (`require_nvcc`).
            PrecisionMismatch: the model does not run in `dtype`.
        """
        require_nvcc()
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - loads when the model is built

        snapshot = snapshot_download(str(model["id"]), revision=str(model["identity"]))
        scratch = tempfile.mkdtemp(prefix="senselab-clairic-")
        sys.pycache_prefix = scratch
        for name in _JIT_CACHES:
            os.environ.setdefault(name, str(Path(scratch, name.lower())))
        os.environ["USE_HUB_KERNELS"] = "NO"
        # Last on the path: a file of the repository never stands for a module of Python or of an installed package.
        sys.path.append(snapshot)
        spec = importlib.util.spec_from_file_location(ENTRY, Path(snapshot, f"{ENTRY}.py"))
        if spec is None or spec.loader is None:
            raise ValueError(f"{model['id']} has no {ENTRY}.py")
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[ENTRY] = self.module
        spec.loader.exec_module(self.module)
        self.refusals = (importlib.import_module("clairic_runtime.errors").ClairRequestError,)
        self.model, self.processor = self.module.load_release_model(
            snapshot,
            device=device,
            dtype=dtype,
            attn_implementation={"text_config": "sdpa", "vision_config": "sdpa"},
        )
        check_module(self.model.backbone, dtype, str(model["id"]), quantized=False)

    def ask(self, text: str, fields: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the model's response for `fields` of `text`."""
        response: Mapping[str, Any] = self.module.systemone(
            self.model, self.processor, {"state": text, "fields": dict(fields)}
        )
        return response


class _StubExtractor:
    """The fake stack's model: lists every digit run of the text under `ID`."""

    refusals: tuple[type[Exception], ...] = ()

    def ask(self, text: str, fields: Mapping[str, Any]) -> Mapping[str, Any]:
        runs = digit_runs(text)
        answers = {
            name: {
                "value": runs if name == "ID" else [],
                "confidences": [0.5] * len(runs) if name == "ID" else [],
                "valid": True,
                "complete": True,
            }
            for name in fields
        }
        return {"answers": answers, "truncated": False}


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the extractor."""

    model: Any  # noqa: ANN401 - a _StubExtractor or an Extractor
    reads_forwards: bool = False
    """The worker reads no forward: the model's decoder refuses to run with a hook on a module."""


def _fields(profile: Mapping[str, Any], family: str | None) -> dict[str, Any]:
    """Return one list field per category, each with the instruction, the category and the family's guidance."""
    guidance = guidance_of(profile, family)
    return {
        category["name"]: {
            "type": "list",
            "items": "text",
            "instructions": " ".join(
                [
                    str(profile["instruction"]),
                    f"List only those of category {category['name']}: {category['description']}",
                    *guidance,
                ]
            ),
        }
        for category in profile["categories"]
    }


def _spans(response: Mapping[str, Any], text: str, categories: list[str]) -> list[tuple[int, int, str, float]]:
    """Return the spans the response's values mark in `text`.

    Text listed under more than one category is one span over all of it, with the category and score of the highest
    score, the first in the profile's order on a tie.

    Raises:
        ContentFault: the response is truncated, a field is not valid or not complete, its values have no confidence
            each, or a value does not occur in the text.
    """
    if response.get("truncated") is not False:
        cut = [n for n, a in response.get("answers", {}).items() if a.get("complete") is not True]
        raise ContentFault(f"the model's answer is truncated{f' (fields {cut})' if cut else ''}; give a shorter text")
    entries: list[tuple[str, str, Any]] = []
    for name in categories:
        answer = response["answers"][name]
        if answer.get("valid") is not True or answer.get("complete") is not True:
            raise ContentFault(
                f"field {name} is not a whole answer (valid {answer.get('valid')}, complete {answer.get('complete')})"
            )
        values, scores = answer.get("value"), answer.get("confidences")
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ContentFault(f"field {name} holds {values!r}, not a list of texts")
        if not isinstance(scores, list) or len(scores) != len(values):
            raise ContentFault(f"field {name} has {values!r} with no confidence for each")
        entries += [(value, name, score) for value, score in zip(values, scores)]
    kept: list[tuple[int, int, str, float]] = []
    for start, end, name, score in located(entries, text, categories):
        if not kept or start >= kept[-1][1]:
            kept.append((start, end, name, score))
            continue
        first, last, other, held = kept[-1]
        if score > held or (score == held and categories.index(name) < categories.index(other)):
            other, held = name, score
        kept[-1] = (first, max(last, end), other, held)
    return kept


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <text-spans@1.0 wire form>}}` per item, or its typed fault.

    A text with no word gives no spans, and the model is not asked.

    Raises:
        ValueError: on a backend param; these backends take none.
    """
    profile = params["profile"]
    names = [c["name"] for c in profile["categories"]]

    def spans_of(text: str) -> list[tuple[int, int, str, float]]:
        try:
            response = state.model.ask(text, _fields(profile, params.get("family")))
        except getattr(state.model, "refusals", ()) as exc:
            raise ContentFault(f"the model refused the text: {exc}") from exc
        return _spans(response, text, names)

    return each_text(items, params, spans_of)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `text.pii_spans`'s `transformers` worker reads it.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "clairic")
    if model is None:
        return State(_StubExtractor())
    return State(Extractor(model, str(init.get("device", "cpu")), str(init["dtype"])))
