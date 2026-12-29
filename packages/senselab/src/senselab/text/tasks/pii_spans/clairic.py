"""Worker of backends `clairic` and `clairic-flash` of `text.pii_spans`: an extraction model asked for typed fields.

The model's repository holds the code that runs it, loaded from the snapshot at the pinned commit. Each category of the
profile is one field, a list of texts, asked as `max_items` + 1 queries that are all run and read; every listed value
is marked wherever the text has it. `load` takes the pinned model in `init["model"]` (or `"stub": True`). `torch` loads
when the model is built.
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

__all__ = [
    "MODEL_ID",
    "FLASH_MODEL_ID",
    "WORKER_MODULE",
    "Extractor",
    "State",
    "handle",
    "load",
    "read_every_query",
]

MODEL_ID = "Cloudflare/clairic"
FLASH_MODEL_ID = "Cloudflare/clairic-flash"
WORKER_MODULE = "senselab.text.tasks.pii_spans.clairic"
ENTRY = "clairic_model"
"""The module of the model's repository that loads and asks it."""
REVIEWED_COMMITS = {
    MODEL_ID: frozenset({"2c161be5cc71bacd6605b99a8c07547e58cfa434"}),
    FLASH_MODEL_ID: frozenset({"36ad68b999560f56b57ef16a22180f8cb83c6d77"}),
}
"""The commits of the model repositories whose code has been read, and whose functions `read_every_query` replaces."""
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


def read_every_query() -> dict[str, list[Any]]:
    """Make the model's loaded code run every query of a list, and return where each response's queries are written.

    The code skips the queries after a null, sizes a list by the rows of a table it sees in the text, and ends a list
    at its first null. The returned dict holds, per list field of the last request, the answer of every query in order.
    """
    runtime: dict[str, Any] = {
        name: importlib.import_module(f"clairic_runtime.{name}")
        for name in ("schema", "batch_completion", "table_rows", "source_rows")
    }
    runtime["batch_completion"]._ordinary_lists = lambda *args, **kwargs: {}
    runtime["table_rows"].prepare = lambda *args, **kwargs: {}
    runtime["source_rows"].list_bounds = lambda *args, **kwargs: {}
    schema = runtime["schema"]
    assemble = schema.assemble_list_predictions
    read: dict[str, list[Any]] = {}

    def assemble_and_keep(record: dict[str, Any], predictions: dict[str, Any]) -> Any:  # noqa: ANN401
        for name, spec in record["fields"].items():
            if spec.get("type") == "list":
                read[name] = [predictions.get(child) for child in schema.list_query_fields(record["fields"], name)]
        return assemble(record, predictions)

    schema.assemble_list_predictions = assemble_and_keep
    return read


class Extractor:
    """The model and its typed extraction head, loaded by the code of its pinned repository."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the snapshot at the model's commit, import its loader from it and load the weights.

        The kernels the model's libraries compile, and Python's bytecode, go to a directory of this process, so nothing
        is written into the snapshot and nothing already compiled there is run. Attention is PyTorch's, so that the
        model's code fetches no compiled kernel from the hub.

        Raises:
            ValueError: the commit is not one of `REVIEWED_COMMITS`, or no `nvcc` is found (`require_nvcc`).
            PrecisionMismatch: the model does not run in `dtype`.
        """
        if model["identity"] not in REVIEWED_COMMITS.get(str(model["id"]), ()):
            raise ValueError(
                f"the code of {model['id']} at {model['identity']} has not been reviewed: it may skip or cut queries "
                "unseen. Use a commit of REVIEWED_COMMITS, or read the new code and add its commit"
            )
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
        self.queries = read_every_query()
        self.refusals = (importlib.import_module("clairic_runtime.errors").ClairRequestError,)
        self.model, self.processor = self.module.load_release_model(
            snapshot,
            device=device,
            dtype=dtype,
            attn_implementation={"text_config": "sdpa", "vision_config": "sdpa"},
        )
        check_module(self.model.backbone, dtype, str(model["id"]), quantized=False)

    def ask(self, text: str, fields: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the response for `fields` of `text`: `truncated`, and per field the `items` its queries answered."""
        self.queries.clear()
        response = self.module.systemone(self.model, self.processor, {"state": text, "fields": dict(fields)})
        return {
            "truncated": response.get("truncated"),
            "answers": {name: {"items": self.queries.get(name, [])} for name in fields},
        }


def _padded(values: list[str], length: int) -> list[str | None]:
    return [*values, *[None] * (length - len(values))]


class _StubExtractor:
    """The fake stack's model: lists every digit run of the text under `ID`."""

    refusals: tuple[type[Exception], ...] = ()

    def ask(self, text: str, fields: Mapping[str, Any]) -> Mapping[str, Any]:
        runs = digit_runs(text)
        answers = {
            name: {
                "items": [
                    {"value": value, "confidence": 0.5, "valid": True, "complete": True}
                    for value in _padded(runs if name == "ID" else [], field["max_items"] + 1)
                ]
            }
            for name, field in fields.items()
        }
        return {"answers": answers, "truncated": False}


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the extractor."""

    model: Any  # noqa: ANN401 - a _StubExtractor or an Extractor
    reads_forwards: bool = False
    """The worker reads no forward: the model's decoder refuses to run with a hook on a module."""


def _fields(profile: Mapping[str, Any], family: str | None, max_items: int) -> dict[str, Any]:
    """Return one list field per category, each with the instruction, the category and the family's guidance."""
    guidance = guidance_of(profile, family)
    return {
        category["name"]: {
            "type": "list",
            "items": "text",
            "max_items": max_items,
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


def _values(name: str, answer: Mapping[str, Any], most: int) -> list[tuple[str, str, Any]]:
    """Return `(value, name, confidence)` of every query of field `name` that lists a value.

    Raises:
        ContentFault: the field does not have `most` + 1 answers, a query is cut off or has no valid
            answer or confidence, or the last query lists a value, so the list is full.
    """
    items = answer.get("items")
    if not isinstance(items, list) or len(items) != most + 1:
        count = len(items) if isinstance(items, list) else 0
        raise ContentFault(f"field {name} has {count} answers, not the {most + 1} asked")
    values: list[tuple[str, str, Any]] = []
    for place, item in enumerate(items, start=1):
        if not isinstance(item, Mapping) or item.get("complete") is not True:
            raise ContentFault(f"field {name}, item {place}: the model's answer is cut off; give a shorter text")
        if item.get("valid") is not True:
            why = item.get("failure_reason", "unreadable")
            raise ContentFault(f"field {name}, item {place}: the answer is no value of the text ({why})")
        value, score = item.get("value"), item.get("confidence")
        if value is None:
            continue
        if not isinstance(value, str):
            raise ContentFault(f"field {name}, item {place}: the value is not a text")
        if score is None:
            raise ContentFault(f"field {name}, item {place}: the value has no confidence")
        values.append((value, name, score))
    if items[-1].get("value") is not None:
        raise ContentFault(f"field {name} lists as many values as asked ({len(items) - 1}); raise max_items")
    return values


def _spans(
    response: Mapping[str, Any], text: str, categories: list[str], most: int
) -> list[tuple[int, int, str, float]]:
    """Return the spans the response's values mark in `text`, those listed after a null included.

    Text listed under more than one category is one span over all of it, with the category and score of the highest
    score, the first in the profile's order on a tie.

    Raises:
        ContentFault: a field is not read whole (`_values`), a value does not occur in the text, or the response says
            it is truncated.
    """
    answers = response.get("answers", {})
    entries = [entry for name in categories for entry in _values(name, answers.get(name, {}), most)]
    found = located(entries, text, categories)
    if response.get("truncated") is not False:
        raise ContentFault("the model says its answer is truncated")
    kept: list[tuple[int, int, str, float]] = []
    for start, end, name, score in found:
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

    `params["backend_params"]` holds `max_items`, the most values of one category asked of a text; a text is never
    asked for more values than it has characters other than spaces. A text with no word gives no spans, and the model
    is not asked.

    Raises:
        ValueError: the backend params are not `max_items` alone.
    """
    profile = params["profile"]
    names = [c["name"] for c in profile["categories"]]
    given = params.get("backend_params") or {}
    if set(given) != {"max_items"}:
        raise ValueError(f"backend params {sorted(given)} are not ['max_items']")

    def spans_of(text: str) -> list[tuple[int, int, str, float]]:
        try:
            most = min(int(given["max_items"]), sum(not c.isspace() for c in text))
            response = state.model.ask(text, _fields(profile, params.get("family"), most))
        except getattr(state.model, "refusals", ()) as exc:
            raise ContentFault(f"the model refused the text: {exc}") from exc
        return _spans(response, text, names, most)

    return each_text(items, {**params, "backend_params": {}}, spans_of)


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `text.pii_spans`'s `transformers` worker reads it.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "clairic")
    if model is None:
        return State(_StubExtractor())
    return State(Extractor(model, str(init.get("device", "cpu")), str(init["dtype"])))
