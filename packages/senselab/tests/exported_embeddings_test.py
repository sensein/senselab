"""An export of a run holds no value of an embedding its tasks took or gave (ADR-007).

Each task with embeddings runs through its public call on its packaged worker, with the worker's stub model. The tasks
are read from the packaged registry, so a new one is covered by being declared.
"""

import base64
import json
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from packaged_stub_fixture import held, hosting
from pydantic import BaseModel
from senselab._api.call import callable_names
from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec, kernel_types, list_item
from senselab_core.runtime.bep028 import export
from senselab_core.runtime.provenance import PROV_DIR
from senselab_core.testing.contracts import contract_items, probe_params
from senselab_core.testing.pools import served

import senselab as sl

pytestmark = pytest.mark.contract

VALUES = {
    "Embedding": ["vector"],
    "EmbeddingRows": ["vectors"],
    "LayerEmbeddings": ["states"],
    "ReducedEmbeddings": ["vectors"],
}
VALUES["Trials"] = ["first", "second"]
"""The fields that hold the numbers of each type with embeddings."""
ANY_EMBEDDINGS, NO_VECTORS = "Embedded", "EmbeddingGroups"
"""The protocol of the first two, and the type that names a space and holds no vector of it."""
MORE = {
    ("audio.embeddings", "transformers"): [{"layers": "all"}],
    ("text.embeddings", "transformers"): [{"pool": "none"}],
}
"""The params, beside the default ones, of a further call of a backend, which fills what the default ones do not."""
RUN = 4  # invariant: so many numbers of a vector in a row are not there by chance
PLACES = 3  # invariant: with as many decimals in one of them, `RUN` numbers alike are not there by chance
NUMBER = re.compile(rb"-?\d+\.(\d+)(?:[eE][-+]?\d+)?")
ENCODED = re.compile(rb"[A-Za-z0-9+/]{16,}")
SIZE = 8  # invariant: the components of each embedding given, which is more than `RUN`


def _holds(kind: str) -> bool:
    return (list_item(kind) or kind) in {*VALUES, ANY_EMBEDDINGS}


TASKS = [t for t in REGISTRY.tasks() if any(_holds(kind) for kind in (*t.inputs.values(), *t.outputs.values()))]


def _rows(value: object) -> list[numpy.ndarray]:
    """Return each embedding in `value`, a kernel value or a list of them, as a row of numbers."""
    if isinstance(value, list):
        return [row for member in value for row in _rows(member)]
    fields = VALUES.get(type(value).__name__, [])
    held = [numpy.atleast_2d(getattr(value, name)) for name in fields]
    return [row for array in held for row in array.reshape(-1, array.shape[-1]) if numpy.isfinite(row).all()]


def _unlike(value: Any, draw: numpy.random.Generator) -> Any:  # noqa: ANN401 - a kernel value or a list of them
    """Return `value` with embeddings of `SIZE` drawn numbers, which nothing else in a run has."""
    if isinstance(value, list):
        return [_unlike(member, draw) for member in value]
    fields = VALUES.get(type(value).__name__)
    if fields is None:
        return value
    drawn = {}
    for name in fields:
        old = getattr(value, name)
        new = draw.normal(size=(*old.shape[:-1], SIZE)).astype(numpy.float32)
        drawn[name] = numpy.where(numpy.isnan(old).all(axis=-1, keepdims=True), numpy.float32("nan"), new)
    assert isinstance(value, BaseModel)
    return type(value).model_validate({name: getattr(value, name) for name in type(value).model_fields} | drawn)


def _shown(data: bytes, rows: Sequence[numpy.ndarray]) -> bool:
    """Whether `data` holds `RUN` numbers in a row of one of `rows`: with 3 decimals or more in one, or as bytes."""
    numbers = [(float(m[0]), len(m[1])) for m in NUMBER.finditer(data)]
    blocks = [data, *(base64.b64decode(m[0][: len(m[0]) // 4 * 4]) for m in ENCODED.finditer(data))]
    for row in rows:
        for at in range(len(row) - RUN + 1):
            part = row[at : at + RUN]
            for kind in ("<f4", "<f8"):
                held = part.astype(kind).tobytes()
                if any(held in block for block in blocks) or held.hex().encode() in data:
                    return True
        for start in range(len(numbers) - RUN + 1):
            read = numbers[start : start + RUN]
            if max(count for _, count in read) >= PLACES and any(
                all(abs(n - float(v)) <= 0.51 * 10.0**-d + 1e-6 for (n, d), v in zip(read, row[at:], strict=False))
                for at in range(len(row) - RUN + 1)
            ):
                return True
    return False


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def _ran(
    task: TaskSpec, backend: BackendSpec, chosen: Mapping[str, object], root: Path
) -> tuple[list[Path], dict[str, list[numpy.ndarray]]]:
    """Call `task` directly on `backend` with the params `chosen`; return its run directories and rows by port."""
    draw = numpy.random.default_rng(1)
    [item] = contract_items(task, ("a",), backend)
    given = {port: _unlike(held(value), draw) for port, value in item["inputs"].items()}
    called: Any = operator.attrgetter(callable_names(task)[0])(sl)
    with (
        pytest.MonkeyPatch.context() as patch,
        hosting(task, backend),
        served(root / "pool", run_root=root / "runs") as (session, _),
        sl.use(pool=session, execution=session.profile),
    ):
        patch.setenv("SENSELAB_CACHE", str(root / "cache"))
        result = called.from_mapping(params=probe_params(task).model_dump() | dict(chosen))(**given)
        rows = {port: _rows(value) for port, value in (*given.items(), *result.outputs.items())}
    return sorted(p.parent for p in (root / "runs").rglob(PROV_DIR) if p.is_dir()), rows


def test_every_type_with_embeddings_is_known() -> None:
    """A type names the space of its embeddings; one that is new says here which of its fields hold numbers."""
    spaced = {name for name, kind in kernel_types().items() if "space" in getattr(kind, "model_fields", vars(kind))}
    assert TASKS and spaced == {*VALUES, ANY_EMBEDDINGS, NO_VECTORS}


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_an_export_holds_no_value_of_an_embedding(task: TaskSpec, tmp_path: Path) -> None:
    """In no file and no file name, whatever the backend; the same export is caught once a value is written into it.

    Every port with embeddings has some in at least one call.
    """
    filled = set()
    calls = [(b, more) for b in REGISTRY.backends(task.name) for more in ({}, *MORE.get((task.name, b.name), ()))]
    for number, (backend, chosen) in enumerate(calls):
        runs, by_port = _ran(task, backend, chosen, tmp_path / str(number))
        filled |= {port for port, held_rows in by_port.items() if held_rows}
        rows = [row for held_rows in by_port.values() for row in held_rows]
        assert runs and rows and all(len(row) >= RUN for row in rows), backend.name
        for run in runs:
            out = tmp_path / str(number) / "out" / run.name
            files = sorted(export(run, out))
            assert files and files == _files(out)
            for file in files:
                assert not _shown(file.read_bytes(), rows) and not _shown(file.name.encode(), rows), backend.name
            document = json.loads(files[0].read_bytes())
            document["planted"] = [round(float(v), 4) for v in rows[-1]]
            assert _shown(json.dumps(document).encode(), rows), backend.name
    assert filled == {port for port, kind in (*task.inputs.items(), *task.outputs.items()) if _holds(kind)}


@pytest.mark.parametrize(
    "written",
    [
        lambda row: json.dumps(row.tolist()),
        lambda row: json.dumps([round(v, 3) for v in row.astype(float).tolist()]),
        lambda row: ", ".join(f"{v:g}" for v in row),
        lambda row: ", ".join(f"{v:.4g}" for v in row),
        str,
        lambda row: base64.b64encode(row.tobytes()).decode(),
        lambda row: base64.b64encode(row.astype("<f8").tobytes()).decode(),
        lambda row: row.tobytes().hex(),
    ],
    ids=["in-full", "rounded", "general", "four-digits", "printed", "base64", "base64-of-doubles", "hex"],
)
def test_a_vector_is_found_however_it_is_written(written: Callable[[numpy.ndarray], str]) -> None:
    """Whole or in part, and not one of other numbers."""
    row, other = numpy.random.default_rng(2).normal(size=(2, SIZE)).astype(numpy.float32)
    text = f'{{"a": "{written(row)}"}}'.encode()
    assert _shown(text, [other, row]) and not _shown(text, [other])
    assert _shown(f'"{written(row[2:7])}"'.encode(), [row])
