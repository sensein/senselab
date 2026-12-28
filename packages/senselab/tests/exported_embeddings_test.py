"""An export of a run holds no value of an embedding its tasks took or gave (ADR-007).

Each task with embeddings runs through its public call on its packaged worker, with the worker's stub model. The tasks
are read from the packaged registry, so a new one is covered by being declared.
"""

import base64
import json
import operator
import platform
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from pydantic import BaseModel
from senselab._api.call import callable_names
from senselab_core.kernel._base import thawed
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry, TaskSpec, list_item
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.bep028 import export
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.provenance import PROV_DIR
from senselab_core.testing.contracts import contract_items, probe_params
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

VALUES = {"Embedding": ["vector"], "EmbeddingRows": ["vectors"], "LayerEmbeddings": ["states"]}
VALUES["Trials"] = ["first", "second"]
"""The fields that hold the numbers of each type with embeddings."""
RUN = 4  # invariant: so many numbers of a vector in a row are not there by chance
PLACES = 3  # invariant: the fewest decimals at which `RUN` numbers alike are no chance
NUMBER = re.compile(rb"-?\d+\.(\d+)(?:[eE][-+]?\d+)?")
ENCODED = re.compile(rb"[A-Za-z0-9+/]{16,}")
SIZE = 8  # invariant: the components of each embedding given, which is more than `RUN`


def _holds(kind: str) -> bool:
    return any(name in VALUES for name in re.split(r"\W+", list_item(kind) or kind)) or "Embedded" in kind


TASKS = [t for t in REGISTRY.tasks() if any(_holds(kind) for kind in (*t.inputs.values(), *t.outputs.values()))]
CASES = [(t, b) for t in TASKS for b in REGISTRY.backends(t.name)]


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
    """Whether `data` holds `RUN` numbers in a row of one of `rows`: rounded to 3 decimals or finer, or as bytes."""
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
            places = max(count for _, count in read)  # a number that ends in zeros may be written without them
            near = 0.51 * 10.0**-places + 1e-6
            if places >= PLACES and any(
                all(abs(number - float(v)) <= near for (number, _), v in zip(read, row[at : at + RUN], strict=True))
                for at in range(len(row) - RUN + 1)
            ):
                return True
    return False


def _stubbed(task: TaskSpec, backend: BackendSpec) -> ModuleType:
    """Return `backend`'s worker on its stub model, taking the values that a pool in this process gives."""
    real = __import__(backend.worker, fromlist=["load"])
    module = ModuleType(f"stubbed_{task.name}_{backend.name}".replace(".", "_").replace("-", "_"))

    def load(init: dict[str, Any]) -> Any:  # noqa: ANN401, ARG001 - a worker's load
        return real.load(thawed(backend.load_stub))

    def handle(state: Any, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ANN401
        def wired(value: Any) -> object:  # noqa: ANN401 - a kernel value or a list of them
            return [wired(v) for v in value] if isinstance(value, list) else wire_form(value)

        return list(
            real.handle(state, [{**i, "inputs": {p: wired(v) for p, v in i["inputs"].items()}} for i in items], params)
        )

    vars(module).update(load=load, handle=handle)
    return module


@pytest.fixture
def ran(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Path], list[numpy.ndarray]]:
    """The run directories of a direct call of the task on the backend, and each embedding it took or gave."""
    task, backend = request.param
    module, registry = _stubbed(task, backend), Registry()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry.add_task(task)
    registry.add_backend(
        BackendSpec(
            task=task.name,
            name="stubbed",
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker=module.__name__,
            load_stub={},
            params=backend.params,
            reads_clips=backend.reads_clips,
        )
    )
    env = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    empty = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    draw = numpy.random.default_rng(1)
    [item] = contract_items(task, ("a",))

    def held(value: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
        return [held(v) for v in value] if isinstance(value, list) else from_wire_form(value)

    given = {port: _unlike(held(value), draw) for port, value in item["inputs"].items()}
    called: Any = operator.attrgetter(callable_names(task)[0])(sl)
    previous = use_packaged(Packaged(empty, lambda *_: env, registry, mit_lock_records))
    try:
        with (
            served(tmp_path / "pool", run_root=tmp_path / "runs") as (session, _),
            sl.use(pool=session, execution=session.profile),
        ):
            result = called.from_mapping(params=probe_params(task).model_dump())(**given)
            outputs: Mapping[str, object] = result.outputs
    finally:
        use_packaged(previous)
    runs = sorted(p.parent for p in (tmp_path / "runs").rglob(PROV_DIR) if p.is_dir())
    return runs, [row for value in (*given.values(), *outputs.values()) for row in _rows(value)]


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("ran", CASES, indirect=True, ids=[f"{t.name}-{b.name}" for t, b in CASES])
def test_an_export_holds_no_value_of_an_embedding(ran: tuple[list[Path], list[numpy.ndarray]], tmp_path: Path) -> None:
    """In no file and no file name; the same export is caught once a value is written into it."""
    runs, rows = ran
    assert runs and rows and all(len(row) >= RUN for row in rows)
    for k, run in enumerate(runs):
        out = tmp_path / "out" / str(k)
        copies = export(run, out)
        files = _files(out)
        assert files == sorted(copies) and files
        for file in files:
            assert not _shown(file.read_bytes(), rows) and not _shown(file.name.encode(), rows)
        document = json.loads(files[0].read_bytes())
        document["planted"] = [round(float(v), 4) for v in rows[-1]]
        assert _shown(json.dumps(document).encode(), rows)


@pytest.mark.parametrize(
    "written",
    [
        lambda row: json.dumps(row.tolist()),
        lambda row: json.dumps([round(v, 3) for v in row.astype(float).tolist()]),
        str,
        lambda row: base64.b64encode(row.tobytes()).decode(),
        lambda row: base64.b64encode(row.astype("<f8").tobytes()).decode(),
        lambda row: row.tobytes().hex(),
    ],
    ids=["in-full", "rounded", "printed", "base64", "base64-of-doubles", "hex"],
)
def test_a_vector_is_found_however_it_is_written(written: Callable[[numpy.ndarray], str]) -> None:
    """Whole or in part, and not one of other numbers."""
    row, other = numpy.random.default_rng(2).normal(size=(2, SIZE)).astype(numpy.float32)
    text = f'{{"a": "{written(row)}"}}'.encode()
    assert _shown(text, [other, row]) and not _shown(text, [other])
    assert _shown(f'"{written(row[2:7])}"'.encode(), [row])
