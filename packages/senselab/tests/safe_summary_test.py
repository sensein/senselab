"""`sl.safe_summary` of every kind of failure holds no name, text, file name or path of the data or of own code."""

import contextlib
import json
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from api_test import TOY_CATALOGUE, _this_interpreter, generator
from pydantic import BaseModel, TypeAdapter, ValidationError
from senselab._api import safe_summary as module
from senselab._api.safe_summary import SafeFault, SafeStep, SafeSummary
from senselab._api.shipped_code import shipped
from senselab_core.kernel.declare import REGISTRY as SHIPPED
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.warm import close_default_sessions
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

MARKS = ("zelda", "marrow", "quillfeather")
"""Made-up names, one of which is in every planted text."""
TEXT = "I am Zelda Marrow and live on Quillfeather Lane"
FOLDER, FILE = "Kin of Marrow", "zelda tape.wav"
MORE = {
    "host": "zelda-node.marrow.example",
    "model": "/srv/zelda/marrow-model",
    "language": "quillfeather",
    "label": "speaker marrow",
}
"""What else a message can state: a host, the folder of a local model, a language and a label."""
WORKER = """
import json, os, sys
from senselab_worker.faults import ContentFault, InfrastructureFault

class ZeldaFault(ContentFault): pass

def load(init):
    return {}

def zelda_step(how, text, path, **more):
    if how == "refused": raise ContentFault(f"cannot use {text!r} of {path} with {more}")
    if how == "own class": raise ZeldaFault(text)
    if how == "bug": raise KeyError(text)
    if how == "library": json.loads("{" + text)
    if how == "memory": raise MemoryError(f"no room for {path}")
    if how == "crash": os._exit(3)
    if how == "missing file": open(path)
    if how == "server": raise InfrastructureFault(f"lost at {text}")
    if how == "made class": raise type(text.replace(" ", "_"), (Exception,), {})(text)
    return {text: text} if how == "shape" else {"value": {"how": "bug", "text": text, "path": path}}

def handle(state, items, params):
    out = []
    for item in items:
        given = item["inputs"].get("zelda") or {"how": "ok", "text": "Zelda", "path": ""}
        print(given["text"], given["path"], file=sys.stderr, flush=True)
        try: out.append({"outputs": zelda_step(**given)})
        except Exception as exc: out.append({"error": exc})
    return out
"""
OF_ITEMS = ("ok", "refused", "own class", "bug", "library", "memory", "crash", "shape")
OF_HELD_RUNS = ("missing file", "server", "made class")


def _task(name: str, inputs: Mapping[str, str]) -> TaskSpec:
    return TaskSpec(
        name=name, version="1", kind="transform", inputs=inputs, outputs={"value": "json"}, params=TaskParams
    )


TOOL, HEAR = _task("audio.zelda_tool", {"zelda": "json"}), _task("audio.marrow_hear", {"audio": "Audio"})


def _registry() -> Registry:
    registry = Registry()
    for task in SHIPPED.tasks():
        registry.add_task(task)
        for backend in SHIPPED.backends(task.name):
            registry.add_backend(backend)
    for task in (TOOL, HEAR):
        registry.add_task(task)
        spec = {"task": task.name, "name": "quillfeather", "version": "1", "stack": "dsp", "load_stub": {}}
        own = {"env": Env.host(), "devices": ("cpu",), "batch_invariant": True, "worker": "zelda_marrow_worker"}
        registry.add_backend(BackendSpec.model_validate({**spec, **own}))
    return registry


OWN = _registry()


def _tool(task: TaskSpec) -> Any:  # noqa: ANN401 - a generated class
    registry, namespace = Registry(), dict[str, Any]()
    registry.add_task(task)
    exec(compile(generator.render(registry), "generated", "exec"), namespace)  # noqa: S102 - generated here
    made = getattr(namespace["audio"], "".join(p.title() for p in task.name.split(".")[1].split("_")))
    made.registry = OWN
    return made()


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The folder of the recording; the tools of a user, whose every name is planted, run in this environment."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SLURM_JOB_ID", "4321")
    monkeypatch.setenv("SENSELAB_RUN_ID", "zelda-1977")
    folder = tmp_path / FOLDER
    folder.mkdir()
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "zelda_marrow_worker.py").write_text(WORKER)
    monkeypatch.setenv("PYTHONPATH", ":".join([str(tmp_path / "code"), *(p for p in sys.path if p)]))
    soundfile.write(folder / FILE, np.random.default_rng(0).normal(0, 0.1, 16000), 16000)
    previous = use_packaged(Packaged(TOY_CATALOGUE, _this_interpreter, OWN, mit_lock_records))
    yield folder
    close_default_sessions()
    use_packaged(previous)


def _records(folder: Path, *hows: str) -> Any:  # noqa: ANN401 - a dataset
    given = [{"how": how, "text": TEXT, "path": str(folder / f"no {FILE}"), **MORE} for how in hows]
    return sl.Dataset.from_records(
        [{"id": f"Zelda Marrow {h}", "inputs": {"zelda": g}} for h, g in zip(hows, given, strict=True)]
    )


def _sounds(file: Path) -> Any:  # noqa: ANN401 - a dataset
    return sl.Dataset.from_records([{"id": "Zelda", "entities": {"speaker": "Marrow"}, "inputs": {"audio": str(file)}}])


def _clean(summary: SafeSummary) -> str:
    """Return the text of `summary`, in which no planted name is, nor in its JSON."""
    said = f"{summary}\n{summary.model_dump_json()}".lower()
    assert not [mark for mark in (*MARKS, "/users", "/private", "/tmp", "/home", "kin of") if mark in said], said  # noqa: S108
    return str(summary)


def _shown(name: str) -> str:
    """Return how a summary gives `name`, code of senselab: in full for a release, `senselab` for a checkout."""
    found = shipped(name)
    assert found in (name, "senselab")
    return found


def _raised(call: Callable[[], object]) -> BaseException:
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - what the user sees
        return exc
    raise AssertionError("nothing was raised")


@pytest.mark.contract
def test_the_failures_of_items_are_told_by_number(data: Path) -> None:
    """Each record that failed is there with its class and place, and those of the user's code without a name."""
    results = _tool(TOOL).map(_records(data, *OF_ITEMS))
    planted = json.dumps([f.message for _, f in results.failures])
    assert TEXT in planted and "zelda" in planted  # so the test plants what it looks for
    summary = sl.safe_summary(results)
    text = _clean(summary)
    assert results.run is not None
    held = json.loads((results.run.run_dir / "private" / "record_numbers.json").read_text("utf-8"))
    how = {int(n): record.removeprefix("Zelda Marrow ") for n, record in held.items()}
    assert sorted(how) == list(range(1, len(OF_ITEMS) + 1)) and sorted(how.values()) == sorted(OF_ITEMS)
    kinds = {how[f.record or 0]: (f.fault, f.kind) for f in summary.faults}
    assert kinds == {
        "refused": ("content", _shown("senselab/senselab_worker.faults.ContentFault")),
        "own class": ("content", "own code"),
        "bug": ("content", "python/builtins.KeyError"),
        "library": ("content", "python/json.decoder.JSONDecodeError"),
        "memory": ("resource", "python/builtins.MemoryError"),
        "crash": ("content", _shown("senselab/JobCrashedWorker")),
        "shape": ("content", "python/builtins.KeyError"),
    }
    [library] = [f for f in summary.faults if how[f.record or 0] == "library"]
    assert library.at[0].startswith("python/json.decoder:raw_decode:") and library.at[-1] == "own code"
    assert {(f.step, f.task, f.attempt, f.job_id) for f in summary.faults} == {(1, "own tool 1", 1, "4321")}
    assert (summary.state, summary.records, summary.attempts) == ("done", len(OF_ITEMS), 1)
    assert "step 1, own tool 1: 1 done, 7 failed" in text and "record_numbers.json" in text
    for of in (results.run, results.run.run_dir.name):
        assert sl.safe_summary(of) == summary


@pytest.mark.contract
@pytest.mark.parametrize("how", OF_HELD_RUNS)
def test_a_held_run_and_its_error_state_the_class_and_the_place(data: Path, how: str) -> None:
    """The pool held the jobs: they have no fault of their own, and the run and the exception give the latest."""
    placed = sl.plan(_tool(TOOL), _records(data, how))
    run = placed.run()
    held = _raised(run.wait)
    assert any(mark in str(held).lower() for mark in MARKS)
    for summary in (sl.safe_summary(held), sl.safe_summary(placed)):
        _clean(summary)
        [fault] = summary.faults
        assert fault.fault == "infrastructure" and fault.at == ("own code",)
        assert (
            fault.kind
            == {
                "missing file": "python/builtins.FileNotFoundError",
                "server": _shown("senselab/senselab_worker.faults.InfrastructureFault"),
                "made class": "own code",
            }[how]
        )
    assert summary.state == "held" and fault.job_id == "4321"


@pytest.mark.contract
def test_a_pipeline_is_told_by_its_steps(data: Path) -> None:
    """A shipped tool keeps its name, and the ids of the pipeline and its steps, which the user chose, are left out."""
    pipeline = sl.Pipeline("zelda", registry=OWN)
    sound = pipeline.input("audio", "Audio")
    pipeline.output(level=pipeline.add(sl.signal.Envelope(), id="marrow_level", series=sound).out.envelope)
    heard = pipeline.add(_tool(HEAR), id="zelda_first", audio=sound)
    failed = pipeline.add(_tool(TOOL), id="marrow_second", zelda=heard.out.value)
    pipeline.output(value=pipeline.add(_tool(TOOL), id="quillfeather", zelda=failed.out.value).out.value)
    summary = sl.safe_summary(sl.run(pipeline, _sounds(data / FILE)))
    text = _clean(summary)
    assert [s.task for s in summary.steps] == ["signal.envelope", "own tool 1", "own tool 2", "own tool 2"]
    [fault] = summary.faults
    assert (fault.step, fault.record, fault.kind) == (3, 1, "python/builtins.KeyError")
    assert "step 4, own tool 2: 1 blocked" in text


@pytest.mark.contract
def test_an_exception_before_a_run_is_told_without_its_message(data: Path) -> None:
    """A missing, a broken and a changed file, a wrong input, and a failed call."""
    broken, changed = data / f"broken {FILE}", data / f"changed {FILE}"
    broken.write_bytes(b"RIFF" + TEXT.encode())
    changed.write_bytes((data / FILE).read_bytes())
    hear = _tool(HEAR)
    planned = sl.plan(hear, _sounds(changed))
    soundfile.write(changed, np.zeros(8000), 16000)
    wrong = {"how": "bug", "text": TEXT, "path": FILE}
    raised = [
        _raised(lambda: sl.run(hear, _sounds(data / f"no {FILE}"))),
        _raised(lambda: sl.run(hear, _sounds(broken))),
        _raised(planned.run),
        _raised(lambda: hear(str(data / f"no {FILE}"))),
        _raised(lambda: _tool(TOOL)(wrong)),
    ]
    for error in raised:
        assert any(mark in str(error).lower() for mark in MARKS), error
        summary = sl.safe_summary(error)
        _clean(summary)
        assert summary.state == "refused" and summary.faults[0].kind.startswith(("senselab", "python/"))
    assert summary.faults[0].kind == "python/builtins.KeyError"


FORGED = (
    *("Zelda", "zelda.marrow:zelda:3", "zelda_marrow.ZeldaFault", "senselab.zelda_marrow:run:3", "json.zelda.Error"),
    *("numpy.linalg:zelda:3", "numpy.linalg.Zelda", "senselab._api.call:zelda:3", "json.decoder:zelda:3", "json.Zelda"),
)
"""Code under the name of a shipped distribution that it does not ship: a module, a class or a function."""


def _texts() -> list[object]:
    """Return a planted name in every shape a field can have."""
    texts = [TEXT, FILE, "zelda", "Zelda.Marrow", "audio.zelda_tool", "zelda/marrow.quillfeather:zelda:3", "zelda-1977"]
    texts += [f"{dist}/{module}" for dist in ("numpy", "senselab", "python") for module in FORGED]
    texts += [*MORE.values(), f"x\n[raised numpy/zelda.marrow at {texts[-1]}]"]
    return [*texts, *([t] for t in texts), *({t: 1} for t in texts), *({"done": t} for t in texts)]


@pytest.mark.logic
def test_no_field_takes_a_name_that_is_not_of_a_list() -> None:
    """Every field of a summary refuses a planted name or leaves it out: a new free text field fails here."""
    models = [m for m in vars(module).values() if isinstance(m, type) and issubclass(m, BaseModel)]
    models = [m for m in models if m.__module__ == module.__name__]
    assert set(models) == {SafeFault, SafeStep, SafeSummary}
    for model in models:
        for name, field in model.model_fields.items():
            reads = TypeAdapter(field.rebuild_annotation())
            for planted in _texts():
                with contextlib.suppress(ValidationError):
                    held = str(reads.validate_python(planted)).lower()
                    assert not [mark for mark in MARKS if mark in held], (model.__name__, name, planted)


@pytest.mark.logic
def test_an_unknown_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan hash of no run is no empty summary."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        sl.safe_summary("0" * 64)
