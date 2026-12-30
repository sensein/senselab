"""Generated contract tests over the registry (testing.md §3), and checks that each contract can fail."""

import contextlib
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy
import pytest
import senselab_core.runtime.fake_backend  # noqa: F401  registers fake.echo and its backend
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator
from senselab_core.kernel import declare
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import (
    REGISTRY,
    WHOLE_KEY,
    BackendParams,
    BackendSpec,
    DeclaredParams,
    Registry,
    TaskParams,
    TaskSpec,
    backend_label,
)
from senselab_core.kernel.identity import CallIdentity, ExecutionContext
from senselab_core.kernel.license import License, MissingLicense
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Events, Intervals, TextSpans, Transcript
from senselab_core.kernel.signals import Audio, ChannelInfo, PlainText, RegularGroup
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.fake_backend import FAKE, fake_worker, fault_param
from senselab_core.runtime.keys import Call, Placement, call_identity_of
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.worker_client import WorkerFatal
from senselab_core.testing import contracts
from senselab_core.testing.contracts import (
    PLACEMENT_ONLY,
    batch_invariance_cases,
    contract_cases,
    contract_items,
)
from senselab_core.testing.synth_video import AVI_FPS
from senselab_core.testing.wire_inputs import AUDIO_FRAMES, AUDIO_RATE, WIRE_INPUTS, video_frames, wire_audio
from senselab_worker.fake import FakeFaults
from senselab_worker.files import OUTPUT_DIR_KEY


@pytest.mark.contract
@pytest.mark.parametrize("case", [pytest.param(case, id=name) for name, case in contract_cases(REGISTRY)])
def test_contract(case: Callable[[], None]) -> None:
    """Every declared task and backend satisfies the generated contract."""
    case()


@pytest.mark.logic
def test_fake_cases_are_listed_by_name() -> None:
    """Ids are the task or backend name and the case; key cases are one per identity and context field."""
    ids = {name for name, _ in contract_cases(REGISTRY)}
    expected = {
        "fake.echo::params_round_trip",
        "fake.echo::params_reject_unknown",
        "fake::key_deterministic",
        "fake::output_affecting_produced",
        "fake::key_independent_of_hash_seed",
        "fake::content_fault_isolated",
    }
    undeclared = {"batch_formation", "chunk_grid"}
    expected |= {f"fake::key_changes_with_{f}" for f in set(CallIdentity.model_fields) - undeclared}
    expected |= {f"fake::key_ignores_{f}" for f in {*ExecutionContext.model_fields, *PLACEMENT_ONLY, *undeclared}}
    assert expected <= ids
    assert not {f"fake::key_changes_with_{f}" for f in undeclared} & ids


class _Echo(TaskParams):
    salt: str = ""


class _Knobs(BackendParams):
    beam: int = 1


def _registry(task: dict[str, Any], backend: dict[str, Any] | None = None) -> Registry:
    fields: dict[str, Any] = {
        "name": "t.bad",
        "version": "1",
        "kind": "transform",
        "inputs": {"payload": "json"},
        "outputs": {"value": "sha256"},
        "params": _Echo,
    }
    fields.update(task)
    registry = Registry()
    registry.add_task(TaskSpec(**fields))
    registry.add_backend(BackendSpec(**{**FAKE.model_dump(), "task": "t.bad", "params": _Knobs, **(backend or {})}))
    return registry


def _case(registry: Registry, name: str, **kwargs: Any) -> Callable[[], None]:  # noqa: ANN401
    return dict(contract_cases(registry, **kwargs))[name]


@pytest.mark.logic
def test_a_good_declaration_passes_every_offline_case() -> None:
    """The fixture declaration is valid, so the failures below come from the one defect each introduces."""
    for name, case in contract_cases(_registry({})):
        if name.endswith(("content_fault_isolated", "key_independent_of_hash_seed", "backend_license")):
            continue
        case()


class _Lax(BaseModel):
    salt: str = ""


class _Silent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    salt: str = ""


class _NoDefault(TaskParams):
    salt: str


@pytest.mark.logic
@pytest.mark.parametrize(
    "task,case",
    [
        ({"params": _Lax}, "t.bad::params_reject_unknown"),
        ({"params": _Silent}, "t.bad::params_reject_unknown"),
        ({"params": _NoDefault}, "t.bad::params_round_trip"),
    ],
    ids=["unknown_key_accepted", "unknown_key_without_suggestion", "defaults_invalid"],
)
def test_a_defective_task_fails_its_case(task: dict[str, Any], case: str) -> None:
    """Each task-level contract fails on the defect it guards."""
    with pytest.raises((AssertionError, ValueError)):
        _case(_registry(task), case)()


@pytest.mark.logic
@pytest.mark.parametrize(
    "backend",
    [
        {"batch_invariant": False},
        {"batch_invariant": False, "output_affecting": ("batch_formation", "chunk_grid")},
    ],
    ids=["batch_dependent_undeclared", "chunk_grid_without_producer"],
)
def test_an_output_affecting_component_needs_a_producer(backend: dict[str, Any]) -> None:
    """A batch-dependent backend declares its batch formation, and a declared chunk grid has a producer."""
    case = _case(_registry({}, backend), "fake::output_affecting_produced")
    with pytest.raises(AssertionError):
        case()
    _case(
        _registry({}, {**backend, "output_affecting": ("batch_formation", "chunk_grid"), "chunk_grid": "30s"}),
        "fake::output_affecting_produced",
    )()


@pytest.mark.logic
def test_a_backend_shared_by_name_across_tasks_is_qualified() -> None:
    """Two tasks with a backend of the same name get ids `<task>/<backend>::<case>`, never a number."""
    registry = _registry({})
    registry.add_task(TaskSpec(**{**registry.tasks()[0].model_dump(), "name": "t.two", "kind": "fit"}))
    registry.add_backend(BackendSpec(**{**FAKE.model_dump(), "task": "t.two"}))
    ids = {name for name, _ in contract_cases(registry)}
    assert {"t.bad/fake::key_deterministic", "t.two/fake::key_deterministic"} <= ids
    assert "fake::key_deterministic" not in ids


class _Tuning(DeclaredParams):
    beam: int
    decay: float


class _Tuned(BackendParams):
    tuning: _Tuning = _Tuning(beam=4, decay=0.5)


class _AllOrNothing(_Tuned):
    @field_validator("*", mode="before")
    @classmethod
    def _fill_block_and_check_kind(cls, value: Any, info: ValidationInfo) -> Any:  # noqa: ANN401, ARG003 - the base's
        return value


class _Unit(DeclaredParams):
    text: str
    extra: tuple[str, ...] = ()


class _Whole(BackendParams):
    tuning: _Unit = Field(default=_Unit(text="a", extra=("b",)), json_schema_extra={WHOLE_KEY: True})


class _WholeButFilled(_Whole):
    @field_validator("tuning", mode="before")
    @classmethod
    def _fill(cls, value: Any) -> Any:  # noqa: ANN401 - whatever was given
        return {"text": "a", "extra": ("b",), **value}


class _LaxTuning(DeclaredParams):
    beam: int

    @field_validator("*", mode="before")
    @classmethod
    def _fill_block_and_check_kind(cls, value: Any, info: ValidationInfo) -> Any:  # noqa: ANN401, ARG003 - the base's
        return value


class _LaxlyTuned(BackendParams):
    tuning: _LaxTuning = _LaxTuning(beam=4)


@pytest.mark.logic
def test_a_block_param_is_checked_and_an_all_or_nothing_one_fails() -> None:
    """A param with a block default gets a case; a block that must be whole, or takes True for a number, fails it."""
    name = "fake::block_tuning_given"
    assert not [n for n, _ in contract_cases(_registry({})) if "::block_" in n]
    _case(_registry({}, {"params": _Tuned}), name)()
    with pytest.raises(ValidationError, match="Field required"):
        _case(_registry({}, {"params": _AllOrNothing}), name)()
    _case(_registry({}, {"params": _Whole}), name)()
    with pytest.raises(AssertionError, match="tuning was accepted"):
        _case(_registry({}, {"params": _WholeButFilled}), name)()
    with pytest.raises(AssertionError, match="tuning.beam was accepted"):
        _case(_registry({}, {"params": _LaxlyTuned}), name)()
    with pytest.raises(AssertionError, match="changing tuning.beam did not change the key"):
        _case(_registry({}, {"params": _Tuned}), name, key_builder=_drops_backend_params)()


def _drops_params(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(replace(call, params=call.task.params()), placement)


def _drops_backend_params(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(call, replace(placement, backend_params=placement.backend.params()))


def _drops_backend_version(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(call, replace(placement, backend=placement.backend.model_copy(update={"version": "1"})))


def _drops_model(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(replace(call, model=None), placement)


def _drops_profile_slices(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(replace(call, profile_slices={}), placement)


@pytest.mark.logic
@pytest.mark.parametrize(
    "builder,field",
    [
        (_drops_params, "params"),
        (_drops_backend_params, "backend_params"),
        (_drops_backend_version, "backend_version"),
        (_drops_model, "model"),
        (_drops_profile_slices, "profile_slices"),
    ],
    ids=lambda v: getattr(v, "__name__", v),
)
def test_a_key_builder_that_drops_a_component_fails_its_case(builder: Callable[..., CallIdentity], field: str) -> None:
    """The key cases go through the key builder, so one that ignores a call component fails that case only."""
    registry = _registry({})
    with pytest.raises(AssertionError, match=field):
        _case(registry, f"fake::key_changes_with_{field}", key_builder=builder)()
    _case(registry, "fake::key_changes_with_task", key_builder=builder)()


def _drops_chunk_grid(call: Call, placement: Placement) -> CallIdentity:
    return call_identity_of(call, replace(placement, chunk_grid="fixed"))


def _leaks_batch_formation(call: Call, placement: Placement) -> CallIdentity:
    key = call_identity_of(call, placement)
    return CallIdentity.model_validate({**key.model_dump(), "batch_formation": placement.batch_formation})


@pytest.mark.logic
def test_output_affecting_cases_follow_the_declaration() -> None:
    """A declared chunk grid gets `key_changes_with_chunk_grid`, an undeclared batch formation `key_ignores_*`."""
    registry = _registry({}, {"output_affecting": ("chunk_grid",)})
    cases = dict(contract_cases(registry))
    assert "fake::key_changes_with_batch_formation" not in cases
    cases["fake::key_changes_with_chunk_grid"]()
    cases["fake::key_ignores_batch_formation"]()
    with pytest.raises(AssertionError, match="chunk_grid"):
        _case(registry, "fake::key_changes_with_chunk_grid", key_builder=_drops_chunk_grid)()
    with pytest.raises(AssertionError, match="batch_formation reached the key"):
        _case(registry, "fake::key_ignores_batch_formation", key_builder=_leaks_batch_formation)()


def _keys_the_device(call: Call, placement: Placement) -> CallIdentity:
    key = call_identity_of(call, placement)
    return CallIdentity.model_validate({**key.model_dump(), "chunk_grid": placement.device})


@pytest.mark.logic
def test_ignore_cases_catch_a_builder_that_keys_the_placement() -> None:
    """`key_ignores_<field>` builds the call identity under two placements; a builder that keys one fails it."""
    registry = _registry({})
    _case(registry, "fake::key_ignores_host")()
    _case(registry, "fake::key_ignores_device")()
    with pytest.raises(AssertionError, match="device reached the key"):
        _case(registry, "fake::key_ignores_device", key_builder=_keys_the_device)()


@pytest.mark.contract
def test_worker_backend_gets_contract_cases() -> None:
    """A backend on any stack gets `content_fault_isolated`, which runs its worker; no stack is refused."""
    registry = _registry({}, {"stack": "torch", "env": {"kind": "isolated", "name": "torch-env"}})
    _case(registry, "fake::content_fault_isolated")()


def _lic(expression: str, **overrides: object) -> License:
    return license_record(
        expression,
        source="a lock",
        verified={"date": "2026-11-01", "how": "pep639"},
        gated=False,
        **overrides,  # type: ignore[arg-type]
    )


@pytest.mark.logic
def test_backend_license_case_derives_from_supplied_lock_records() -> None:
    """The case passes on consistent lock records, fails on a record whose flags contradict it or is absent."""
    case = _case(
        _registry({}), "fake::backend_license", lock_records=lambda b: {"a": _lic("MIT"), "b": _lic("MPL-2.0")}
    )
    case()
    contradiction = License.model_validate({**_lic("GPL-3.0-only").model_dump(), "copyleft": "none"})
    with pytest.raises(ValueError, match="contradict"):
        _case(_registry({}), "fake::backend_license", lock_records=lambda b: {"a": contradiction})()
    with pytest.raises(MissingLicense, match="package a"):
        _case(_registry({}), "fake::backend_license", lock_records=lambda b: {"a": None})()
    with pytest.raises(unittest.SkipTest):
        _case(_registry({}), "fake::backend_license")()


@pytest.fixture
def stub_worker_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let worker processes import `stub_worker_fixture` from this directory."""
    here = str(Path(__file__).parent)
    existing = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", here if not existing else f"{here}{os.pathsep}{existing}")


@pytest.mark.contract
@pytest.mark.usefixtures("stub_worker_importable")
def test_contract_cases_load_the_declared_stub() -> None:
    """`content_fault_isolated` passes the declared load stub to `load`; a stub the worker cannot load fails it."""
    worker = {"worker": "stub_worker_fixture", "stack": "torch"}
    model = {"source": "stub", "id": "stub", "identity": "0" * 40}
    stub = {"model": model, "device": "cpu", "dtype": "float32"}
    _case(_registry({}, {**worker, "load_stub": stub}), "fake::content_fault_isolated")()
    weights = {**stub, "model": {**model, "id": "weights"}}
    with pytest.raises(WorkerFatal, match="weights"):
        _case(_registry({}, {**worker, "load_stub": weights}), "fake::content_fault_isolated")()


@pytest.mark.contract
@pytest.mark.usefixtures("stub_worker_importable")
def test_a_count_the_task_does_not_declare_fails_the_case() -> None:
    """A count in a note is declared, as a change of a reply or as another count."""
    worker = {"worker": "counting_worker_fixture"}
    with pytest.raises(AssertionError, match=r"notes \['new_count'\]: say what each means"):
        _case(_registry({}, worker), "fake::content_fault_isolated")()
    for kind in ("reply_changes", "other_counts"):
        _case(_registry({kind: {"new_count": "a count"}}, worker), "fake::content_fault_isolated")()


def _reader(monkeypatch: pytest.MonkeyPatch, read: Callable[[Any], object]) -> dict[str, Any]:
    """Return the worker of a toy backend whose `handle` answers what `read` makes of an item's audio."""
    module = ModuleType("toy_reader")
    vars(module).update(
        load=lambda init: None,
        handle=lambda state, items, params: [
            {"outputs": {"value": str(read(item["inputs"]["audio"]))}} for item in items
        ],
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return {"worker": module.__name__}


GIVEN = "fake::reads_the_values_of_a_call"


@pytest.mark.contract
def test_a_host_backend_that_reads_only_the_wire_form_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host backend is given the recording itself, as a call gives it; the failure names the backend."""
    audio = {"inputs": {"audio": "Audio"}}
    _case(_registry(audio, _reader(monkeypatch, lambda v: v.anchor.clock_id)), GIVEN)()
    with pytest.raises(AssertionError, match=r"'fake' cannot read .*{'audio': 'Audio'}.*not subscriptable"):
        _case(_registry(audio, _reader(monkeypatch, lambda v: v["anchor"]["clock_id"])), GIVEN)()


@pytest.mark.contract
@pytest.mark.usefixtures("stub_worker_importable")
def test_a_worker_that_needs_an_optional_input_fails_its_case() -> None:
    """Every backend is asked for its result without each optional input; one that reads it anyway is named."""
    floored = {"inputs": {"audio": "Audio", "floor": "Audio"}, "optional": ("floor",)}
    worker = {"worker": "optional_input_worker_fixture", "stack": "torch"}
    name = "fake::runs_without_floor"
    _case(_registry(floored, {**worker, "load_stub": {"needs_floor": False}}), name)()
    with pytest.raises(AssertionError, match=r"'fake' does not serve a call of 't.bad' without input 'floor'"):
        _case(_registry(floored, {**worker, "load_stub": {"needs_floor": True}}), name)()


@pytest.mark.logic
def test_a_backend_of_an_env_of_its_own_is_given_the_wire_form_alone() -> None:
    """Its cases are what they were: a call sends it the wire form."""
    own = _registry({}, {"stack": "torch", "env": {"kind": "isolated", "name": "torch-env"}})
    assert GIVEN not in dict(contract_cases(own)) and GIVEN in dict(contract_cases(_registry({})))


@pytest.mark.contract
@pytest.mark.usefixtures("stub_worker_importable")
def test_fault_injection_per_request_one_load(tmp_path: Path) -> None:
    """`content_fault_isolated` runs its clean and its faulted request on one load of the worker."""
    log = tmp_path / "loads"
    registry = _registry(
        {}, {"worker": "load_log_worker_fixture", "stack": "torch", "load_stub": {"load_log": str(log)}}
    )
    _case(registry, "fake::content_fault_isolated")()
    assert log.read_text().splitlines() == ["load"]


@pytest.mark.contract
def test_a_declared_minimum_the_worker_does_not_enforce_fails_its_case() -> None:
    """A backend declaring `min_input_ns` whose worker accepts shorter audio fails `input_below_declared_minimum`."""
    case = "fake::input_below_declared_minimum_is_content_fault"
    registry = _registry({"inputs": {"audio": "Audio"}}, {"min_input_ns": 1_000_000})
    with pytest.raises(AssertionError, match="were not refused"):
        _case(registry, case)()
    with pytest.raises(AssertionError, match="no Audio input"):
        _case(_registry({}, {"min_input_ns": 1_000_000}), case)()
    assert case not in dict(contract_cases(_registry({})))


@pytest.mark.logic
def test_importing_the_contracts_module_registers_nothing() -> None:
    """Only importing the fake stack declares `fake.echo`; the contracts module alone leaves REGISTRY empty."""
    code = (
        "import senselab_core.testing.contracts\n"
        "from senselab_core.kernel.declare import REGISTRY\n"
        "assert REGISTRY.tasks() == [], REGISTRY.tasks()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


class _Tagged(TaskParams):
    tags: set[str] = {f"tag-{i}" for i in range(16)}


def _seed_dependent(call: Call, placement: Placement) -> CallIdentity:
    salted = {"p": "profile:" + hashlib.sha256(str(hash("p")).encode()).hexdigest()}
    return call_identity_of(replace(call, profile_slices=salted), placement)


def _seed_dependent_model(call: Call, placement: Placement) -> CallIdentity:
    model = call.model
    assert model is not None, "the base call carries a model"
    salted = model.model_copy(update={"identity": hashlib.sha256(str(hash(model.ref.id)).encode()).hexdigest()[:40]})
    return call_identity_of(replace(call, model=salted), placement)


@pytest.mark.contract
def test_hash_seed_case_catches_a_seed_dependent_model_identity() -> None:
    """The base call carries a model, so a model identity that reads `hash()` fails the case."""
    case = _case(_registry({}), "fake::key_independent_of_hash_seed", key_builder=_seed_dependent_model)
    with pytest.raises(AssertionError, match="hash seed"):
        case()


@pytest.mark.logic
def test_hash_seed_case_reports_a_timeout() -> None:
    """An interpreter that does not finish within the bound fails the case instead of stalling the suite."""
    with pytest.raises(AssertionError, match="took over 0.001 s"):
        _case(_registry({}), "fake::key_independent_of_hash_seed", hash_seed_timeout_s=0.001)()


@pytest.mark.contract
def test_hash_seed_case_passes_for_the_good_declaration() -> None:
    """The fixture declaration's key is the same under both hash seeds."""
    _case(_registry({}), "fake::key_independent_of_hash_seed")()


@pytest.mark.contract
def test_hash_seed_case_catches_a_seed_dependent_builder() -> None:
    """A key builder that reads `hash()` gives two digests under two seeds, and the case says so."""
    case = _case(_registry({}), "fake::key_independent_of_hash_seed", key_builder=_seed_dependent)
    with pytest.raises(AssertionError, match="hash seed"):
        case()


class _Unchecked(Registry):
    """One task and backend, held as a registry that skipped the canonical-params check would hold them."""

    def __init__(self, task: TaskSpec, backend: BackendSpec) -> None:
        super().__init__()
        self._task, self._backend = task, backend

    def tasks(self) -> list[TaskSpec]:
        return [self._task]

    def backends(self, task: str) -> list[BackendSpec]:
        return [self._backend]


@pytest.mark.contract
def test_set_params_are_refused_and_caught_if_declared_anyway() -> None:
    """A `set[str]` param is keyed differently under each hash seed.

    The registry refuses the type; a registry that skipped that check would still fail the generated case.
    """
    with pytest.raises(declare.NonCanonicalParams, match="tags"):
        _registry({"params": _Tagged})
    good = _registry({})
    (task,) = good.tasks()
    (backend,) = good.backends(task.name)
    unchecked = _Unchecked(task.model_copy(update={"params": _Tagged}), backend)
    case = _case(unchecked, "fake::key_independent_of_hash_seed")
    with pytest.raises(AssertionError, match="hash seed"):
        case()


@pytest.mark.logic
def test_hash_seed_case_needs_importable_declarations() -> None:
    """A params model defined inside a function cannot be imported by name, and the case says so."""

    class Local(TaskParams):
        salt: str = ""

    with pytest.raises(AssertionError, match="module level"):
        _case(_registry({"params": Local}), "fake::key_independent_of_hash_seed")()


def _fake_worker(
    faults: FakeFaults, extra: dict[str, Any] | None = None, sent: list[dict[str, Any]] | None = None
) -> Callable[[TaskSpec, BackendSpec], Any]:
    """Return a `start` of the fake worker whose requests also carry `faults` and `extra`; items are kept in `sent`."""

    def run(worker: Any, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ANN401
        if sent is not None:
            sent.extend({**item, "params": params} for item in items)
        return worker.run(items, {**params, **fault_param(faults), **(extra or {})})  # type: ignore[no-any-return]

    @contextlib.contextmanager
    def start(task: TaskSpec, backend: BackendSpec) -> Iterator[Any]:  # noqa: ARG001 - the fake serves every backend
        with fake_worker() as worker:
            yield SimpleNamespace(run=functools.partial(run, worker))

    return start


@pytest.mark.contract
def test_generator_emits_batch_invariance_per_backend() -> None:
    """Every backend gets `test_batch_invariant_<backend>`; it passes an invariant worker and fails a coupled one."""
    registry = _registry({})
    sizes = (2, 4)
    labels = [backend_label(registry, b) for t in registry.tasks() for b in registry.backends(t.name)]
    cases = batch_invariance_cases(registry, sizes=sizes, start=_fake_worker(FakeFaults()))
    assert [name for name, _ in cases] == [f"test_batch_invariant_{label}" for label in labels]
    [(_, invariant)] = cases
    invariant()
    [(_, coupled)] = batch_invariance_cases(registry, sizes=sizes, start=_fake_worker(FakeFaults(batch_coupled=True)))
    with pytest.raises(AssertionError, match="batch of 2"):
        coupled()


@pytest.mark.contract
def test_batch_invariance_requires_every_item_to_succeed_alone() -> None:
    """A backend that fails every item alone fails the case, however its batches agree."""
    failing = _fake_worker(FakeFaults(fail_items=frozenset(f"i{i}" for i in range(4))))
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=failing)
    with pytest.raises(AssertionError, match="failed alone"):
        case()


@pytest.mark.contract
def test_batch_invariance_requires_outputs_that_hold_something() -> None:
    """A backend whose outputs are empty fails the case, however its batches agree."""
    empty = _fake_worker(FakeFaults(), {"outputs_json": '{"value": ""}'})
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=empty)
    with pytest.raises(AssertionError, match="empty"):
        case()


def _emptied(
    start: Callable[[TaskSpec, BackendSpec], Any], empty: frozenset[str], beside: dict[str, Any] | None = None
) -> Callable[..., Any]:
    """Return `start` whose worker answers each item in `empty` with an empty `value`, alone and in any batch.

    `beside` adds output ports with the same value on every item.
    """

    @contextlib.contextmanager
    def emptied(task: TaskSpec, backend: BackendSpec) -> Iterator[Any]:
        with start(task, backend) as worker:

            def run(items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
                results = worker.run(items, params)
                for item, result in zip(items, results, strict=True):
                    result["outputs"] = {**result["outputs"], **(beside or {})}
                    if item["id"] in empty:
                        result["outputs"] = {**result["outputs"], "value": ""}
                return results  # type: ignore[no-any-return]

            yield SimpleNamespace(run=run)

    return emptied


@pytest.mark.contract
def test_batch_invariance_fails_one_empty_item_unless_the_backend_allows_it() -> None:
    """By default every item fills every port; a backend declaring `empty_outputs_allowed=1` passes one empty item."""
    start = _emptied(_fake_worker(FakeFaults()), frozenset({"i3"}), {"other": "held"})
    two = {"outputs": {"value": "sha256", "other": "sha256"}}
    [(_, strict)] = batch_invariance_cases(_registry(two), sizes=(2, 10), start=start)
    with pytest.raises(AssertionError, match="port 'value' is empty for 1 of 10 items"):
        strict()
    [(_, tolerant)] = batch_invariance_cases(_registry(two, {"empty_outputs_allowed": 1}), sizes=(2, 10), start=start)
    tolerant()


def _absent(cause: str) -> dict[str, Any]:
    return wire_form(Absent(cause_class="content", cause=cause))


@pytest.mark.contract
def test_batch_invariance_passes_a_port_not_requested_on_every_item_beside_a_filled_one() -> None:
    """A port every item answers `not-requested` (the params chose another output) is satisfied, not empty."""
    outputs = json.dumps({"value": "held", "other": _absent("not-requested")})
    start = _fake_worker(FakeFaults(), {"outputs_json": outputs})
    registry = _registry({"outputs": {"value": "sha256", "other": "sha256"}})
    [(_, case)] = batch_invariance_cases(registry, sizes=(2, 4), start=start)
    case()


@pytest.mark.contract
@pytest.mark.parametrize("cause", ["not-measured", "no-audio"])
def test_batch_invariance_fails_a_port_absent_on_every_item_for_a_content_cause(cause: str) -> None:
    """A port every item answers with an `Absent` of any cause but `not-requested` is empty, and fails."""
    outputs = json.dumps({"value": "held", "other": _absent(cause)})
    start = _fake_worker(FakeFaults(), {"outputs_json": outputs})
    registry = _registry({"outputs": {"value": "sha256", "other": "sha256"}})
    [(_, case)] = batch_invariance_cases(registry, sizes=(2, 4), start=start)
    with pytest.raises(AssertionError, match="port 'other' is empty for 4 of 4 items"):
        case()


@pytest.mark.contract
def test_batch_invariance_fails_a_port_not_requested_on_only_some_items() -> None:
    """A port `not-requested` on one item and empty on the others is not satisfied: all four count as empty."""
    inner = _fake_worker(FakeFaults())

    @contextlib.contextmanager
    def start(task: TaskSpec, backend: BackendSpec) -> Iterator[Any]:
        with inner(task, backend) as worker:

            def run(items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
                results = worker.run(items, params)
                for item, result in zip(items, results, strict=True):
                    other = _absent("not-requested") if item["id"] == "i0" else ""
                    result["outputs"] = {**result["outputs"], "other": other}
                return results  # type: ignore[no-any-return]

            yield SimpleNamespace(run=run)

    registry = _registry({"outputs": {"value": "sha256", "other": "sha256"}})
    [(_, case)] = batch_invariance_cases(registry, sizes=(2, 4), start=start)
    with pytest.raises(AssertionError, match="port 'other' is empty for 4 of 4 items"):
        case()


@pytest.mark.contract
def test_batch_invariance_fails_an_item_that_fills_no_port() -> None:
    """Every port `not-requested` on an item leaves it filling none, and the case fails."""
    start = _fake_worker(FakeFaults(), {"outputs_json": json.dumps({"value": _absent("not-requested")})})
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=start)
    with pytest.raises(AssertionError, match="item i0 fills no output port alone"):
        case()


@pytest.mark.contract
def test_batch_invariance_fails_a_backend_answering_absent_for_every_item() -> None:
    """An `Absent` on every item holds no content, so the case fails however its batches agree."""
    gone = json.dumps({"value": wire_form(Absent(cause_class="content", cause="nothing"))})
    absent = _fake_worker(FakeFaults(), {"outputs_json": gone})
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=absent)
    with pytest.raises(AssertionError, match="empty"):
        case()


@pytest.mark.contract
def test_batch_invariance_fails_an_item_empty_only_in_a_batch() -> None:
    """An item that holds content alone but is empty in a batch differs from its result alone, and fails."""
    inner = _fake_worker(FakeFaults())

    @contextlib.contextmanager
    def start(task: TaskSpec, backend: BackendSpec) -> Iterator[Any]:
        with _emptied(inner, frozenset({"i3"}))(task, backend) as emptied, inner(task, backend) as plain:
            yield SimpleNamespace(run=lambda items, params: (plain if len(items) == 1 else emptied).run(items, params))

    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 10), start=start)
    with pytest.raises(AssertionError, match="item i3 in a batch of 2 differs"):
        case()


@pytest.mark.contract
def test_batch_invariance_fails_more_empty_items_than_the_backend_allows() -> None:
    """Two items of ten empty on a port fail a backend that allows one."""
    start = _emptied(_fake_worker(FakeFaults()), frozenset({"i3", "i7"}))
    [(_, case)] = batch_invariance_cases(_registry({}, {"empty_outputs_allowed": 1}), sizes=(2, 10), start=start)
    with pytest.raises(AssertionError, match="port 'value' is empty for 2 of 10 items"):
        case()


@pytest.mark.contract
def test_batch_invariance_feeds_speech_of_differing_lengths() -> None:
    """Given speech, every audio input is a prefix of it of its own length, which a transcript beside it lasts."""
    sent: list[dict[str, Any]] = []
    speech = numpy.linspace(-0.5, 0.5, 16_000, dtype=numpy.float32)
    registry = _registry({"inputs": {"audio": "Audio", "transcript": "Transcript"}})
    [(_, case)] = batch_invariance_cases(
        registry, sizes=(2, 4), start=_fake_worker(FakeFaults(), sent=sent), speech=speech
    )
    case()
    data = [item["inputs"]["audio"]["groups"]["audio"]["data"][0] for item in sent[:4]]
    assert len({d.size for d in data}) == 4
    assert all(numpy.array_equal(d, speech[: d.size]) for d in data)
    ends = [item["inputs"]["transcript"]["extent"]["end_ns"] for item in sent[:4]]
    assert ends == [d.size * 1_000_000_000 // AUDIO_RATE for d in data]


@pytest.mark.contract
def test_batch_invariance_refuses_a_timed_transcript_with_no_text() -> None:
    """A backend answering a transcript with an extent and a time step but no segment fails the case."""
    span = {"start_ns": 0, "end_ns": 1_000_000_000, "clock_id": "c"}
    heard_nothing = {"format": "transcript@3.0", "segments": [], "extent": span, "time_step_ns": 20_000_000}
    silent = _fake_worker(FakeFaults(), {"outputs_json": json.dumps({"value": heard_nothing})})
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=silent)
    with pytest.raises(AssertionError, match="empty"):
        case()


@pytest.mark.contract
def test_batch_invariance_sends_backend_params_as_a_pool_call_does() -> None:
    """Every request of the case carries the backend's default params under `backend_params`, as `call_nodes` sends."""
    sent: list[dict[str, Any]] = []
    registry = _registry({})
    [backend] = registry.backends("t.bad")
    [(_, case)] = batch_invariance_cases(registry, sizes=(2,), start=_fake_worker(FakeFaults(), sent=sent))
    case()
    assert {json.dumps(i["params"]["backend_params"]) for i in sent} == {
        json.dumps(backend.params().model_dump(mode="json"))
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    "empty",
    [
        {"format": "intervals@3.0", "start_ns": [], "end_ns": [], "label": [], "clock_id": "c", "time_step_ns": 1},
        {"format": "text-spans@1.0", "text": "content:" + "1" * 64, "length": 9, "start": [], "end": [], "label": []},
    ],
    ids=["intervals", "text-spans"],
)
def test_batch_invariance_refuses_intervals_and_spans_with_no_rows(empty: dict[str, object]) -> None:
    """A backend answering intervals or text spans with no row fails the case, whatever metadata they carry."""
    silent = _fake_worker(FakeFaults(), {"outputs_json": json.dumps({"value": empty})})
    [(_, case)] = batch_invariance_cases(_registry({}), sizes=(2, 4), start=silent)
    with pytest.raises(AssertionError, match="empty"):
        case()


@pytest.mark.logic
def test_contract_text_carries_pii() -> None:
    """The contract's text names a person and a phone number, so a PII backend has spans to find."""
    text = WIRE_INPUTS["Text"]("i0", "text")
    assert isinstance(text, dict)
    content = str(text["content"])
    assert re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", content) and re.search(r"\d{3}-\d{3}-\d{4}", content)


@pytest.mark.logic
def test_contract_events_are_labelled_instants_that_vary_with_the_item_and_port() -> None:
    """The contract's events are a few labelled instants on the contract clock, set by the item and the port."""
    wires = [WIRE_INPUTS["Events"](item, "reference") for item in ("i0", "i1")]
    assert all(isinstance(wire, dict) for wire in wires)
    first, other = (from_wire_form(wire) for wire in wires)  # type: ignore[arg-type]
    assert isinstance(first, Events) and isinstance(other, Events)
    assert len(first.time_ns) > 1 and len(set(first.label.tolist())) > 1 and first.clock_id == "contract-clock"
    assert first.time_ns.tolist() != other.time_ns.tolist()


@pytest.mark.contract
def test_batch_invariance_skips_a_backend_that_declares_none() -> None:
    """A backend that does not declare batch invariance is never batched; its case is skipped, never run."""
    sent: list[dict[str, Any]] = []
    variant = _registry({}, {"batch_invariant": False, "output_affecting": ("batch_formation",)})
    [(_, case)] = batch_invariance_cases(variant, sizes=(2,), start=_fake_worker(FakeFaults(), sent=sent))
    with pytest.raises(unittest.SkipTest, match="batch invariance"):
        case()
    assert sent == []


@pytest.mark.contract
def test_batch_invariance_passes_a_port_that_holds_content() -> None:
    """A backend whose port is a transcript with text holds content: the port's own wire form is judged by its rule."""
    span = {"start_ns": 0, "end_ns": 1_000_000_000, "clock_id": "c"}
    node: dict[str, object] = {"text": "hello", "span": span, "confidence": None, "children": []}
    heard = {"format": "transcript@3.0", "segments": [node], "extent": span, "time_step_ns": 20_000_000}
    [(_, case)] = batch_invariance_cases(
        _registry({}), sizes=(2,), start=_fake_worker(FakeFaults(), {"outputs_json": json.dumps({"value": heard})})
    )
    case()


def _like_identity(mode: str) -> tuple[TaskSpec, BackendSpec]:
    """A task `like` its series input whose worker handles accelerometry as `mode` (see `like_workers`)."""
    task = TaskSpec(
        name="test.like_identity",
        version="1",
        kind="transform",
        inputs={"series": "RegularSeries"},
        outputs={"series": "RegularSeries"},
        params=TaskParams,
        like={"series": "series"},
    )
    spec = BackendSpec(
        task=task.name,
        name="like-identity",
        version="1",
        stack="dsp",
        worker="senselab_core.testing.like_workers",
        load_stub={"accelerometry": mode},
        batch_invariant=True,
        devices=("cpu",),
        env=declare.Env.host(),
        requirements=("numpy",),
    )
    return task, spec


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["keep", "unsupported"])
def test_like_keeps_class_accepts_a_class_kept_or_declared_unsupported(mode: str) -> None:
    """A task that keeps both classes, or names accelerometry as one it does not take, satisfies the case."""
    contracts._like_keeps_class(*_like_identity(mode))


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["bare", "fault"])
def test_like_keeps_class_fails_a_class_dropped_or_refused_without_naming_it(mode: str) -> None:
    """A bare group for accelerometry, or a plain content fault on it, is a class dropped: the case fails."""
    with pytest.raises(AssertionError):
        contracts._like_keeps_class(*_like_identity(mode))


@pytest.mark.logic
def test_contract_items_of_one_recording_share_its_clock_and_the_text_of_its_spans() -> None:
    """Each item's transcript is on its audio's clock and inside it, over the text of its spans, its words timed."""
    task = _registry({"inputs": {"audio": "Audio", "spans": "TextSpans", "transcript": "Transcript"}}).tasks()[0]
    duration = AUDIO_FRAMES * 10**9 // AUDIO_RATE
    for item in contract_items(task):
        audio, spans, transcript = (from_wire_form(item["inputs"][p]) for p in ("audio", "spans", "transcript"))
        assert isinstance(audio, Audio) and isinstance(spans, TextSpans) and isinstance(transcript, Transcript)
        assert transcript.extent is not None and transcript.extent.end_ns <= duration
        nodes = [m for segment in transcript.segments for m in segment.nodes()]
        assert {m.span.clock_id for m in nodes if m.span} | {transcript.extent.clock_id} == {audio.anchor.clock_id}
        text = " ".join(n.text for n in transcript.segments)
        assert spans.text == PlainText(content=text).identity and spans.length == len(text)
        words = [m for n in transcript.segments for m in n.children]
        assert [w.text for w in words] == text.split()
        assert all(w.span is not None and w.span.end_ns > w.span.start_ns for w in words)


def _two_named(audio: Audio) -> Audio:
    """Return mono `audio` as two channels named `left` and `right`: the form of a port in these tests."""
    samples = numpy.concatenate([audio.read(), audio.read()[:, ::-1]])
    channels = tuple(ChannelInfo(name=n, type="audio", units="FS") for n in ("left", "right"))
    group = RegularGroup(channels=channels, sampling_rate=audio.sampling_rate, data=samples)
    identity = Audio.identity_of({"audio": group})
    return Audio(
        groups={"audio": group}, anchor=TimeAnchor(clock_id=identity, absolute_start_ns=None), identity=identity
    )


def _as_text(audio: Audio) -> PlainText:
    """Return a text in place of `audio`: a form of another type than its port's."""
    return PlainText(content=f"{audio.frames} frames")


_CALLS: list[int] = []


def _drifting(audio: Audio) -> Audio:
    """Return `audio` reversed on every other call: a form that is not deterministic."""
    _CALLS.append(1)
    return _two_named(audio) if len(_CALLS) % 2 else audio


def _constant(audio: Audio) -> Audio:  # noqa: ARG001 - a form that ignores its input
    """Return one fixed audio whatever the input: a form that makes every item the same."""
    fixed = from_wire_form(wire_audio("fixed", "pair"))
    assert isinstance(fixed, Audio)
    return fixed


def _frames_100ms(intervals: Intervals) -> Intervals:
    """Return `intervals` with its times floored to 100 ms frames and no values: the form of a framewise port."""
    frame = 100_000_000
    return intervals.model_copy(
        update={
            "start_ns": intervals.start_ns // frame * frame,
            "end_ns": intervals.end_ns // frame * frame,
            "values": None,
            "value_names": (),
            "value_units": (),
        }
    )


def _formed_task(form: str, ports: dict[str, str] | None = None, port: str = "pair") -> TaskSpec:
    inputs = ports or {"pair": "Audio", "whole": "Audio"}
    fields = {"name": "t.formed", "inputs": inputs, "input_forms": {port: f"{__name__}:{form}"}}
    return _registry(fields, {"task": "t.formed"}).tasks()[0]


@pytest.mark.logic
def test_an_audio_beside_a_video_keeps_its_declared_form() -> None:
    """The audio of one recording with a video is as long as the video, and then in the form its port declares."""
    spec = _formed_task("_two_named", {"video": "Video", "audio": "Audio"}, "audio")
    for item in [*contract_items(spec), *contracts._batch_items(spec, 3, None)]:  # noqa: SLF001
        audio = from_wire_form(item["inputs"]["audio"])
        assert isinstance(audio, Audio) and [c.name for c in audio.channels] == ["left", "right"]
        frames = video_frames(item["id"], "video")
        assert audio.frames * AVI_FPS >= frames * AUDIO_RATE > (audio.frames - 1) * AVI_FPS


@pytest.mark.logic
@pytest.mark.parametrize("kind", ["Intervals", "Events"])
def test_generated_times_survive_quantising_to_100_ms(kind: str) -> None:
    """The time an item sets spans the range it is drawn from, so 100 ms frames keep most of 8 items apart."""
    frames = set()
    for n in range(8):
        value = from_wire_form(cast("dict[str, Any]", WIRE_INPUTS[kind](f"i{n}", "pair")))
        if isinstance(value, Intervals):
            frames.add(int(_frames_100ms(value).end_ns[0]))
        else:
            assert isinstance(value, Events)
            frames.add(int(value.time_ns[0]) // 100_000_000)
    assert len(frames) >= 4


@pytest.mark.logic
@pytest.mark.parametrize("ids", [["a", "b", "c"], [f"i{n}" for n in range(8)]])
def test_a_form_that_quantises_time_to_100_ms_is_accepted(ids: list[str]) -> None:
    """A form may merge some items, as 100 ms frames do; it is refused only when it leaves one value."""
    spec = _formed_task("_frames_100ms", {"pair": "Intervals"})
    assert [item["id"] for item in contract_items(spec, ids)] == ids


@pytest.mark.logic
def test_a_form_that_makes_distinct_items_equal_is_refused() -> None:
    """A form that ignores its input would make a batch of copies, which proves no batch invariance: it is refused."""
    spec = _formed_task("_constant")
    with pytest.raises(contracts.InputFormError, match=r"t\.formed: .*_constant of port 'pair' .*apart"):
        contract_items(spec)
    with pytest.raises(contracts.InputFormError, match="apart"):
        contracts._batch_items(spec, 4, None)  # noqa: SLF001


@pytest.mark.logic
def test_every_generated_item_holds_a_port_in_its_declared_form() -> None:
    """`input_forms` makes the port's value of the type's, at each length; a port that declares none is unchanged."""
    spec = _formed_task("_two_named")
    speech = numpy.arange(1, 4_001, dtype=numpy.float32) / 4_000
    items = [*contract_items(spec), *contracts._batch_items(spec, 4, speech)]  # noqa: SLF001
    sent: list[dict[str, Any]] = [{p: from_wire_form(v) for p, v in i["inputs"].items()} for i in items]
    for values in sent:
        assert [[c.name for c in values[p].channels] for p in ("pair", "whole")] == [["left", "right"], ["ch0"]]
        assert values["pair"].frames == values["whole"].frames
    lengths = [values["pair"].frames for values in sent]
    assert lengths == [AUDIO_FRAMES] * 3 + [1_000, 2_000, 3_000, 4_000]


@pytest.mark.logic
@pytest.mark.parametrize(("form", "match"), [("_as_text", "PlainText, not Audio"), ("_drifting", "deterministic")])
def test_a_form_of_another_type_or_not_deterministic_is_refused(form: str, match: str) -> None:
    """A form whose value is not of its port's type, or differs between two calls on one input, is refused by name."""
    with pytest.raises(contracts.InputFormError, match=rf"t\.formed: .*{form} of port 'pair' .*{match}"):
        contract_items(_formed_task(form))


def _last_absent(values: list[Any]) -> list[Any]:
    return [*values[:-1], Absent(cause_class="content", cause="not-measured")]


@pytest.mark.logic
@pytest.mark.parametrize("mode", ["accept", None])
def test_a_form_holds_an_absence_only_where_the_task_accepts_one(mode: str | None) -> None:
    """A list port that accepts absences may have one in its form; on any other port it is of another type."""
    fields = {"name": "t.formed", "inputs": {"parts": "list[Timed]"}, "absent": {"parts": mode} if mode else {}}
    fields["input_forms"] = {"parts": f"{__name__}:_last_absent"}
    spec = _registry(fields, {"task": "t.formed"}).tasks()[0]
    if mode is None:
        with pytest.raises(contracts.InputFormError, match=r"t\.formed: .*_last_absent of port 'parts'"):
            contract_items(spec)
        return
    for item in contract_items(spec):
        kept, absent = (from_wire_form(v) for v in item["inputs"]["parts"])
        assert isinstance(kept, Intervals) and isinstance(absent, Absent)


@pytest.mark.logic
def test_a_backend_minimum_frame_size_sets_the_side_of_the_generated_batch_videos() -> None:
    """A video input of the batch case is as large as the backend's minimum, rounded up to a whole AVI row."""
    from senselab_core.kernel.media import Video  # noqa: PLC0415
    from senselab_core.kernel.wire import from_wire_form  # noqa: PLC0415

    class Spec:
        name, inputs, input_forms = "video.x", {"video": "Video"}, {}  # type: ignore[var-annotated]

    [item] = contracts._batch_items(Spec(), 1, None, 18)  # type: ignore[arg-type]  # noqa: SLF001
    video = from_wire_form(item["inputs"]["video"])
    assert isinstance(video, Video) and video.stamp.size > 20 * 20 * 3
    [small] = contracts._batch_items(Spec(), 1, None)  # type: ignore[arg-type]  # noqa: SLF001
    assert from_wire_form(small["inputs"]["video"]).stamp.size < video.stamp.size  # type: ignore[attr-defined]


def _protocol_task(**backend: Any) -> tuple[TaskSpec, BackendSpec]:  # noqa: ANN401 - the backend's fields
    task = {"inputs": {"series": "Sequenced"}, "outputs": {"clips": "list[Sequenced]"}, "like": {"clips": "series"}}
    registry = _registry(task, backend)
    return registry.tasks()[0], registry.backends("t.bad")[0]


@pytest.mark.logic
def test_a_backend_is_sent_the_input_type_it_declares_for_a_protocol_port() -> None:
    """A backend that reads a video through a `Sequenced` port gets a video in its items, any other a series."""
    task, plain = _protocol_task()
    _, video = _protocol_task(input_types={"series": "Video"})
    assert from_wire_form(contract_items(task, backend=plain)[0]["inputs"]["series"]).__class__ is RegularGroup
    assert [from_wire_form(i["inputs"]["series"]).__class__.__name__ for i in contract_items(task, backend=video)] == [
        "Video"
    ] * 3


@pytest.mark.logic
def test_a_task_like_its_video_input_is_sent_no_output_directory_by_any_backend() -> None:
    """A cut of a video writes no file, so no contract request names a directory, whatever the backend reads."""
    task, plain = _protocol_task()
    _, video = _protocol_task(input_types={"series": "Video"})
    assert OUTPUT_DIR_KEY not in contracts.probe_request(task, plain)
    assert OUTPUT_DIR_KEY not in contracts.probe_request(task, video)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("types", "message"),
    [
        ({"nope": "Video"}, "input port"),
        ({"series": "NoSuchType"}, "kernel type"),
        ({"series": "Sequenced"}, "concrete"),
        ({"series": "Transcript"}, "not a Sequenced"),
    ],
)
def test_input_types_name_an_input_port_and_a_concrete_kernel_type(types: dict[str, str], message: str) -> None:
    """An entry for a port the task lacks, an unknown type, or a protocol is refused when the backend is declared."""
    with pytest.raises(ValueError, match=message):
        _protocol_task(input_types=types)


@pytest.mark.logic
def test_batch_items_of_one_recording_share_its_clock() -> None:
    """The inputs of a batch item that are not anchored are on the clock of its video, as a contract item's are."""
    registry = _registry(
        {
            "inputs": {"series": "Sequenced", "spans": "Intervals"},
            "outputs": {"clips": "list[Sequenced]"},
            "like": {"clips": "series"},
        },
        {"input_types": {"series": "Video"}},
    )
    task, backend = registry.tasks()[0], registry.backends("t.bad")[0]
    for item in contracts._batch_items(task, 3, None, backend=backend):  # noqa: SLF001
        assert item["inputs"]["spans"]["clock_id"] == item["inputs"]["series"]["anchor"]["clock_id"]


@pytest.mark.logic
def test_an_audio_beside_a_video_lasts_as_long_as_the_video() -> None:
    """A contract or batch item holding a video and an audio is one recording: its audio covers the video's frames."""
    registry = _registry({"inputs": {"video": "Video", "audio": "Audio"}})
    task = registry.tasks()[0]
    items = [*contract_items(task), *contracts._batch_items(task, 3, None)]  # noqa: SLF001
    for item in items:
        video, audio = from_wire_form(item["inputs"]["video"]), from_wire_form(item["inputs"]["audio"])
        assert isinstance(video, Video) and isinstance(audio, Audio)
        frames = video_frames(item["id"], "video")
        assert audio.frames * AVI_FPS >= frames * AUDIO_RATE > (audio.frames - 1) * AVI_FPS


@pytest.mark.logic
def test_input_types_retype_only_a_protocol_port() -> None:
    """A port the task declares as a concrete type is not retyped by a backend."""
    registry = _registry({"inputs": {"spans": "Intervals"}, "outputs": {"value": "sha256"}})
    fields = {
        **FAKE.model_dump(),
        "task": "t.bad",
        "name": "other",
        "params": _Knobs,
        "input_types": {"spans": "Video"},
    }
    with pytest.raises(ValueError, match="not a protocol"):
        registry.add_backend(BackendSpec(**fields))
