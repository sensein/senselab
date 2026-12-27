"""What reads a backend's companions: a worker's init, a plan and its licenses, a result's record and its lineage."""

import platform
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any

import pytest
import senselab_core.runtime.fake_backend as fake
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.identity import CallIdentity, ModelRef, ResolvedModel
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.ancestry import EntryNode, Lineage
from senselab_core.runtime.execution.executor import EntryAddress, Stored
from senselab_core.runtime.execution.job import code_license, job_context
from senselab_core.runtime.execution.workers import worker_init
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.keys import Call, Placement
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, license_record
from senselab_core.runtime.planner import CALL_NODE, Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.store import context_record
from senselab_core.testing.interpreter import source_tree_python

pytestmark = pytest.mark.logic

COMMIT, DIGEST = "a" * 40, "b" * 64
MAIN, ALIGNER = f"org/main@{COMMIT}", f"org/aligner@{COMMIT}"
ADDRESS = "https://example.org/w.pt"
ENCODER = f"url:{ADDRESS}#sha256={DIGEST}"
RESTRICTED = "CC-BY-NC-4.0"


class _Params(TaskParams):
    times: bool = True


TASK = TaskSpec(
    name="companions_test.words",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "json"},
    params=_Params,
)
BACKEND = BackendSpec(
    task=TASK.name,
    name="b",
    version="1",
    stack="s",
    env=Env.host(),
    devices=("cpu",),
    batch_invariant=True,
    worker=fake.WORKER_MODULE,
    load_stub={},
    models=("org/main",),
    precision={"cpu": "float32"},
    companions=(
        Companion(role="encoder", model=ENCODER),
        Companion(role="aligner", model=ALIGNER, when={"times": (True,)}),
    ),
)
REGISTRY = Registry()
REGISTRY.add_task(TASK)
REGISTRY.add_backend(BACKEND)


def _entry(name: str, revision: str, expression: str, tasks: str = "[]") -> str:
    return (
        f"- {{id: '{name}', revision: {revision}, tasks: {tasks}, backends: [b], stacks: [s], default_for: {tasks}, "
        f"license: {{expression: {expression}, source: card, verified: {{date: 2026-12-27, how: hf-card}}, "
        "gated: false}}\n"
    )


CATALOGUE = Catalogue.load(
    "format: catalogue@2.3\nentries:\n"
    + _entry("org/main", COMMIT, "MIT", f"[{TASK.name}]")
    + _entry("org/aligner", COMMIT, RESTRICTED)
    + _entry(ADDRESS, DIGEST, "MIT")
)
NON_COMMERCIAL = RunConfig(licenses=LicensePolicy(refuse=frozenset({RESTRICTED})))
OTHERS = {"encoder": ENCODER}


ENV = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)
CODE = license_record("MIT", source="lock", verified={"date": "2026-12-27", "how": "pep639"}, gated=False)
PLACED = Placement(backend=BACKEND, backend_params=BACKEND.params(), device="cpu")


def _use(registry: Registry) -> Packaged:
    return use_packaged(Packaged(CATALOGUE, lambda *_: ENV, registry, lock_records=lambda _: {"pkg": CODE}))


@pytest.fixture(autouse=True)
def _packaged() -> Iterator[None]:
    previous = _use(REGISTRY)
    yield
    use_packaged(previous)


HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")


def _plan(config: RunConfig | None = None, **params: object) -> Plan:
    call = TaskCall.model_validate({"task": TASK.name, "inputs": {}, "params": params}, context={"registry": REGISTRY})
    records = from_records([{"id": "r", "inputs": {"text": "x"}}])
    return plan(call, records, config=config, hardware=HOST)


def _call(**params: object) -> Call:
    model = ResolvedModel(ref=ModelRef.parse(MAIN), identity=COMMIT, license=CATALOGUE.entry("org/main").license)
    return Call(task=TASK, params=_Params.model_validate(params), inputs={}, model=model)


def test_a_worker_is_given_each_companion_at_its_pin() -> None:
    """The init holds each role's source, id and identity, whatever the params; a backend with none has no such key."""
    assert worker_init(BACKEND, _call().model, "cpu")["companions"] == {
        "encoder": {"source": "url", "id": ADDRESS, "identity": DIGEST},
        "aligner": {"source": "hf", "id": "org/aligner", "identity": COMMIT},
    }
    alone = BACKEND.model_copy(update={"companions": ()})
    assert "companions" not in worker_init(alone, _call().model, "cpu")


def test_a_plan_names_the_companions_its_calls_run_with_their_licenses() -> None:
    """A node's licenses, its explanation and the plan's models have the companions of its params, and no other."""
    timed, plain = _plan(), _plan(times=False)
    licenses = {k: v.expression for k, v in timed.placement.licenses[CALL_NODE].records.items() if v is not None}
    assert licenses == {
        f"env of backend {TASK.name}/b": "MIT",
        f"model {MAIN}": "MIT",
        f"model {ENCODER}": "MIT",
        f"model {ALIGNER}": RESTRICTED,
    }
    assert ALIGNER in timed.explain() and ALIGNER not in plain.explain()
    assert [str(r) for r in timed.model_refs()] == sorted([MAIN, ALIGNER, ENCODER])
    assert [str(r) for r in plain.model_refs()] == sorted([MAIN, ENCODER])


def test_a_companions_license_is_refused_as_the_models_is() -> None:
    """A policy refuses the plan and the call that would run the companion, and neither that does not."""
    with pytest.raises(LicenseRefused, match=f"{ALIGNER}.*{RESTRICTED}"):
        _plan(NON_COMMERCIAL)
    with pytest.raises(LicenseRefused, match=f"{ALIGNER}.*{RESTRICTED}"):
        code_license(NON_COMMERCIAL, PLACED, _call())
    assert _plan(NON_COMMERCIAL, times=False)
    assert code_license(NON_COMMERCIAL, PLACED, _call(times=False)) is not None


def test_a_companion_the_catalogue_lacks_has_an_unknown_license() -> None:
    """At another commit than the catalogue's, the record is None, never another commit's license."""
    moved = BACKEND.model_copy(update={"companions": (Companion(role="aligner", model=f"org/aligner@{'c' * 40}"),)})
    registry = Registry()
    registry.add_task(TASK)
    registry.add_backend(moved)
    _use(registry)
    assert _plan().placement.licenses[CALL_NODE].records[f"model org/aligner@{'c' * 40}"] is None


def test_a_result_records_the_companions_its_call_ran() -> None:
    """The execution context names each by role and commit; it is not part of the context's fingerprint."""

    def context(**params: object) -> Any:  # noqa: ANN401 - an ExecutionContext
        return job_context(PLACED, ENV, None, ExecutionProfile.load(), _call(**params), None, None)

    timed, plain = context(), context(times=False)
    assert dict(timed.companions) == {**OTHERS, "aligner": ALIGNER} and dict(plain.companions) == OTHERS
    assert timed.fingerprint() == plain.fingerprint()
    assert context_record(timed)["companions"] == {**OTHERS, "aligner": ALIGNER}


def test_a_lineage_names_the_companions_of_each_result() -> None:
    """The line of an entry gives the model, then each companion."""
    context = job_context(PLACED, ENV, None, ExecutionProfile.load(), _call(), None, None)
    call = CallIdentity(
        task=TASK.name,
        task_version="1",
        backend="b",
        backend_version="1",
        model=_call().model.key_identity(),  # type: ignore[union-attr]
        params={},
        backend_params={},
    )
    now = datetime.now(timezone.utc)
    stored = Stored(EntryAddress(checksum="n-" + "1" * 64, fingerprint="2" * 64), "output:3", "4")
    node = EntryNode(stored, call, context, "plan:" + "0" * 64, "a", "n", (), now, now)
    assert f"with org/main@{COMMIT[:12]}, encoder {ADDRESS}@{DIGEST[:12]}, aligner org/aligner@{COMMIT[:12]}" in str(
        Lineage((node,))
    )
