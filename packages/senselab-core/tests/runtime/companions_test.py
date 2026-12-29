"""What reads a backend's companions: a worker's init, a plan and its licenses, a result's record and its lineage."""

import dataclasses
import platform
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import senselab_core.runtime.fake_backend as fake
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.identity import CallIdentity, ExecutionContext, ModelRef, ResolvedModel
from senselab_core.kernel.variations import DIFFERED, MAY_DIFFER, Variation
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, host_hardware, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.ancestry import EntryNode, Lineage
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.executor import EntryAddress, Stored
from senselab_core.runtime.execution.job import job_context, licenses_of
from senselab_core.runtime.execution.workers import worker_init
from senselab_core.runtime.hardware import HardwareInfo, cpu_record
from senselab_core.runtime.keys import Call, Placement
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, license_record
from senselab_core.runtime.planner import CALL_NODE, Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile, UnlistedSource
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
    "format: catalogue@2.4\nentries:\n"
    + _entry("org/main", COMMIT, "MIT", f"[{TASK.name}]")
    + _entry("org/aligner", COMMIT, RESTRICTED)
    + _entry(ADDRESS, DIGEST, "MIT")
)
ALIGNER_ALLOWED = RunConfig(licenses=LicensePolicy(accept=frozenset({"org/aligner"})))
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


def _task_call(inputs: dict[str, object] | None = None, **params: object) -> TaskCall:
    given = {"task": TASK.name, "inputs": {"text": "x"} if inputs is None else inputs, "params": params}
    return TaskCall.model_validate(given, context={"registry": REGISTRY})


def _plan(config: RunConfig | None = None, *, profile: ExecutionProfile | None = None, **params: object) -> Plan:
    records = from_records([{"id": "r", "inputs": {"text": "x"}}])
    return plan(_task_call({}, **params), records, config=config, execution=profile, hardware=HOST)


def _call(**params: object) -> Call:
    model = ResolvedModel(ref=ModelRef.parse(MAIN), identity=COMMIT, license=CATALOGUE.entry("org/main").license)
    return Call(task=TASK, params=_Params.model_validate(params), inputs={}, model=model)


def test_a_worker_is_given_each_companion_at_its_pin() -> None:
    """The init holds each role's source, id and identity, whatever the params; a backend with none has no such key."""
    assert worker_init(BACKEND, _call().model, "cpu")["companions"] == {
        "encoder": {"source": "url", "id": ADDRESS, "identity": DIGEST},
        "aligner": {"source": "hf", "id": "org/aligner", "identity": COMMIT},
    }
    unnamed = BACKEND.model_copy(update={"models": (), "precision": {}})
    assert set(worker_init(unnamed, None, "cpu")["companions"]) == {"encoder", "aligner"}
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
    assert [(m.role, str(m.ref)) for m in timed.model_refs()] == [
        (None, MAIN),
        ("encoder", ENCODER),
        ("aligner", ALIGNER),
    ]
    assert [m.role for m in plain.model_refs()] == [None, "encoder"]
    assert {(m.node, m.task, m.backend) for m in timed.model_refs()} == {(CALL_NODE, TASK.name, "b")}


def test_a_placement_written_before_companions_were_recorded_says_so() -> None:
    """A list of its models would leave out those it does not know of."""
    made = _plan()
    nodes = {n: p.model_copy(update={"companions": None}) for n, p in made.placement.nodes.items()}
    older = dataclasses.replace(made, placement=made.placement.model_copy(update={"nodes": nodes}))
    with pytest.raises(ValueError, match="companion models not recorded"):
        older.model_refs()


@pytest.mark.parametrize("recorded", [None, {}, {"encoder": ENCODER}], ids=["not_recorded", "none", "one_fewer"])
def test_a_plan_made_before_a_companion_was_declared_is_refused(
    recorded: dict[str, str] | None, tmp_path: Path
) -> None:
    """Its results would name a companion that the plan's own record does not."""
    made = _plan(ALIGNER_ALLOWED)
    nodes = {n: p.model_copy(update={"companions": recorded}) for n, p in made.placement.nodes.items()}
    older = dataclasses.replace(made, placement=made.placement.model_copy(update={"nodes": nodes}))
    with pytest.raises(
        ValueError, match="loads the companion models .*org/aligner.*plan the run again over the same store"
    ):
        older.run(store=tmp_path / "store").wait(60)


def _with(*companions: Companion) -> None:
    registry = Registry()
    registry.add_task(TASK)
    registry.add_backend(BACKEND.model_copy(update={"companions": companions}))
    _use(registry)


def test_a_plans_models_are_those_it_was_made_with() -> None:
    """A plan made before a backend moved its companion still lists the companion it was planned and licensed with."""
    made = _plan()
    _with(Companion(role="aligner", model=f"org/aligner@{'c' * 40}"))
    assert ALIGNER in {str(m.ref) for m in made.model_refs()}
    assert {str(m.ref) for m in _plan().model_refs()} == {MAIN, f"org/aligner@{'c' * 40}"}


NAMED = rf"'aligner', a companion model backend 'b' of '{TASK.name}' loads by itself: model"


def test_a_companion_from_a_source_the_profile_does_not_list_is_refused() -> None:
    """The allowlist is asked of each companion the call runs, a URL by its host; the default lists the catalogue's."""
    default = ExecutionProfile.load()
    assert _plan(profile=default)

    def listing(*sources: str) -> ExecutionProfile:
        return default.model_copy(update={"model_sources": sources})

    assert _plan(profile=listing("org", "example.org"))
    with pytest.raises(UnlistedSource, match=r"'encoder', a companion model .*w\.pt' is from 'example\.org'"):
        _plan(profile=listing("org"))
    _with(Companion(role="aligner", model=f"other/aligner@{COMMIT}"))
    with pytest.raises(UnlistedSource, match=f"{NAMED} 'other/aligner' is from 'other'"):
        _plan(profile=listing("org"))
    with pytest.raises(UnlistedSource, match=NAMED):
        call(_task_call(), profile=listing("org"))


def test_a_file_of_a_package_is_from_no_source_to_list() -> None:
    """It comes with the backend's env, so the allowlist says nothing of it."""
    _with(Companion(role="pitch", model=f"package:torchx==1.0/torchx/w.pt#sha256={DIGEST}"))
    assert _plan(profile=ExecutionProfile.load().model_copy(update={"model_sources": ("org",)}))


def test_a_companions_license_is_refused_as_the_models_is(tmp_path: Path) -> None:
    """The plan names the refused companion, and running it or its call is refused; one without it runs."""
    refused = f"{NAMED} {ALIGNER} has non-commercial terms: license {RESTRICTED}"
    planned = _plan()
    assert [r.name for r in planned.refusals] == ["org/aligner"] and refused.split("model ")[1] in planned.explain()
    with pytest.raises(LicenseRefused, match=f"node '{CALL_NODE}': {refused}"):
        planned.run(store=tmp_path / "store")
    assert not (tmp_path / "store").exists()
    with pytest.raises(LicenseRefused, match=refused):
        call(_task_call())
    with pytest.raises(LicenseRefused, match=refused):
        licenses_of(RunConfig(), PLACED, _call())
    assert not _plan(times=False).refusals and not _plan(ALIGNER_ALLOWED).refusals
    assert not licenses_of(RunConfig(), PLACED, _call(times=False))[1]
    assert licenses_of(ALIGNER_ALLOWED, PLACED, _call())[1] == {"org/aligner": "org/aligner"}


def test_a_companion_the_catalogue_lacks_has_an_unknown_license() -> None:
    """At another commit than the catalogue's, the record is None, never another commit's license."""
    _with(Companion(role="aligner", model=f"org/aligner@{'c' * 40}"))
    assert _plan().placement.licenses[CALL_NODE].records[f"model org/aligner@{'c' * 40}"] is None


def test_a_result_records_the_companions_its_call_ran() -> None:
    """The execution context names each by role and commit; it is not part of the context's fingerprint."""

    def context(**params: object) -> Any:  # noqa: ANN401 - an ExecutionContext
        return job_context(PLACED, ENV, None, ExecutionProfile.load(), _call(**params), None, None)

    timed, plain = context(), context(times=False)
    assert dict(timed.companions) == {**OTHERS, "aligner": ALIGNER} and dict(plain.companions) == OTHERS
    assert timed.fingerprint() == plain.fingerprint()
    assert context_record(timed)["companions"] == {**OTHERS, "aligner": ALIGNER}
    stored = {k: v for k, v in timed.model_dump(mode="json").items() if k != "companions"}
    assert ExecutionContext.model_validate(stored).companions is None


def test_a_result_records_the_processor_it_was_computed_on() -> None:
    """The context of a job that runs here has it; one made where a job is submitted, or an older record, has None."""

    def context(declared: bool) -> ExecutionContext:
        return job_context(PLACED, ENV, None, ExecutionProfile.load(), _call(), None, None, declared=declared)

    here = context(declared=False)
    assert context_record(here)["cpu"] == cpu_record(host_hardware().cpu) and context(declared=True).cpu is None
    stored = {k: v for k, v in here.model_dump(mode="json").items() if k != "cpu"}
    assert ExecutionContext.model_validate(stored).cpu is None


@pytest.mark.parametrize(
    ("device", "steady", "said"),
    [
        ("cuda:0", False, DIFFERED),
        ("cuda:0", True, None),
        ("mps", False, MAY_DIFFER),
        ("mps", True, MAY_DIFFER),
        ("cpu", False, None),
    ],
)
def test_a_result_says_whether_another_run_may_differ(device: str, steady: bool, said: str | None) -> None:
    """It is what the backend declares for the device kind and the params of the call: measured, or not."""

    class Steady(BackendParams):
        steady: bool = True

    kinds = ("cuda", "mps", "cpu")
    backend = BackendSpec.model_validate(
        {
            **{n: getattr(BACKEND, n) for n in BackendSpec.model_fields},
            "devices": kinds,
            "precision": dict.fromkeys(kinds, "float32"),
            "params": Steady,
            "varies": (Variation(on="cuda", measured="2 of 3", when={"steady": (False,)}), Variation(on="mps")),
        }
    )
    placed = Placement(backend=backend, backend_params=Steady(steady=steady), device=device)
    context = job_context(placed, ENV, None, ExecutionProfile.load(), _call(), None, None, declared=True)
    assert context.reproducibility == said and context_record(context)["reproducibility"] == said


@pytest.mark.parametrize(
    ("variation", "error"),
    [
        (Variation(on="cuda"), r"varies names \['cuda'\]"),
        (Variation(on="mps", when={"steady": (False,)}), r"varies with \['steady'\]"),
    ],
    ids=["device", "param"],
)
def test_a_backend_varies_on_a_device_and_with_a_param_it_has(variation: Variation, error: str) -> None:
    """Another one is refused with the declaration."""
    fields = {n: getattr(BACKEND, n) for n in BackendSpec.model_fields}
    kinds = {"devices": ("mps", "cpu"), "precision": {"mps": "float32", "cpu": "float32"}}
    with pytest.raises(ValueError, match=error):
        BackendSpec.model_validate({**fields, **kinds, "varies": (variation,)})


def test_a_lineage_names_the_companions_of_each_result() -> None:
    """The line of an entry gives the model, then each companion, and says so of a record made before they were held."""
    context = job_context(PLACED, ENV, None, ExecutionProfile.load(), _call(), None, None)
    made_of = CallIdentity(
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

    def told(companions: object) -> str:
        made = context.model_copy(update={"companions": companions})
        return str(Lineage((EntryNode(stored, made_of, made, "plan:" + "0" * 64, "a", "n", (), now, now),)))

    main = f"with org/main@{COMMIT[:12]}"
    companions = f"{main}, encoder {ADDRESS}@{DIGEST[:12]}, aligner org/aligner@{COMMIT[:12]}, node"
    assert companions in told(context.companions)
    assert f"{main}, companion models not recorded, node" in told(None) and f"{main}, node" in told({})
