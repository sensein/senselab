"""A host backend's state is resident in pydra's `ResidentSet` alone: measured by its bytes, released on close."""

import ast
import gc
import subprocess
import sys
import types
from pathlib import Path

import pytest
from backends import sized_backend_fixture as sized
from pool_stack_fixture import host_env, packaged, registry, scoring
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime import host_worker
from senselab_core.runtime.call import TaskCall, host_hardware
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.providers import HostState, Loader, SenselabHost
from senselab_core.runtime.execution.warm import ALLOC_CONFS
from senselab_core.runtime.execution.workers import WorkerLoadFailed
from senselab_core.runtime.launch import OPT_OUTS
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing import pools
from senselab_core.testing.pools import Served, served
from senselab_core.vendor.pydra.engine.resident import Footprint, MeasureFailed, ResidentKey, ResidentSet
from senselab_core.vendor.pydra.utils.digest import digest
from senselab_core.vendor.pydra.workers.pool import fit
from senselab_core.vendor.pydra.workers.pool.calibration import Gpu, HardwareClass
from senselab_core.vendor.pydra.workers.pool.substrate import ExternalSubstrate
from senselab_core.vendor.pydra.workers.pool.worker import EXIT_HARDWARE, WrongHardware, check_hardware

pytestmark = pytest.mark.logic

SIZED = "backends.sized_backend_fixture"
STATELESS = "backends.stateless_backend_fixture"
PROFILE = ExecutionProfile.load()
RETRIED = ExecutionProfile.load("laptop", {"retry": {"attempts": 5, "first_backoff_s": 1.0}})
MODEL = ResolvedModel(ref=ModelRef.parse(f"org/m@{'a' * 40}"), identity="a" * 40)
SRC = Path(__file__).resolve().parents[3] / "src" / "senselab_core"


@pytest.fixture(autouse=True)
def _sized() -> None:
    sized.SIZE[:] = [7]
    sized.LOADED.clear()


def _spec(
    name: str,
    device: str = "cpu",
    *,
    task: str | None = None,
    model: ResolvedModel | None = None,
    profile: ExecutionProfile = PROFILE,
) -> dict[str, object]:
    served = scoring(f"resident_host_test.{task or name}")
    backend = registry(served, worker=SIZED, name=name).backends(served.name)[0]
    backend = backend.model_copy(
        update={"devices": ("cuda", "cpu"), "precision": {"cuda": "float16", "cpu": "float32"}}
    )
    return Loader(backend, host_env(backend, profile, device), model, device, profile).spec


def _reading(readings: list[int | None]) -> SenselabHost:
    """Return a host provider whose reads of this process's resident bytes return `readings` in turn."""
    given = iter(readings)
    return SenselabHost(resident_bytes=lambda: next(given))


def _torch(monkeypatch: pytest.MonkeyPatch, reserved: list[int]) -> None:
    """Install a torch whose CUDA is in use, each `memory_reserved` read the next of `reserved`."""
    given = iter(reserved)
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: None,
        memory_reserved=lambda: next(given),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


def _get(rs: ResidentSet, provider: SenselabHost, name: str) -> None:
    """Take model `name` from `rs` as pydra's `bound` does, and release it."""
    spec, key = _spec(name), ResidentKey("provider", provider.name, name)
    rs.get(
        key,
        lambda: provider.load(spec, None),
        close=provider.close,
        measure=provider.measure,
    )
    rs.release(key)


def _live() -> list[bool]:
    gc.collect()
    return [ref() is not None for ref in sized.LOADED]


def test_a_loader_gives_its_backend_the_dtype_declared_for_the_device_only_with_a_model() -> None:
    """`init` names the dtype the backend declares for the device's kind beside the model, and none without one."""
    placed = (("cuda:0", MODEL), ("cpu", MODEL), ("cpu", None))
    states = [HostState.of(_spec("a", device, model=model)) for device, model in placed]
    assert [state.init.get("dtype") for state in states] == ["float16", "float32", None]
    assert [state.key[3] for state in states] == ["float16", "float32", "none"]


def test_a_cpu_footprint_is_the_resident_bytes_the_load_added() -> None:
    """On cpu the host bytes are what the load added to this process's resident bytes, never under `state_bytes`."""
    cases: list[tuple[list[int | None], int]] = [([100, 150], 50), ([100, 101], 7), ([None, None], 7)]
    for readings, expected in cases:
        provider = _reading(readings)
        assert provider.measure(provider.load(_spec("a"), None)) == Footprint(host=expected)


def test_a_cuda_footprint_is_the_device_memory_the_load_reserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """On cuda the device bytes are the load's reserved growth, at least `state_bytes`; the host its RSS growth."""
    _torch(monkeypatch, [1000, 1900, 1000, 1003])
    provider = _reading([100, 130, 100, 100])
    assert provider.measure(provider.load(_spec("a", "cuda:0"), None)) == Footprint(host=30, device=900)
    assert provider.measure(provider.load(_spec("a", "cuda:0"), None)) == Footprint(host=0, device=7)


def test_a_state_holding_a_model_needs_its_modules_state_bytes() -> None:
    """A model-holding state whose module defines no `state_bytes` fails its load; without a model it counts 0."""
    key = ["stateless", "a" * 40, "cpu", "float32"]
    model = {"source": "hf", "id": "org/m", "identity": "a" * 40}
    with pytest.raises(WorkerLoadFailed, match="state_bytes"):
        SenselabHost().load({"host": {"module": STATELESS, "key": key, "model": model}}, None)
    provider = SenselabHost()
    worker = provider.load({"host": {"module": STATELESS, "key": key, "model": None}}, None).worker
    assert isinstance(worker, host_worker.HostWorker) and worker.state_bytes() == 0


@pytest.mark.parametrize("provider", ["SenselabHost", "SenselabWorker"])
def test_a_load_registers_the_digests_a_job_is_checked_by(provider: str) -> None:
    """In a pool worker's own process a load registers them, so an accepted `Absent` keeps its submitted digest."""
    code = f"""
import contextlib
from senselab_core.runtime.execution import providers
from senselab_core.vendor.pydra.engine.absent import Absent
from senselab_core.vendor.pydra.utils.digest import digest
with contextlib.suppress(ValueError):
    providers.{provider}().load({{}}, None)
print(digest(Absent("content:no-audio")))
"""
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    assert ran.stdout.startswith("senselab_content@1:")


def test_one_state_serves_every_task_and_profile_on_one_backend_code_model_and_device() -> None:
    """Jobs of two tasks under two profiles on one backend code and model share one residency; a device splits it."""
    specs = [
        _spec("a", "cuda:0", task=task, model=MODEL, profile=profile)
        for task in ("one", "two")
        for profile in (PROFILE, RETRIED)
    ]
    assert len({digest(spec) for spec in specs}) == 1
    assert digest(_spec("a", "cuda:1", model=MODEL)) != digest(specs[0])
    provider, rs = SenselabHost(), ResidentSet()
    for spec in specs:
        key = ResidentKey("provider", provider.name, digest(spec))
        rs.get(key, lambda spec=spec: provider.load(spec, None), close=provider.close, measure=provider.measure)
        rs.release(key)
    assert len(rs.keys()) == 1 and _live() == [True]


def test_a_host_spec_carries_only_the_states_identity() -> None:
    """A host job's provided spec names the backend module, the key and the model; no profile, env or task."""
    spec = _spec("a", "cuda:0", model=MODEL)
    assert spec == {
        "host": {
            "module": SIZED,
            "key": ["a:backends.sized_backend_fixture@1", "a" * 40, "cuda:0", "float16"],
            "model": {"source": "hf", "id": "org/m", "identity": "a" * 40},
        }
    }


@pytest.mark.parametrize(
    "spec",
    [{}, {"loader": {}}, {"host": {"module": SIZED}}, {"host": {"module": SIZED, "key": 7, "model": None}}],
)
def test_a_spec_naming_no_host_state_is_refused(spec: dict[str, object]) -> None:
    """A spec without a host module, key and model is refused before anything loads."""
    with pytest.raises(ValueError, match="no host state"):
        SenselabHost().load(spec, None)
    assert sized.LOADED == []


STATE = 2**30  # invariant: one model's bytes, far above what loading the fixture's state adds to resident bytes
CAPPED = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 3 * STATE // 2, "max_workers": 1}},
        "pool": {
            "poll_s": 0.05,
            "first_poll_s": 0.05,
            "quantum_items": 8,
            "quantum_s": 60,
            "idle_polls": pools.NEVER_IDLE,
        },
        "lease": {"stale_after_s": 4.0, "renew_fraction": 0.2, "attribute_delay_s": 0, "wait_s": 10.0},
    },
)
"""The laptop profile with fast polls, its one class granted one and a half models: one fits, two do not.

Its worker never idles out, so one worker serves every step however long the steps are apart.
"""
TASKS = (
    scoring("resident_host_test.zero"),
    TaskSpec(
        name="resident_host_test.one",
        version="1",
        kind="transform",
        inputs={"note": "json"},
        outputs={"value": "sha256"},
        params=TaskParams,
    ),
)


def _cycles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cycles: int) -> dict[str, object]:
    """Run `resident_cycles` of two host models, one per task, on the capped class, torch faked."""
    sized.SIZE[:] = [STATE]
    counted = lambda: STATE * sum(_live())  # noqa: E731 - the bytes torch holds: one model per live state
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: None,
        memory_allocated=counted,
        memory_reserved=counted,
        reset_peak_memory_stats=lambda: None,
        max_memory_reserved=counted,
        max_memory_allocated=counted,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))

    def step_call(model: int, step: int) -> TaskCall:
        port = next(iter(TASKS[model].inputs))
        return TaskCall.model_validate({"task": TASKS[model].name, "inputs": {port: f"step {step}"}})

    found = registry(*TASKS, worker=SIZED, name="a")
    with packaged(found, tmp_path / "cache"), served(tmp_path, CAPPED, memory=lambda: (0, 0)) as (session, pool):
        return pools.resident_cycles(session, pool, step_call, cycles)


def test_two_models_on_a_pool_class_granted_one_evict_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the pool's class each load evicts the other model, whose state dies; nothing accumulates."""
    record = _cycles(tmp_path, monkeypatch, 3)
    verdict = pools.resident_verdict(record, [STATE, STATE])
    assert verdict == dict.fromkeys(verdict, True)
    assert record["solo"] == {"resident": 1, "previous_dead": None, "allocated": STATE, "reserved": STATE}


def test_a_state_kept_past_its_eviction_fails_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A backend that keeps each state it loads leaves model 0 alive and allocated bytes growing: the verdict fails."""
    kept: list[object] = []
    load = sized.load

    def keeping(init: dict[str, object]) -> object:
        kept.append(load(init))
        return kept[-1]

    monkeypatch.setattr(sized, "load", keeping)
    verdict = pools.resident_verdict(_cycles(tmp_path, monkeypatch, 3), [STATE, STATE])
    assert not verdict["model 0's state is dead after each eviction"]
    assert not verdict["allocated after each eviction is model 1 alone's, within half a model"]
    assert not verdict["allocated does not grow with the rounds"]


SEGMENT = pools.LARGE_SEGMENT


@pytest.mark.parametrize(
    ("reserved", "grows"),
    [
        ([9 * SEGMENT] * 4, False),
        ([9 * SEGMENT, 12 * SEGMENT, 10 * SEGMENT, 11 * SEGMENT], False),
        ([9 * SEGMENT] * 3 + [10 * SEGMENT - 1], False),
        ([9 * SEGMENT] * 3 + [10 * SEGMENT + 1], True),
        ([9 * SEGMENT], True),
    ],
)
def test_reserved_bytes_grow_when_the_later_rounds_reserve_a_segment_more(reserved: list[int], grows: bool) -> None:
    """Later rounds reserving over a large segment above the earlier half's most grow; one round cannot tell."""
    rounds = [
        {"first_resident": 1, "resident": 1, "previous_dead": True, "allocated": 7, "reserved": r} for r in reserved
    ]
    verdict = pools.resident_verdict({"solo": {"allocated": 7}, "cycles": rounds, "workers": 1}, [10, 10])
    assert verdict["reserved does not grow with the rounds"] is not grows


def test_close_releases_what_load_started() -> None:
    """After `close` the state is unreachable, and the model refuses a request."""
    provider = SenselabHost()
    model = provider.load(_spec("a"), None)
    provider.close(model)
    assert _live() == [False]
    with pytest.raises(host_worker.HostWorkerClosed):
        model.run([{"id": "x", "inputs": {}}], {})


def test_a_backend_whose_state_is_none_answers_until_closed() -> None:
    """A backend that loads no state (None) answers requests and counts 0 bytes; only `close` ends it."""
    worker = host_worker.HostWorker(
        "backends.stateless_backend_fixture",
        init={},
        size_of=lambda _: 0,
    )
    assert worker.run([{"id": "x", "inputs": {}}], {})[0]["outputs"] == {"value": "x"}
    assert worker.state_bytes() == 0
    worker.close()
    with pytest.raises(host_worker.HostWorkerClosed):
        worker.run([{"id": "x", "inputs": {}}], {})


def test_close_returns_the_device_memory_torch_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """With CUDA in use, a load empties torch's allocator cache before its backend loads, and `close` once after."""
    emptied: list[list[bool]] = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: emptied.append(_live()),
        memory_reserved=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    provider = SenselabHost()
    first = provider.load(_spec("a"), None)
    second = provider.load(_spec("b"), None)
    provider.close(first)
    provider.close(first)
    assert emptied == [[], [True], [False, True]]
    provider.close(second)


def test_evicting_a_host_model_releases_its_state() -> None:
    """A budget that fits one model: loading the second evicts the first, whose state is then released."""
    provider, rs = SenselabHost(), ResidentSet(host_budget=10)
    _get(rs, provider, "a")
    _get(rs, provider, "b")
    assert [k.spec for k in rs.keys()] == ["b"]
    assert _live() == [False, True]


def test_budget_evicts_least_recently_used() -> None:
    """A budget that fits two: the least recently used model is the one a third evicts."""
    provider, rs = SenselabHost(), ResidentSet(host_budget=14)
    for name in ("a", "b", "a", "c"):
        _get(rs, provider, name)
    assert [k.spec for k in rs.keys()] == ["a", "c"]
    assert _live() == [True, False, True]


@pytest.mark.parametrize("size", [-1, 1.5, None])
def test_a_bad_state_size_fails_the_load_and_releases_the_state(size: object) -> None:
    """A `state_bytes` that is not a non-negative int fails the load as pydra's `MeasureFailed`; nothing stays."""
    sized.SIZE[:] = [size]
    provider, rs = SenselabHost(), ResidentSet(host_budget=10)
    with pytest.raises(MeasureFailed, match="state_bytes"):
        _get(rs, provider, "a")
    assert rs.keys() == [] and _live() == [False]


def test_no_second_cache_holds_host_state() -> None:
    """No senselab-core module outside the vendored pydra imports a model cache, or keeps a process cache."""
    importers = []
    for path in SRC.rglob("*.py"):
        if "vendor" in path.relative_to(SRC).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and any(a.name == "ModelCache" for a in node.names):
                importers.append(path.relative_to(SRC).as_posix())
    assert importers == []
    from senselab_core.runtime.execution import workers  # noqa: PLC0415 - read for what it no longer defines

    assert [n for n in ("process_cache", "release_process_caches", "_CACHES") if hasattr(workers, n)] == []


def test_a_local_class_without_memory_budgets_the_hosts() -> None:
    """A local class that states no memory is granted the host's, which the pool budgets from; a stated one stays."""
    stated = ExecutionProfile.load("laptop", {"resource_classes": {"cpu": {"device": "cpu", "mem_bytes": 2**30}}})
    host = host_hardware(PROFILE.sizing.device_query_s).memory_bytes
    assert {c.name: c.mem for c in warm.worker_classes(PROFILE)}["cpu"] == host
    assert {c.name: c.mem for c in warm.worker_classes(stated)}["cpu"] == 2**30


def test_the_workers_of_an_offline_run_are_told_so() -> None:
    """A host backend loads its model in the pool worker, whose libraries would otherwise ask the Hub, and wait."""
    offline = PROFILE.model_copy(update={"network": "offline"})
    assert {c.env.get("HF_HUB_OFFLINE") for c in warm.worker_classes(offline)} == {"1"}
    assert {c.env.get("HF_HUB_OFFLINE") for c in warm.worker_classes(PROFILE)} == {None}


@pytest.mark.parametrize("where", ["laptop", "cluster"])
def test_every_pool_worker_runs_with_usage_reports_off(where: str) -> None:
    """A pool worker loads the host backends in its own process, so each class sets the variables, local or Slurm."""
    profile = PROFILE if where == "laptop" else ExecutionProfile.load(CLUSTER)
    classes = warm.worker_classes(profile)
    assert classes and all(OPT_OUTS.items() <= c.env.items() for c in classes)


def test_a_gpu_class_budgets_the_device_memory_its_worker_sees() -> None:
    """A cuda class declares no device memory, so its worker's resident budget is the memory of the card it sees."""
    gpu = {c.name: c for c in warm.worker_classes(PROFILE)}["gpu"]
    seen = check_hardware(gpu, HardwareClass("cuda", (Gpu("NVIDIA H100 80GB HBM3", 80 * 2**30),), 8))
    assert (gpu.gpu_mem, seen.gpu_mem) == (None, 80 * 2**30)


CLUSTER = next(p for p in Path(__file__).resolve().parents if p.name == "packages") / (
    "senselab-core/tests/data/profiles/cluster.yaml"
)


def test_non_local_class_requires_mem() -> None:
    """Every class requires its memory; a Slurm class that states none reads its allocation's share or is refused."""
    unstated = ExecutionProfile.load(CLUSTER, {"resource_classes": {"cpu": {"mem_bytes": None}}})
    cpu = {c.name: c for c in warm.worker_classes(unstated)}["cpu"]
    assert (cpu.mem, cpu.mem_required) == (None, True)
    assert check_hardware(cpu, HardwareClass("cpu", (), 4, 64 * 2**30), share=2).mem == 32 * 2**30
    with pytest.raises(WrongHardware, match="requires mem"):
        check_hardware(cpu, HardwareClass("cpu", (), 4, None), share=2)
    assert all(c.mem_required and c.mem is not None for c in warm.worker_classes(PROFILE))
    assert all(c.mem_required for c in warm.worker_classes(ExecutionProfile.load(CLUSTER)))


def test_a_worker_whose_allocation_sets_no_memory_exits_at_start(tmp_path: Path) -> None:
    """A worker of a class with no memory and an allocation stating none exits before it claims or loads anything."""
    unstated = ExecutionProfile.load(CLUSTER, {"resource_classes": {"cpu": {"mem_bytes": None}}})
    session = warm.PoolSession(unstated, tmp_path / "session", tmp_path / "store", substrate=ExternalSubstrate())
    pool = Served(session, hardware=lambda: HardwareClass("cpu", (), 4, None), memory=lambda: (None, None))
    try:
        pool.serve("cpu")
        pool.stop_watching()
        pool.threads[0].join(unstated.lease.wait_s)
    finally:
        session.close()
        pool.close()
    assert pool.codes == [EXIT_HARDWARE]
    assert sized.LOADED == []


NEW, OLD = ALLOC_CONFS
ON = "expandable_segments:True"


@pytest.mark.parametrize(
    ("given", "env"),
    [
        ({}, {NEW: ON, OLD: ON}),
        ({NEW: "", OLD: ""}, {NEW: ON, OLD: ON}),
        ({OLD: "max_split_size_mb:128"}, {OLD: "max_split_size_mb:128," + ON}),
        ({OLD: "expandable_segments:False"}, {}),
        ({OLD: "garbage_collection_threshold:0.6, expandable_segments:True"}, {}),
        ({NEW: "max_split_size_mb:512"}, {NEW: "max_split_size_mb:512," + ON}),
        ({NEW: "expandable_segments:False"}, {}),
        ({NEW: "max_split_size_mb:512", OLD: "expandable_segments:False"}, {NEW: "max_split_size_mb:512," + ON}),
    ],
)
def test_a_cuda_class_runs_its_workers_with_expandable_segments(
    monkeypatch: pytest.MonkeyPatch, given: dict[str, str], env: dict[str, str]
) -> None:
    """A host cuda class adds expandable segments to the allocator settings torch reads first, unless they set them."""
    for name in ALLOC_CONFS:
        monkeypatch.delenv(name, raising=False)
    for name, value in given.items():
        monkeypatch.setenv(name, value)
    classes = {c.name: c for c in warm.worker_classes(ExecutionProfile.load(CLUSTER))}
    assert {k: v for k, v in classes["gpu:h100"].env.items() if k in ALLOC_CONFS} == env
    assert not set(ALLOC_CONFS) & (set(classes["cpu"].env) | set(classes["svc:h100"].env))


@pytest.mark.parametrize("per_device", [1, 2])
def test_a_capped_gpu_class_budgets_each_worker_at_its_cap(per_device: int) -> None:
    """A cap is each worker's device grant: the class's device memory is the cap times the workers sharing a card."""
    capped = "gpu:h100"
    profile = ExecutionProfile.load(CLUSTER, {"resource_classes": {capped: {"workers_per_device": per_device}}})
    cap = profile.resource_classes[capped].memory_cap_bytes
    assert cap is not None
    classes = {c.name: c for c in warm.worker_classes(profile)}
    assert (classes[capped].gpu_mem, classes[capped].workers_per_device) == (cap * per_device, per_device)
    assert fit._grants(classes[capped])["device"] == cap
    assert classes["cpu"].gpu_mem is None


@pytest.mark.parametrize(
    ("allocated", "close", "grows"),
    [
        ([7, 7, 7, 7], True, False),
        ([7, 9, 8, 6], True, False),
        ([7, 7, 7, 13], False, True),
        ([7, 7, 11, 11], True, True),
    ],
)
def test_allocated_bytes_are_model_1_within_half_a_model_and_do_not_grow(
    allocated: list[int], close: bool, grows: bool
) -> None:
    """Allocated bytes within half the smaller model of model 1 alone pass; growth over the rounds fails on its own."""
    rounds = [
        {"first_resident": 1, "resident": 1, "previous_dead": True, "allocated": a * SEGMENT, "reserved": 9}
        for a in allocated
    ]
    verdict = pools.resident_verdict(
        {"solo": {"allocated": 7 * SEGMENT}, "cycles": rounds, "workers": 1}, [10 * SEGMENT, 12 * SEGMENT]
    )
    assert verdict["allocated after each eviction is model 1 alone's, within half a model"] is close
    assert verdict["allocated does not grow with the rounds"] is not grows
