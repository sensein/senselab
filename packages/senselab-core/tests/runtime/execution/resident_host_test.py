"""A host backend's state is resident in pydra's `ResidentSet` alone: measured by its bytes, released on close."""

import ast
import gc
import sys
import types
from pathlib import Path

import pytest
from backends import sized_backend_fixture as sized
from pool_stack_fixture import host_env, registry, scoring
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime import host_worker
from senselab_core.runtime.call import host_hardware
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing import pools
from senselab_core.testing.pools import evict_one_of_two
from senselab_core.vendor.pydra.engine.resident import Footprint, MeasureFailed, ResidentKey, ResidentSet
from senselab_core.vendor.pydra.utils.digest import digest
from senselab_core.vendor.pydra.workers.pool import fit
from senselab_core.vendor.pydra.workers.pool.calibration import Gpu, HardwareClass
from senselab_core.vendor.pydra.workers.pool.worker import check_hardware

pytestmark = pytest.mark.logic

SIZED = "backends.sized_backend_fixture"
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
    return Loader(backend, host_env(backend, profile, device), model, device, profile).spec


def _rss(monkeypatch: pytest.MonkeyPatch, readings: list[int | None]) -> None:
    """Make each read of this process's resident bytes return the next of `readings`."""
    given = iter(readings)
    monkeypatch.setattr(host_worker, "process_rss", lambda pid: next(given))  # noqa: ARG005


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


def test_a_cpu_footprint_is_the_resident_bytes_the_load_added() -> None:
    """On cpu the host bytes are what the load added to this process's resident bytes, never under `state_bytes`."""
    provider = SenselabHost()
    with pytest.MonkeyPatch.context() as patch:
        _rss(patch, [100, 150])
        assert provider.measure(provider.load(_spec("a"), None)) == Footprint(host=50)
        _rss(patch, [100, 101])
        assert provider.measure(provider.load(_spec("a"), None)) == Footprint(host=7)
        _rss(patch, [None, None])
        assert provider.measure(provider.load(_spec("a"), None)) == Footprint(host=7)


def test_a_cuda_footprint_is_the_device_memory_the_load_reserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """On cuda the device bytes are what the load added to torch's reserved bytes; the host bytes are `state_bytes`."""
    _torch(monkeypatch, [1000, 1900])
    provider = SenselabHost()
    assert provider.measure(provider.load(_spec("a", "cuda:0"), None)) == Footprint(host=7, device=900)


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
            "key": ["a:backends.sized_backend_fixture@1", "a" * 40, "cuda:0", "default"],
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


def test_two_models_over_a_budget_that_fits_one_evict_each_other() -> None:
    """`evict_one_of_two` warms each load path, then the second load evicts the first, and its reload the second."""
    found = evict_one_of_two(SenselabHost(), [_spec("a", "cuda:0"), _spec("b", "cuda:0")], 1.5)
    assert (found["charged_device_bytes"], found["budget_device_bytes"]) == (7, 10)
    assert (found["resident_after_second"], found["resident_after_reload"]) == (["1"], ["0"])
    assert _live() == [False] * 5


def test_evict_one_of_two_reads_torchs_allocated_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """With CUDA in use, the record carries torch's allocated bytes with one model resident and after the eviction."""
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: None,
        memory_allocated=lambda: 7 * sum(_live()),
        memory_reserved=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    found = evict_one_of_two(SenselabHost(), [_spec("a", "cuda:0"), _spec("b", "cuda:0")], 1.5)
    assert (found["one_model_allocated"], found["after_eviction_allocated"]) == (7, 7)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, "expandable_segments:True"),
        ("max_split_size_mb:128", "max_split_size_mb:128,expandable_segments:True"),
        ("expandable_segments:False", "expandable_segments:False"),
        ("max_split_size_mb:64, expandable_segments:False", "max_split_size_mb:64, expandable_segments:False"),
    ],
)
def test_expandable_segments_is_added_unless_the_user_sets_it(given: str | None, expected: str) -> None:
    """The allocator option is appended to a user's `PYTORCH_CUDA_ALLOC_CONF`; their own `expandable_segments` wins."""
    conf = pools.ALLOCATOR_CONF
    environ = {} if given is None else {conf: given}
    pools.with_expandable_segments(environ)
    assert environ == {conf: expected}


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
    """With CUDA in use, `close` empties torch's allocator cache once, after the state is released."""
    emptied: list[bool] = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: emptied.append(_live() == [False]),
        memory_reserved=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    provider = SenselabHost()
    model = provider.load(_spec("a"), None)
    provider.close(model)
    provider.close(model)
    assert emptied == [True]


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


def test_a_gpu_class_budgets_the_device_memory_its_worker_sees() -> None:
    """A cuda class declares no device memory, so its worker's resident budget is the memory of the card it sees."""
    gpu = {c.name: c for c in warm.worker_classes(PROFILE)}["gpu"]
    seen = check_hardware(gpu, HardwareClass("cuda", (Gpu("NVIDIA H100 80GB HBM3", 80 * 2**30),), 8))
    assert (gpu.gpu_mem, seen.gpu_mem) == (None, 80 * 2**30)


CLUSTER = next(p for p in Path(__file__).resolve().parents if p.name == "packages") / (
    "senselab-core/tests/data/profiles/cluster.yaml"
)


def test_a_non_local_class_without_memory_is_refused() -> None:
    """A Slurm class that states no memory has no host budget a worker could read, so its pool is refused."""
    unstated = ExecutionProfile.load(CLUSTER, {"resource_classes": {"cpu": {"mem_bytes": None}}})
    with pytest.raises(warm.ClassMemoryUnstated, match=r"resource_classes\.cpu\.mem_bytes"):
        warm.worker_classes(unstated)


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
