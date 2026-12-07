"""A host backend's state is resident in pydra's `ResidentSet` alone: measured by its bytes, released on close."""

import ast
import gc
import sys
import types
from pathlib import Path

import pytest
from backends import sized_backend_fixture as sized
from pool_stack_fixture import host_env, registry, scoring
from senselab_core.runtime import host_worker
from senselab_core.runtime.call import host_hardware
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.providers import Loader, SenselabHost
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing import pools
from senselab_core.testing.pools import evict_one_of_two
from senselab_core.vendor.pydra.engine.resident import Footprint, MeasureFailed, ResidentKey, ResidentSet
from senselab_core.vendor.pydra.workers.pool.calibration import Gpu, HardwareClass
from senselab_core.vendor.pydra.workers.pool.worker import check_hardware

pytestmark = pytest.mark.logic

SIZED = "backends.sized_backend_fixture"
PROFILE = ExecutionProfile.load()
SRC = Path(__file__).resolve().parents[3] / "src" / "senselab_core"


@pytest.fixture(autouse=True)
def _sized() -> None:
    sized.SIZE[:] = [7]
    sized.LOADED.clear()


def _spec(name: str, device: str = "cpu") -> dict[str, object]:
    task = scoring(f"resident_host_test.{name}")
    backend = registry(task, worker=SIZED, name=name).backends(task.name)[0]
    return Loader(backend, host_env(backend, PROFILE, device), None, device, PROFILE).spec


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


@pytest.mark.parametrize(("device", "expected"), [("cpu", Footprint(host=7)), ("cuda:0", Footprint(device=7))])
def test_footprint_is_the_state_bytes(device: str, expected: Footprint) -> None:
    """The measure is the module's `state_bytes`, on the device the state loaded on."""
    provider, spec = SenselabHost(), _spec("a", device)
    assert provider.measure(provider.load(spec, None)) == expected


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
        key=("stateless", "c" * 40, "cpu", "default"),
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
