"""Services: a registry entry under a renewed lease, consumer leases deciding idle exit, and per-reply attestation."""

import errno
import json
import os
import platform
import subprocess
import sys
import threading
import urllib.error
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import senselab_core.runtime.fake_backend as fake
from lease_clock_fixture import age
from lease_time_fixture import install
from planted_objects_fixture import MIRROR_INDEX, identity_leaks
from senselab_core.kernel.declare import BackendSpec, Env, ServerConfig
from senselab_core.kernel.identity import Attestation, ModelRef, ResolvedModel
from senselab_core.runtime import locks
from senselab_core.runtime.clock import SystemClock
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.providers import (
    Loader,
    Model,
    SenselabHost,
    SenselabWorker,
    own_resident_bytes,
    server_of,
)
from senselab_core.runtime.execution.services import ServiceEntry, ServiceLease, ServiceRegistry, service_registry
from senselab_core.runtime.hardware import host_token
from senselab_core.runtime.locks import LeaseTimeout
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.teardown import run_all
from senselab_core.runtime.vllm_server import ServerRejected, ServiceUnavailable, StaleAttestation, chat, server_fault
from senselab_core.runtime.worker_client import WorkerClient
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.vendor.pydra.engine.lease import HOLDER_FILE
from syscall_faults_fixture import refuse_call

pytestmark = pytest.mark.logic

SHA = "a" * 40
MODEL = ResolvedModel(ref=ModelRef.parse(f"org/m@{SHA}"), identity=SHA)
IDENTITY = Attestation(engine_version="0.31.0", served_model="org/m", model_identity=SHA, config_digest="c" * 64)
ENV = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, MIRROR_INDEX)
BACKEND = fake.FAKE.model_copy(
    update={
        "name": "served",
        "env": Env.server("s"),
        "server": ServerConfig(settings={}),
        "precision": {"cpu": "float32"},
    }
)
REQUEST_S = 600.0
PROFILE = ExecutionProfile.load(
    "laptop",
    {
        "devices": ["cpu"],
        "resource_classes": {"svc:pii": {"device": "cpu", "max_workers": 1}},
        "pool": {"poll_s": 0.05, "first_poll_s": 0.05},
        "lease": {"stale_after_s": 0.4, "renew_fraction": 0.2, "attribute_delay_s": 0},
        "services": {"idle_exit_s": 0.15},
    },
)
CHAT = [{"role": "user", "content": "hi"}]


class StandIn:
    """A stdlib HTTP server answering chat requests as `reply_model`; a `workers.Server` attesting `identity`.

    With `drop` it closes each connection unanswered, as a server dying mid-request; with `status` it refuses it.
    """

    def __init__(self, identity: Attestation) -> None:
        """Listen on a free loopback port."""
        self.label, self.identity, self.reply_model = identity.served_model, identity, identity.served_model
        self.drop, self.status = False, 200
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                """Log nothing."""

            def do_POST(self) -> None:  # noqa: N802 - the http.server hook name
                self.rfile.read(int(self.headers["Content-Length"]))
                if stand_in.drop:
                    self.close_connection = True
                    return
                body = json.dumps({"model": stand_in.reply_model, "choices": [{"message": {"content": "ok"}}]})
                self.send_response(stand_in.status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        self.url: str | None = f"http://127.0.0.1:{self._http.server_address[1]}"

    @property
    def attestation(self) -> Attestation | None:
        """The identity while listening."""
        return self.identity if self.url is not None else None

    def context_fields(self) -> dict[str, Any]:
        """No fields."""
        return {}

    def stop(self) -> None:
        """Stop listening."""
        if self.url is not None:
            self._http.shutdown()
            self._http.server_close()
            self.url = None


@pytest.fixture
def registry(tmp_path: Path) -> ServiceRegistry:
    """A registry under `tmp_path` with the profile's short lease."""
    return ServiceRegistry(tmp_path / "registry", lease=PROFILE.lease)


@pytest.fixture
def starts() -> Iterator[list[StandIn]]:
    """The stand-in servers started by a test, stopped after it."""
    started: list[StandIn] = []
    yield started
    for server in started:
        server.stop()


def _silent_entry(registry: ServiceRegistry, name: str) -> None:
    """Leave the entry and the lease of a holder that names no process and beats no more."""
    token = uuid.uuid4().hex
    held = registry.root / f"{name}.lease" / token
    held.mkdir(parents=True)
    (held / HOLDER_FILE).write_text(json.dumps({"token": token, "stale_after": PROFILE.lease.stale_after_s}))
    entry = ServiceEntry(identity=IDENTITY, endpoint="http://dead", lease=token)
    (registry.root / f"{name}.json").write_text(entry.model_dump_json())
    assert registry.lookup(IDENTITY) == entry


def test_service_registered_under_renewed_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry `{identity, endpoint, lease}` stays live past its stale bound while its lease beats, not after."""
    registry = ServiceRegistry(tmp_path / "registry", lease=PROFILE.lease)
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    try:
        storage = install(monkeypatch)
        storage.outlast(registry.root, PROFILE.lease)
        assert (storage.attempts, storage.breaks) == (4, 0)
        found = registry.lookup(IDENTITY)
        assert found == service.entry and found is not None and found.endpoint == "http://127.0.0.1:1"
        monkeypatch.undo()
        written = json.loads((registry.root / f"{registry.name(IDENTITY)}.json").read_text())
        assert set(written) == {"format", "identity", "endpoint", "lease"}
        with pytest.raises(LeaseTimeout):
            registry.register(IDENTITY, "http://127.0.0.1:2")
    finally:
        service.close()
    assert registry.lookup(IDENTITY) is None
    name = registry.name(IDENTITY)
    _silent_entry(registry, name)
    age(registry.root, 10 * PROFILE.lease.stale_after_s)
    assert registry.lookup(IDENTITY) is None
    registry.register(IDENTITY, "http://127.0.0.1:3").close()


def test_attestation_checked_per_reply(registry: ServiceRegistry, starts: list[StandIn]) -> None:
    """A reply must name the attested model of a live entry; another model, a withdrawn or reconfigured entry fail."""
    starts.append(StandIn(IDENTITY))
    service = registry.register(IDENTITY, str(starts[0].url))
    consumer = registry.consume(IDENTITY)
    try:
        assert consumer.chat(CHAT, sampling={}).attestation == IDENTITY
        starts[0].reply_model = "org/other"
        with pytest.raises(StaleAttestation, match="another model"):
            consumer.chat(CHAT, sampling={})
        starts[0].reply_model = IDENTITY.served_model
        service.close()
        with pytest.raises(StaleAttestation, match="not registered"):
            consumer.chat(CHAT, sampling={})
        reconfigured = IDENTITY.model_copy(update={"config_digest": "d" * 64})
        starts.append(StandIn(reconfigured))
        service = registry.register(reconfigured, str(starts[1].url))
        with pytest.raises(StaleAttestation, match="not registered"):
            consumer.chat(CHAT, sampling={})
        service.close()
        starts.append(StandIn(IDENTITY))
        service = registry.register(IDENTITY, str(starts[2].url))
        assert consumer.url == starts[2].url and consumer.chat(CHAT, sampling={}).attestation == IDENTITY
    finally:
        consumer.stop()
        service.close()


def test_a_dead_consumer_counts_until_its_lease_is_stale(registry: ServiceRegistry) -> None:
    """A consumer that died without releasing counts as live until its lease is stale, then is removed."""
    consumers = registry.root / f"{registry.name(IDENTITY)}.consumers"
    token = consumers / f"{uuid.uuid4().hex}.lease" / uuid.uuid4().hex
    token.mkdir(parents=True)
    assert registry.live_consumers(IDENTITY) == 1
    age(consumers, 10 * PROFILE.lease.stale_after_s)
    assert registry.live_consumers(IDENTITY) == 0 and list(consumers.iterdir()) == []


def test_a_reservation_withdraws_a_dead_holders_entry(registry: ServiceRegistry) -> None:
    """Taking over a dead holder's registration removes its entry before the new one is published."""
    name = registry.name(IDENTITY)
    registry.root.mkdir(parents=True)
    _silent_entry(registry, name)
    age(registry.root, 10 * PROFILE.lease.stale_after_s)
    service = registry.reserve(IDENTITY)
    try:
        assert registry.lookup(IDENTITY) is None and not (registry.root / f"{name}.json").exists()
        entry = service.publish("http://127.0.0.1:4")
        assert registry.lookup(IDENTITY) == entry
    finally:
        service.close()


def test_a_server_dying_mid_request_is_unavailable(registry: ServiceRegistry, starts: list[StandIn]) -> None:
    """A connection the server drops is `ServiceUnavailable`; a request it refuses is a `ServerRejected`."""
    starts.append(StandIn(IDENTITY))
    service = registry.register(IDENTITY, str(starts[0].url))
    consumer = registry.consume(IDENTITY)
    try:
        starts[0].drop = True
        with pytest.raises(ServiceUnavailable, match="did not answer"):
            consumer.chat(CHAT, sampling={})
        starts[0].drop, starts[0].status = False, 400
        with pytest.raises(ServerRejected):
            consumer.chat(CHAT, sampling={})
    finally:
        consumer.stop()
        service.close()


def _fault_of(call: Callable[[], Any]) -> tuple[FaultRecord, str]:
    """Return the record, without the lines that raised it, and the type of what `call` raises."""
    with pytest.raises(Exception) as raised:  # noqa: PT011, B017 - whatever the boundary raises, typed
        call()
    record = FaultRecord.from_exception(raised.value)
    assert record.raised is not None
    placeless = record.raised.model_copy(update={"at": ()})
    return record.model_copy(update={"raised": placeless}), type(raised.value).__name__


@pytest.mark.parametrize(
    ("status", "fault", "gap"),
    [
        (400, "content", False),
        (404, "content", False),
        (422, "content", False),
        (408, "infrastructure", False),
        (429, "infrastructure", False),
        (500, "infrastructure", False),
        (502, "infrastructure", False),
        (503, "infrastructure", False),
        (507, "resource", False),
    ],
)
def test_a_server_status_is_typed_the_same_on_both_paths(
    registry: ServiceRegistry, starts: list[StandIn], status: int, fault: str, gap: bool
) -> None:
    """The direct call and the consumer lease give the same record for each status; a typed fault is no gap."""
    starts.append(StandIn(IDENTITY))
    service = registry.register(IDENTITY, str(starts[0].url))
    consumer = registry.consume(IDENTITY)
    starts[0].status = status
    try:
        direct = _fault_of(
            lambda: chat(str(starts[0].url), IDENTITY.served_model, CHAT, sampling={}, timeout_s=REQUEST_S)
        )
        leased = _fault_of(lambda: consumer.chat(CHAT, sampling={}))
    finally:
        consumer.stop()
        service.close()
    assert direct == leased
    assert (direct[0].fault, direct[0].gap, direct[0].charged) == (fault, gap, fault == "content")


def test_an_http_reply_naming_memory_is_a_resource_fault_whatever_its_status() -> None:
    """A 5xx whose reason names memory is a `ServerOutOfMemory`; the same status without it is not."""
    named = urllib.error.HTTPError("http://x", 500, "CUDA out of memory", None, None)  # type: ignore[arg-type]
    plain = urllib.error.HTTPError("http://x", 500, "boom", None, None)  # type: ignore[arg-type]
    assert FaultRecord.from_exception(server_fault(named)).fault == "resource"
    assert FaultRecord.from_exception(server_fault(plain)).fault == "infrastructure"
    refused = urllib.error.HTTPError("http://x", 400, "prompt says oom: out of memory", None, None)  # type: ignore[arg-type]
    assert FaultRecord.from_exception(server_fault(refused)).fault == "content"


@pytest.mark.parametrize(
    "error", [TimeoutError("timed out"), ConnectionRefusedError(), ConnectionResetError(), urllib.error.URLError("x")]
)
def test_a_transport_error_is_service_unavailable(error: Exception) -> None:
    """A timeout, a refused connection and a reset are an infrastructure `ServiceUnavailable`, not a resource fault."""
    mapped = server_fault(error)
    assert isinstance(mapped, ServiceUnavailable)
    assert FaultRecord.from_exception(mapped).fault == "infrastructure"


def test_a_closed_port_is_service_unavailable_on_the_direct_call(
    registry: ServiceRegistry, starts: list[StandIn]
) -> None:
    """A server that is gone is an infrastructure `ServiceUnavailable`, as the consumer lease gives."""
    starts.append(StandIn(IDENTITY))
    url = str(starts[0].url)
    starts[0].stop()
    [record, name] = _fault_of(lambda: chat(url, IDENTITY.served_model, CHAT, sampling={}, timeout_s=REQUEST_S))
    assert (name, record.fault) == ("ServiceUnavailable", "infrastructure")


FAULT = OSError(errno.EIO, "storage fault")
"""The storage fault a teardown step meets: `EIO`, which is not one of the errors that mean a resource is gone."""


def _scaler_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("senselab-")]


def _nothing_left(registry: ServiceRegistry, before: list[str]) -> None:
    """The service is unregistered, its lease free for another holder, and no `senselab-*` thread outlived it."""
    assert registry.lookup(IDENTITY) is None
    registry.reserve(IDENTITY).close()
    assert _scaler_threads() == before


def test_a_fault_while_withdrawing_the_entry_still_releases_the_lease(
    registry: ServiceRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`close` meets a storage fault at the entry's removal: the error is raised and the lease is still released."""
    before = _scaler_threads()
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    with monkeypatch.context() as patch:
        refused = refuse_call(patch, "unlink", "svc-", FAULT)
        with pytest.raises(OSError, match="storage fault"):
            service.close()
    assert refused
    _nothing_left(registry, before)
    service.close()


def test_a_fault_at_the_proof_is_no_takeover(registry: ServiceRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
    """A storage fault at `close`'s lease proof does not show the lease taken over: the entry is withdrawn."""
    before = _scaler_threads()
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    with monkeypatch.context() as patch:
        refused = refuse_call(patch, "mkdir", "proof-", FAULT)
        service.close()
    assert refused
    _nothing_left(registry, before)


def test_every_teardown_step_runs_and_the_first_error_is_raised(registry: ServiceRegistry) -> None:
    """Every step runs, the first error is raised, and a later error is attached to it, not lost."""
    ran: list[str] = []

    def failing(name: str) -> Callable[[], None]:
        def step() -> None:
            ran.append(name)
            raise OSError(errno.EIO, name)

        return step

    with pytest.raises(OSError, match="first") as raised:
        run_all(failing("first"), lambda: ran.append("middle"), failing("last"))
    assert ran == ["first", "middle", "last"]
    assert any("last" in note for note in raised.value.__notes__)


def test_an_interrupt_in_one_teardown_step_still_runs_the_rest() -> None:
    """A `KeyboardInterrupt` in the first step does not skip the later ones, and it is the error raised."""
    ran: list[str] = []

    def interrupted() -> None:
        ran.append("first")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        run_all(interrupted, lambda: ran.append("second"), lambda: 1 / 0)
    assert ran == ["first", "second"] and any("ZeroDivisionError" in n for n in raised.value.__notes__)


def test_a_fault_releasing_the_lease_leaves_it_to_go_stale_and_ends_its_heartbeat(
    registry: ServiceRegistry, monkeypatch: pytest.MonkeyPatch, hang_s: float
) -> None:
    """EIO at the release of the registration lease: `close` returns, the lease's heartbeat ends, and it goes stale."""
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    with monkeypatch.context() as patch:
        refused = refuse_call(patch, "rename", "gone-", FAULT)
        service.close()
    assert refused
    beating = [t for t in threading.enumerate() if t.name.startswith("pydra-lease-")]
    for thread in beating:
        thread.join(hang_s)
    assert [t.name for t in beating if t.is_alive()] == []
    age(registry.root, 10 * PROFILE.lease.stale_after_s)
    registry.register(IDENTITY, "http://127.0.0.1:2").close()


class Recording(StandIn):
    """A stand-in server that records whether its entry was still registered when `stop` ran, and may fail."""

    def __init__(self, identity: Attestation, registry: ServiceRegistry, calls: list[str], fails: bool = False) -> None:
        """Listen as `identity`; `calls` records each stop, which raises when `fails`."""
        super().__init__(identity)
        self._registry, self._calls, self._fails = registry, calls, fails

    def stop(self) -> None:
        """Record the stop and whether the entry still stood; stop listening, then raise when it is to fail."""
        self._calls.append(f"stop:{self.label}:registered={self._registry.lookup(self.identity) is not None}")
        super().stop()
        if self._fails:
            raise FAULT


class _BrokenClient(WorkerClient):
    """A pooled worker process whose `close` raises a storage fault."""

    def __init__(self) -> None:
        """Hold no process."""
        self.closed = False

    def close(self) -> None:
        """Record the call and raise."""
        self.closed = True
        raise FAULT


STARTED: list["StandIn"] = []
"""The stand-in servers `_start` started, across the providers of one test."""


def _start(backend: BackendSpec, env: EnvHandle, model: ResolvedModel, profile: ExecutionProfile) -> "StandIn":  # noqa: ARG001 - a ServerStart
    STARTED.append(StandIn(IDENTITY))
    return STARTED[-1]


@pytest.fixture
def hosted(tmp_path: Path) -> Iterator[tuple[ExecutionProfile, ServiceRegistry]]:
    """The profile with its server root under `tmp_path`, and the registry the providers on device `0` use."""
    profile = PROFILE.model_copy(update={"env_roots": {**PROFILE.env_roots, "server": str(tmp_path / "servers")}})
    STARTED.clear()
    yield profile, service_registry(profile)
    for server in STARTED:
        server.stop()


def _loaded(profile: ExecutionProfile) -> Model:
    provider = SenselabWorker(_start)
    backend = BACKEND.model_copy(update={"worker": "backends.served_backend_fixture"})
    return provider.load(Loader(backend, ENV, MODEL, "cpu", profile, IDENTITY).spec, None)


def test_pool_workers_of_one_identity_share_one_registered_server(
    hosted: tuple[ExecutionProfile, ServiceRegistry],
) -> None:
    """The first worker's load starts and registers the server; the next ones consume it under leases of their own."""
    profile, registry = hosted
    models = [_loaded(profile) for _ in range(3)]
    try:
        assert len(STARTED) == 1 and registry.lookup(IDENTITY) is not None
        assert registry.live_consumers(IDENTITY) == 2
        models[1].close()
        assert registry.live_consumers(IDENTITY) == 1
    finally:
        for model in reversed(models):
            model.close()
    assert registry.lookup(IDENTITY) is None and STARTED[0].url is None


REGISTER_AND_DIE = """
import os, sys
from senselab_core.kernel.identity import Attestation
from senselab_core.runtime.execution.services import service_registry
from senselab_core.runtime.profiles import ExecutionProfile

profile = ExecutionProfile.model_validate_json(sys.argv[1])
service_registry(profile).register(Attestation.model_validate_json(sys.argv[2]), "http://127.0.0.1:1")
os._exit(0)
"""
HANG_S = 60.0


def _register_and_die(profile: ExecutionProfile) -> None:
    """Leave the entry of a server whose process has ended."""
    argv = [sys.executable, "-c", REGISTER_AND_DIE, profile.model_dump_json(), IDENTITY.model_dump_json()]
    subprocess.run(argv, check=True, timeout=HANG_S)


class _Waited(SystemClock):
    """The system's clock, which sets `waited` when something sleeps on it."""

    def __init__(self) -> None:
        """Hold the event."""
        self.waited = threading.Event()

    def sleep(self, seconds: float) -> None:
        """Say so, then sleep."""
        self.waited.set()
        super().sleep(seconds)


def test_two_loads_that_find_a_dead_holders_entry_start_one_server(
    hosted: tuple[ExecutionProfile, ServiceRegistry],
) -> None:
    """The load that takes the dead holder's registration starts the server; the other waits for it and consumes it."""
    profile = hosted[0].model_copy(update={"lease": ExecutionProfile.packaged().lease})
    registry, clock = service_registry(profile), _Waited()
    _register_and_die(profile)
    assert (registry.root / f"{registry.name(IDENTITY)}.json").exists() and registry.lookup(IDENTITY) is None

    def start(*given: Any) -> StandIn:  # noqa: ANN401 - as a ServerStart
        assert clock.waited.wait(HANG_S), "the other load never waited"
        return _start(*given)

    backend = BACKEND.model_copy(update={"worker": "backends.served_backend_fixture"})
    loader = Loader(backend, ENV, MODEL, "cpu", profile, IDENTITY)
    with ThreadPoolExecutor(2) as threads:
        found = [f.result(HANG_S) for f in [threads.submit(server_of, loader, start, clock) for _ in range(2)]]
    try:
        assert len(STARTED) == 1
        assert {server.url for server, _ in found} == {STARTED[0].url}
        assert sorted(type(server).__name__ for server, _ in found) == ["ConsumerLease", "StandIn"]
    finally:
        run_all(*(stop for _, stops in found for stop in stops))


def test_a_dead_holders_entry_is_not_read_under_the_lease_of_the_next(
    hosted: tuple[ExecutionProfile, ServiceRegistry], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup that has read the entry when another process takes the registration does not return the entry."""
    profile, registry = hosted
    _register_and_die(profile)
    held, listdir = locks.lockfile(registry.root / registry.name(IDENTITY)), os.listdir
    looking, taken = [True], list[ServiceLease]()

    def listed_after_a_reserve(path: Any = ".") -> list[str]:  # noqa: ANN401 - as `os.listdir`
        if looking and path == held:
            looking.clear()
            taken.append(registry.reserve(IDENTITY))
        return listdir(path)

    with monkeypatch.context() as patched:
        patched.setattr(os, "listdir", listed_after_a_reserve)
        found = registry.lookup(IDENTITY)
    try:
        assert taken, "the registration was not taken during the lookup"
        assert found is None
    finally:
        for service in taken:
            service.close()


def test_an_entry_stays_while_the_record_of_its_lease_cannot_be_read(registry: ServiceRegistry) -> None:
    """The token's directory tells whose lease it is while `holder.json` cannot be read."""
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    assert service.entry is not None
    record = locks.lockfile(registry.root / registry.name(IDENTITY)) / service.entry.lease / HOLDER_FILE
    aside = registry.root / "aside"
    try:
        record.rename(aside)
        record.mkdir()  # reading a directory fails for every user
        assert registry.lookup(IDENTITY) == service.entry
        record.rmdir()
        aside.rename(record)
        assert registry.lookup(IDENTITY) == service.entry
    finally:
        service.close()


def test_the_entry_of_a_live_holder_stays_whatever_its_server_answers(registry: ServiceRegistry) -> None:
    """A server that refuses requests, as one that is busy or loading, keeps its entry while its process lives."""
    service = registry.register(IDENTITY, "http://127.0.0.1:1")
    try:
        assert registry.lookup(IDENTITY) == service.entry
        with pytest.raises(LeaseTimeout):
            registry.reserve(IDENTITY)
    finally:
        service.close()


def test_a_service_record_holds_no_host_name(tmp_path: Path, hosted: tuple[ExecutionProfile, ServiceRegistry]) -> None:
    """A providing and a consuming load on the host-keyed registry leave no host name, account or home path there."""
    profile, registry = hosted
    models = [_loaded(profile), _loaded(profile)]
    try:
        assert registry.root.relative_to(tmp_path / "servers").parts[1] == host_token()
        assert identity_leaks(tmp_path / "servers", tmp_path) == []
    finally:
        for model in reversed(models):
            model.close()


@pytest.mark.logic
def test_a_spec_carries_its_own_loader_and_a_provider_holds_none() -> None:
    """A provided field's spec rebuilds its loader exactly; the providers keep no loader, so a payload has one alone."""
    other = BACKEND.model_copy(update={"name": "other"})
    loaders = [Loader(BACKEND, ENV, MODEL, "cpu", PROFILE, IDENTITY), Loader(other, ENV, None, "cpu", PROFILE)]
    specs = [loader.spec for loader in loaders]
    assert [Loader.of(json.loads(json.dumps(spec))) for spec in specs] == loaders
    assert specs[0]["id"] != specs[1]["id"]
    held = vars(SenselabWorker(_start))
    assert held["start"] is _start and set(held) == {"start", "term_timeout", "kill_timeout", "gpu_settle_timeout"}
    assert vars(SenselabHost()) == {"resident_bytes": own_resident_bytes}
