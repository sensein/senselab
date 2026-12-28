"""The `vllm` backend of `text.pii_spans`: the engine over an attested `VllmServer`, selected by the profile alone."""

import dataclasses
import json
import os
import stat
import sys
from collections.abc import Callable, Iterator
from importlib import resources
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.text.tasks.pii_spans.vllm as worker
from senselab._api.packaged import CATALOGUE
from senselab.text.tasks.pii_spans import (
    engine,
    transformers_backend,  # noqa: F401 - declares the backend
    vllm_backend,
)
from senselab_core.kernel.declare import REGISTRY, Registry
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, Result, TaskCall, use_packaged
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.calls import CallFailed, call
from senselab_core.runtime.execution.providers import Loader, server_of
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.execution.workers import WorkerLoadFailed, service_of, start_vllm
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import DeviceTooSmall, ExecutionProfile, resolve_execution
from senselab_core.runtime.vllm_server import AttestationMismatch, VllmServer, config_digest, memory_share, server_args
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.gpus import IDLE_GPU, hide_host_gpus
from senselab_core.testing.processes import group_gone
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import ContentFault, FaultClass, InfrastructureFault
from senselab_worker.precision import PrecisionMismatch

LOCK_RECORDS = packaged_lock_records("senselab")

FAKE = Path(__file__).parents[5] / "senselab-core/tests/runtime/fake_vllm_fixture.py"
ENTRY = CATALOGUE.entry(engine.MODEL_ID)
CONFIG = vllm_backend.server_config()
GPU_HOST = HardwareInfo(
    cpu_count=1,
    memory_bytes=1,
    gpus=(GpuInfo(name="H100", memory_bytes=80 * 2**30, driver=None, index=0, uuid="GPU-0", compute_capability="9.0"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
ANSWER = '{"spans": [{"quote": "555-0100", "category": "CONTACT", "score": 0.9}]}'
TEXT = "Call me on 555-0100 today."


"""The worker set, and so the servers, every call of this module runs on."""


def _run(task: TaskCall, *, execution: ExecutionProfile, store: Path) -> Result:
    with PoolSession(execution, store.parent / "pool", store) as session:
        return call(task, profile=execution, session=session)


def _profile(tmp_path: Path, *stacks: str, name: str = "laptop") -> ExecutionProfile:
    return ExecutionProfile.load(
        name,
        {"stack_preferences": {"text.pii_spans": list(stacks)}, "env_roots": {"server": str(tmp_path / "servers")}},
    )


def _spans(outputs: dict[str, object]) -> TextSpans:
    spans = outputs["spans"]
    assert isinstance(spans, TextSpans)
    return spans


def _make_env(root: Path, name: str) -> EnvHandle:
    """A server env whose `bin/vllm` is the fake server and whose lock pins vllm 0.31.0."""
    exe = root / name / "bin" / "vllm"
    exe.parent.mkdir(parents=True)
    knobs = f'FAKE_VLLM_KNOBS="{root / "fake_vllm.json"}"'
    exe.write_text(f'#!/bin/sh\n{knobs} exec "{sys.executable}" "{FAKE}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    lock = root / "vllm-server.txt"
    lock.write_text("vllm==0.31.0 \\\n    --hash=sha256:00\n")
    return EnvHandle(
        python=str(exe.with_name("python")),
        python_version="3.12",
        lock_sha="l" * 8,
        wheel_set="w" * 8,
        torch_index=None,
        lock=lock,
    )


def _lock(env: EnvHandle) -> Path:
    assert env.lock is not None
    return env.lock


def _knob(root: Path, **knobs: str) -> None:
    """Set `knobs` for every fake server under `root`."""
    path = root / "fake_vllm.json"
    path.write_text(json.dumps({**(json.loads(path.read_text()) if path.exists() else {}), **knobs}))


def _starts(root: Path) -> int:
    return len(list((root / "fake").glob("*.json")))


@pytest.fixture(autouse=True)
def _no_host_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """The fake server runs on no GPU of this host; the host's cards read as one idle card (`hide_host_gpus`).

    A test marked `gpu` keeps the host's cards.
    """
    hide_host_gpus(monkeypatch, tmp_path / "host-bin", request.node, (IDLE_GPU,), "0")


@pytest.fixture
def fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EnvHandle:
    """A server env on the fake server, replying `ANSWER`; the fake records each start in `<tmp>/fake`."""
    (tmp_path / "fake").mkdir()
    _knob(tmp_path, FAKE_VLLM_DIR=str(tmp_path / "fake"), FAKE_VLLM_CONTENT=ANSWER)
    return _make_env(tmp_path, "env")


@pytest.fixture
def served(fake_env: EnvHandle) -> Iterator[Registry]:
    """The packaged catalogue and backends with `vllm` placeable on this host (CPU only) and its env the fake."""
    registry = Registry()
    spec = REGISTRY.spec("text.pii_spans")
    registry.add_task(spec)
    on_cpu = {"devices": ("cpu",), "precision": {"cpu": CONFIG.settings["dtype"]}}
    for backend in REGISTRY.backends("text.pii_spans"):
        registry.add_backend(backend.model_copy(update=on_cpu) if backend.name == "vllm" else backend)
    opened = [fake_env]
    previous = use_packaged(
        Packaged(
            CATALOGUE, lambda _b, _p, _d: opened[-1], registry, LOCK_RECORDS, env_lock=lambda _b: _lock(opened[-1])
        )
    )
    registry.opened = opened  # type: ignore[attr-defined]
    yield registry
    use_packaged(previous)


def _call() -> TaskCall:
    return _call_of(TEXT)


def _server(env: EnvHandle, tmp_path: Path) -> VllmServer:
    model = ResolvedModel(ref=ModelRef.parse(f"{ENTRY.id}@{ENTRY.revision}"), identity=ENTRY.revision)
    return VllmServer(
        env,
        model,
        CONFIG.settings,
        start_lock_dir=tmp_path / "other-locks",
        vllm=ExecutionProfile.packaged().vllm.model_copy(update={"startup_s": 30}),
        start_margin_s=1,
        lease=ExecutionProfile.packaged().lease.model_copy(
            update={"stale_after_s": 30, "renew_fraction": 0.1, "attribute_delay_s": 0}
        ),
    )


@pytest.mark.contract
def test_backend_serves_the_catalogue_model_through_a_server_env() -> None:
    """One backend `vllm` of stack `vllm` over the catalogue's model, in `Env.server`, with its engine configuration."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "vllm")
    assert (spec.stack, spec.models, spec.devices) == ("vllm", (engine.MODEL_ID,), ("cuda",))
    assert spec.env.kind == "server" and spec.env.name == "vllm-server" and spec.batch_invariant
    assert spec.server is not None and spec.server.settings == CONFIG.settings
    assert server_args(spec.server.settings)
    assert list(ENTRY.backends) == ["transformers", "vllm"] and list(ENTRY.stacks) == ["transformers", "vllm"]


@pytest.mark.contract
def test_stack_switch_by_profile(tmp_path: Path) -> None:
    """The profile's stack preference alone moves `text.pii_spans` between backends; the task and its outputs stay."""
    spec = REGISTRY.spec("text.pii_spans")
    chosen = {}
    for stacks in (("transformers", "vllm"), ("vllm", "transformers"), ()):
        placed = resolve_execution(spec, ENTRY, _profile(tmp_path, *stacks), GPU_HOST, REGISTRY, CATALOGUE)
        chosen[stacks] = (placed.backend.name, placed.backend.env.kind)
    assert chosen[("transformers", "vllm")] == ("transformers", "isolated")
    assert chosen[("vllm", "transformers")] == ("vllm", "server")
    assert chosen[()] == ("vllm", "server")
    assert {b.task for b in REGISTRY.backends("text.pii_spans")} == {spec.name}


@pytest.mark.logic
def test_call_serves_spans_through_the_server_and_records_its_attestation(
    served: Registry,  # noqa: ARG001 - the fixture's effect
    fake_env: EnvHandle,
    tmp_path: Path,
) -> None:
    """A `vllm` call returns the answer's spans, and its context carries what an identical server attests."""
    profile = _profile(tmp_path, "vllm")
    first = _run(_call(), execution=profile, store=tmp_path / "results")
    spans = _spans(first.outputs)
    assert [TEXT[a:b] for a, b in zip(spans.start, spans.end, strict=True)] == ["555-0100"]
    assert spans.label.tolist() == ["CONTACT"] and spans.score is not None and numpy.allclose(spans.score, [0.9])
    assert first.placement.backend.name == "vllm" and first.reused is None
    assert first.context.numerics["precision"] == "w4a16"
    [started] = (tmp_path / "fake").glob("*.json")
    assert "--dtype=bfloat16" in json.loads(started.read_text())["argv"]
    with _server(fake_env, tmp_path) as server:
        assert server.attestation is not None
        assert first.context.driver == server.context_fields()["driver"]
        assert server.attestation.config_digest == config_digest(CONFIG.settings)
    assert first.context.driver["model_identity"] == ENTRY.revision and first.context.driver["engine"] == "vllm"
    second = _run(_call(), execution=profile, store=tmp_path / "results")
    assert second.reused is not None and second.context == first.context


@pytest.mark.logic
def test_a_store_hit_starts_no_server_and_a_mismatching_attestation_refuses(
    served: Registry, fake_env: EnvHandle, tmp_path: Path
) -> None:
    """A store hit is served by the coordinator, so no server starts; a started one must attest the lock."""
    profile, store = _profile(tmp_path, "vllm"), tmp_path / "results"
    first = _run(_call(), execution=profile, store=store)
    assert _starts(tmp_path) == 1
    (tmp_path / "fake2").mkdir()
    _knob(tmp_path, FAKE_VLLM_DIR=str(tmp_path / "fake2"))
    served.opened.append(_make_env(tmp_path, "env2"))  # type: ignore[attr-defined]
    assert _run(_call(), execution=profile, store=store).reused is not None
    assert not list((tmp_path / "fake2").glob("*.json"))
    _knob(tmp_path, FAKE_VLLM_VERSION="9.9.9")
    backend = first.placement.backend
    model = ResolvedModel(ref=ModelRef.parse(f"{ENTRY.id}@{ENTRY.revision}"), identity=ENTRY.revision)
    loader = Loader(backend, _make_env(tmp_path, "env3"), model, "cpu", profile, service_of(backend, model))
    with pytest.raises(WorkerLoadFailed) as refused:
        server_of(loader, start_vllm)
    assert isinstance(refused.value.__cause__, AttestationMismatch) and "9.9.9" in str(refused.value.__cause__)


@pytest.mark.logic
def test_call_fails_the_item_when_the_answer_is_not_spans(
    served: Registry,  # noqa: ARG001 - the fixture's effect
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server answer that is not the span object asked for is the item's content fault."""
    _knob(tmp_path, FAKE_VLLM_CONTENT="I cannot help with that.")
    with pytest.raises(CallFailed) as raised:
        _run(_call(), execution=_profile(tmp_path, "vllm"), store=tmp_path / "results")
    assert raised.value.failure.fault_class is FaultClass.CONTENT


class _Reply:
    """A server reply holding one choice, as `ServerModel.answer` reads it."""

    def __init__(self, content: str, finish_reason: str | None) -> None:
        self.body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


class _Server:
    """A server whose next chat answer is the next queued reply."""

    def __init__(self, replies: list[_Reply]) -> None:
        self.replies = list(replies)

    def chat(self, _messages: Any, *, sampling: Any) -> _Reply:  # noqa: ANN401 - the server's signature
        return self.replies.pop(0)


_PII_PARAMS: dict[str, Any] = {
    "profile": {
        "instruction": "Mark identifiers.",
        "categories": [{"name": "CONTACT", "description": "contact details"}],
        "families": [],
    },
    "family": None,
    "backend_params": {},
}


def _pii_item(name: str, content: str) -> dict[str, Any]:
    return {"id": name, "inputs": {"text": PlainText(content=content).model_dump()}}


@pytest.mark.logic
def test_a_cut_off_answer_faults_its_item_and_not_its_batch_mate() -> None:
    """A complete span object cut off at the limit faults its item, naming the cut-off; the next item is accepted."""
    server = _Server(
        [
            _Reply(ANSWER, "length"),
            _Reply('{"spans": [{"quote": "555", "category": "CONTACT", "score": 0.8}]}', "stop"),
        ]
    )
    results = worker.handle(
        engine.State(worker.ServerModel(server)),
        [_pii_item("a", TEXT), _pii_item("b", "Dial 555 then 0100.")],
        _PII_PARAMS,
    )
    assert isinstance(results[0]["error"], ContentFault)
    assert "cut off" in str(results[0]["error"]) and str(engine.MAX_NEW_TOKENS) in str(results[0]["error"])
    out = from_wire_form(results[1]["outputs"]["spans"])
    assert isinstance(out, TextSpans) and out.label.tolist() == ["CONTACT"]


@pytest.mark.logic
@pytest.mark.parametrize("reason", ["abort", None])
def test_an_answer_the_server_gave_up_is_not_accepted(reason: str | None) -> None:
    """A complete span object that did not end by itself is the server's fault, not an answer."""
    [result] = worker.handle(
        engine.State(worker.ServerModel(_Server([_Reply(ANSWER, reason)]))), [_pii_item("a", TEXT)], _PII_PARAMS
    )
    assert isinstance(result["error"], InfrastructureFault) and repr(reason) in str(result["error"])


@pytest.mark.logic
def test_load_takes_a_pinned_model_with_a_server_or_the_stub() -> None:
    """A model without its running server, a ref, an unknown key and both stub and model are refused."""
    model = {"source": "hf", "id": engine.MODEL_ID, "identity": ENTRY.revision, "precision": "w4a16"}
    for init in (
        {"model": model, "dtype": "bfloat16"},
        {"model": model, "server": object()},
        {"model": {**model, "identity": "main"}, "dtype": "bfloat16", "server": object()},
        {"stub": True, "bogus": 1},
        {"stub": True, "model": model, "dtype": "bfloat16", "server": object()},
        {},
    ):
        with pytest.raises(ValueError):
            worker.load(init)
    assert isinstance(worker.load({"stub": True}).model, engine.StubModel)
    assert isinstance(worker.load({"model": model, "dtype": "bfloat16", "server": object()}).model, worker.ServerModel)


@pytest.mark.logic
def test_a_model_without_a_catalogue_record_is_served_only_unquantized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its `config.json` at its commit says whether it is quantized; a recorded model's is not read."""
    asked: list[tuple[str, str, str]] = []

    def download(name: str, file: str, *, revision: str) -> str:
        asked.append((name, file, revision))
        return str(tmp_path / "config.json")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    model = {"source": "hf", "id": "org/new", "identity": "0" * 40}
    init = {"model": model, "dtype": "bfloat16", "server": object()}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 8}}))
    assert isinstance(worker.load(init).model, worker.ServerModel)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"quantization_config": {"bits": 4}}}))
    with pytest.raises(PrecisionMismatch, match="org/new is quantized"):
        worker.load(init)
    worker.load({**init, "model": {**model, "precision": "w4a16"}})
    assert asked == [("org/new", "config.json", "0" * 40)] * 2


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("text.pii_spans/vllm::", "vllm::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract, its worker running on its load stub."""
    case()


@pytest.mark.limits
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.network
@pytest.mark.vllm_server(starts=1)
def test_pii_spans_vllm_on_the_h100_finds_spans_and_bounds_edge_inputs(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile]
) -> None:
    """On one warm pool under the site profile the served pinned model covers a name and a number, attested.

    Empty, non-BMP and long texts each give spans inside the text or a typed fault. Every call runs on the session's
    one server.
    """
    profile = site_profile({"stack_preferences": {"text.pii_spans": ["vllm"]}})
    store = tmp_path / "results"
    with PoolSession(profile, tmp_path / "pool", store) as session:

        def run(text: str) -> Any:  # noqa: ANN401
            return call(_call_of(text), profile=profile, session=session)

        text = "My name is Margaret Hollis and you can reach me on 617-555-0142."
        _served_spans_and_edges(run, text)


def _served_spans_and_edges(run: Any, text: str) -> None:  # noqa: ANN401
    result = run(text)
    spans = _spans(result.outputs)
    covered = {text[a:b] for a, b in zip(spans.start, spans.end, strict=True)}
    assert any("Hollis" in c for c in covered) and any("555-0142" in c for c in covered), covered
    assert result.placement.backend.name == "vllm" and result.context.driver["model_identity"] == ENTRY.revision
    for content in ("", "😀😀 I am Dana Wu 😀", "The meeting ran long. " * 400 + "Call Dana Wu on 617-555-0142."):
        try:
            out = _spans(run(content).outputs)
        except CallFailed as failed:
            assert failed.failure.fault_class in (FaultClass.CONTENT, FaultClass.RESOURCE), failed.failure
        else:
            assert out.length == len(content)
            assert all(0 <= a <= b <= out.length for a, b in zip(out.start, out.end, strict=True))


def _call_of(text: str) -> TaskCall:
    return TaskCall.model_validate({"task": "text.pii_spans", "inputs": {"text": text}, "params": {}})


@pytest.mark.logic
def test_closing_the_session_stops_the_server_its_worker_started(
    served: Registry,  # noqa: ARG001 - the fixture's effect
    tmp_path: Path,
) -> None:
    """Closing the pool session stops the server's process group, so the card is free for the next server."""
    _run(_call(), execution=_profile(tmp_path, "vllm"), store=tmp_path / "results")
    (record,) = [json.loads(p.read_text()) for p in (tmp_path / "fake").glob("*.json")]
    assert group_gone(record["pgid"], 5), "the server's process group outlived closing the session"


@pytest.mark.logic
def test_a_call_after_a_killed_worker_starts_a_new_server(
    served: Registry,  # noqa: ARG001 - the fixture's effect
    tmp_path: Path,
) -> None:
    """The registry entry of a killed worker's server is not consumed: the next worker starts a server and answers."""
    profile, store = _profile(tmp_path, "vllm"), tmp_path / "results"
    with PoolSession(profile, tmp_path / "pool", store) as session:
        call(_call(), profile=profile, session=session)
        (killed,) = session.pool.substrate.handles
        killed.process.kill()
        killed.process.wait()
        spans = _spans(call(_call_of(f"Again: {TEXT}"), profile=profile, session=session).outputs)
    assert len(spans.start) == 1 and _starts(tmp_path) == 2


@pytest.mark.logic
def test_real_workers_close_and_the_next_start_stop_the_server(
    served: Registry,  # noqa: ARG001 - the fixture's effect
    tmp_path: Path,
) -> None:
    """A server backend's worker from `RealWorkers`: `close` stops its server, as does starting another worker."""
    workers = RealWorkers(_profile(tmp_path, "vllm"), device="cpu")
    seen: set[int] = set()
    for stop in (workers.close, lambda: workers("text.pii_spans", "transformers")):
        workers("text.pii_spans", "vllm")
        (pgid,) = {json.loads(p.read_text())["pgid"] for p in (tmp_path / "fake").glob("*.json")} - seen
        seen.add(pgid)
        os.killpg(pgid, 0)
        try:
            stop()
        except Exception:  # noqa: BLE001 - the transformers worker may not start here; only the server's stop is asked
            pass
        assert group_gone(pgid, 5), "the server outlived the stop"
    workers.close()


@pytest.mark.logic
def test_server_settings_at_the_old_tag_are_refused_naming_both_tags(tmp_path: Path) -> None:
    """A settings file tagged `server-settings@1.0` is refused with the tag it has and the one this build reads."""
    old = tmp_path / "old.yaml"
    old.write_text("format: server-settings@1.0\nstartup_timeout_s: 1800\nsettings: {}\n")
    with pytest.raises(ValueError, match=r"server-settings@1\.0.*server-settings@3\.0"):
        vllm_backend.server_config(old)
    assert CONFIG.settings


@pytest.mark.contract
def test_the_servers_memory_is_bytes_and_each_card_gives_a_share_that_holds_them() -> None:
    """The settings hold the bytes, not a share; on an 80 GiB and a 48 GiB card the share leaves two full requests."""
    raw = load_yaml(resources.files("senselab").joinpath("data", "server_settings", vllm_backend.SETTINGS_FILE), "s")
    memory, settings = raw["memory"], CONFIG.settings
    kv_bytes = memory["kv_requests"] * settings["max_model_len"] * memory["kv_bytes_per_token"]
    budget = memory["weights_bytes"] + memory["overhead_bytes"] + kv_bytes
    assert "gpu_memory_utilization" not in settings
    assert settings["unbudgeted_bytes"] == memory["unbudgeted_bytes"] > 0
    assert settings["device_memory_bytes"] == budget + memory["unbudgeted_bytes"]
    for total in (80 * 2**30, 48 * 2**30):
        share = memory_share(budget, total)
        assert share * total - memory["weights_bytes"] - memory["overhead_bytes"] >= kv_bytes
    with pytest.raises(ValueError, match="needs"):
        memory_share(budget, budget - 1)


@pytest.mark.contract
def test_the_backend_declares_the_full_need_to_placement_and_the_server() -> None:
    """Placement and the server read one number, the bytes of the budget and of what is held outside it."""
    spec = next(b for b in REGISTRY.backends("text.pii_spans") if b.name == "vllm")
    assert spec.server is not None
    assert spec.device_memory_bytes == CONFIG.settings["device_memory_bytes"]
    assert spec.server.settings["device_memory_bytes"] == spec.device_memory_bytes


@pytest.mark.contract
def test_default_placement_picks_vllm_on_an_80_gb_card_and_refuses_transformers_on_a_48_gb_card(tmp_path: Path) -> None:
    """The declared order puts the server first; the isolated backend declares the 73 GiB it measured."""
    spec = REGISTRY.spec("text.pii_spans")

    def host(gib: int) -> HardwareInfo:
        card = GpuInfo(
            name="GPU", memory_bytes=gib * 2**30, driver=None, index=0, uuid="GPU-0", compute_capability="9.0"
        )
        return dataclasses.replace(GPU_HOST, gpus=(card,))

    big = resolve_execution(spec, ENTRY, _profile(tmp_path), host(80), REGISTRY, CATALOGUE)
    assert (big.backend.name, big.backend.env.kind) == ("vllm", "server")
    assert resolve_execution(spec, ENTRY, _profile(tmp_path), host(48), REGISTRY, CATALOGUE).backend.name == "vllm"
    forced = resolve_execution(spec, ENTRY, _profile(tmp_path, "transformers"), host(80), REGISTRY, CATALOGUE)
    assert forced.backend.name == "transformers"
    with pytest.raises(DeviceTooSmall, match="transformers"):
        resolve_execution(spec, ENTRY, _profile(tmp_path, "transformers"), host(48), REGISTRY, CATALOGUE)
    with pytest.raises(DeviceTooSmall, match="vllm"):
        resolve_execution(spec, ENTRY, _profile(tmp_path), host(24), REGISTRY, CATALOGUE)
