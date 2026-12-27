"""The keys that were fixed parameters: each is in both packaged profiles, required, and obeyed (P-34)."""

import json
import os
import signal
import subprocess
import tomllib
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import senselab_core
import yaml
from lease_clock_fixture import ManualClock
from pydantic import ValidationError
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime import envs, hardware, locks
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import supervisor as supervisor_module
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.profiles import ExecutionProfile, UnknownProfileKey
from senselab_core.runtime.vllm_server import VllmServer, VllmStartError
from senselab_core.testing.leases import packaged_lease

PACKAGED = Path(senselab_core.__file__).parent / "runtime" / "data" / "profiles"
PROFILE = ExecutionProfile.packaged()
KEYS = {
    "lease": ["missed_beats", "wait_s", "poll_s", "record_attempts", "dir_mode"],
    "pool": [
        "first_poll_s",
        "poll_cost_factor",
        "idle_polls",
        "cancel_check_s",
        "event_poll_s",
        "no_progress_s",
        "start_deadline_s",
        "start_deadline_failures",
    ],
    "supervisor": ["reap_poll_s", "exit_bound_s"],
    "timeouts": ["fetch_s"],
    "store": ["commit_attempts"],
    "vllm": ["startup_s", "poll_s", "request_s", "stop_s", "health_s"],
    "worker": ["hello_s", "exit_poll_s", "stop_s", "kill_s", "join_s", "settle_s"],
}
PAIRS = [(section, key) for section, keys in KEYS.items() for key in keys]


@pytest.mark.logic
@pytest.mark.parametrize("name", ["laptop", "slurm"])
def test_both_packaged_profiles_carry_every_key(name: str) -> None:
    """The generic profiles, the local one and the Slurm template, set each key; no value is a site's figure."""
    raw = yaml.safe_load((PACKAGED / f"{name}@1.yaml").read_text())
    assert [(s, k) for s, k in PAIRS if k not in raw[s]] == []


@pytest.mark.logic
@pytest.mark.parametrize(("section", "key"), PAIRS)
def test_a_profile_missing_a_key_is_refused(section: str, key: str) -> None:
    """A key has no default: a profile without it fails validation, naming it."""
    document = PROFILE.model_dump(mode="json")
    del document[section][key]
    with pytest.raises(ValidationError, match=key):
        ExecutionProfile.model_validate(document)


@pytest.mark.logic
def test_the_pools_waits_between_polls_are_the_profiles() -> None:
    """`poll_s`, `first_poll_s` and `poll_cost_factor` reach pydra's pool as the profile sets them."""
    waits = {"poll_s": 7.0, "first_poll_s": 3.0, "poll_cost_factor": 11.0}
    given = warm.settings(ExecutionProfile.load("laptop", {"pool": waits}), 0.0)
    assert {key: getattr(given, key) for key in waits} == waits


@pytest.mark.logic
def test_a_first_poll_longer_than_the_longest_is_refused() -> None:
    """A profile whose `first_poll_s` exceeds its `poll_s` does not load."""
    with pytest.raises(ValueError, match=r"first_poll_s 0\.25 exceeds poll_s 0\.05"):
        ExecutionProfile.load("laptop", {"pool": {"poll_s": 0.05}})


@pytest.mark.logic
def test_the_package_ships_no_equivalence_table_and_no_site_profile() -> None:
    """The wheel's tree holds no `equivalence.yaml`; its only profiles are the two generic ones."""
    package = Path(senselab_core.__file__).parent
    assert [p for p in package.rglob("*") if "equivalence" in p.name and p.suffix in {".yaml", ".yml"}] == []
    assert sorted(p.name for p in PACKAGED.iterdir() if p.suffix == ".yaml") == ["laptop@1.yaml", "slurm@1.yaml"]
    forbidden = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    assert "benchmarks" not in str(forbidden.get("tool", {}).get("hatch", {}).get("build", {}))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("section", "key", "known"),
    [
        ("store", "probe_bound_s", r"known: \['commit_attempts'\]"),
        ("store", "probe_poll_s", r"known: \['commit_attempts'\]"),
        ("store", "clock_tolerance_s", r"known: \['commit_attempts'\]"),
        ("lease", "remove_attempts", "did you mean 'record_attempts'"),
    ],
)
def test_a_removed_key_is_refused_naming_it_and_the_known_keys(section: str, key: str, known: str) -> None:
    """A profile that still sets a removed key is `UnknownProfileKey`, naming the key and what the section holds."""
    with pytest.raises(UnknownProfileKey, match=rf"{section}\.{key}.*{known}"):
        ExecutionProfile.load("laptop", {section: {key: 1}})


@pytest.mark.logic
@pytest.mark.parametrize(
    "section",
    sorted(
        name
        for name, field in ExecutionProfile.model_fields.items()
        if isinstance(field.annotation, type) and issubclass(field.annotation, Frozen)
    ),
)
def test_an_unknown_key_of_every_section_is_refused_by_name(section: str) -> None:
    """Every section typed as a settings model has its keys checked by the loader, not left to model validation."""
    with pytest.raises(UnknownProfileKey, match=rf"{section}\.retired_key"):
        ExecutionProfile.load("laptop", {section: {"retired_key": 1}})


@pytest.mark.logic
def test_missed_beats_is_at_least_one() -> None:
    """`lease.missed_beats` of 0 is refused; pydra's lease bound reads it (`storage_bound_test`)."""
    lease = packaged_lease(300, 0.33, 60)
    assert lease.missed_beats == 1
    with pytest.raises(ValidationError):
        JobLease.model_validate({**lease.model_dump(), "missed_beats": 0})


@pytest.mark.logic
def test_a_wait_for_a_lease_is_bounded_by_wait_s_and_polled_from_poll_s(
    tmp_path: Path, lease_clock: Callable[..., ManualClock]
) -> None:
    """A second taker first polls after `poll_s`, backs off, and gives up after `wait_s` unrenewed, on the clock."""
    settings = packaged_lease(100.0, 0.3, wait_s=103.0, poll_s=0.5)
    resource, clock = tmp_path / "thing", lease_clock()
    with locks.lease(resource, settings=locks.settings(settings), clock=clock):
        with pytest.raises(locks.LeaseTimeout):
            with locks.lease(resource, settings=locks.settings(settings), clock=clock):
                pass
    assert clock.slept[:3] == [0.5, 1.0, 2.0] and sum(clock.slept) == pytest.approx(settings.wait_s)


@pytest.mark.logic
def test_a_lease_directory_is_made_with_dir_mode(tmp_path: Path) -> None:
    """A lease taken with the profile's `dir_mode` has that mode, not a constant."""
    settings = PROFILE.lease.model_copy(update={"dir_mode": "0700"})
    with locks.lease(tmp_path / "thing", settings=locks.settings(settings), mode=settings.mode) as held:
        assert os.stat(held.lockfile).st_mode & 0o7777 == 0o700
    assert settings.mode == 0o700 and PROFILE.lease.mode == 0o2770


@pytest.mark.logic
def test_run_wait_polls_every_event_poll_s(tmp_path: Path, lease_clock: Callable[..., ManualClock]) -> None:
    """`Run.wait` reads the event log every `pool.event_poll_s` of the pool section it was given."""
    pool = PROFILE.pool.model_copy(update={"event_poll_s": 2.0})
    clock = lease_clock()
    assert not Run(tmp_path, profile=PROFILE.model_copy(update={"pool": pool}), clock=clock).wait(7.0).done
    assert clock.slept == [2.0, 2.0, 2.0, 1.0]


@pytest.mark.logic
def test_the_keeper_polls_its_reaping_every_reap_poll_s(lease_clock: Callable[..., ManualClock]) -> None:
    """A keeper that outlasts its stop bound is polled every `reap_poll_s` on the clock, then killed."""
    settings = PROFILE.supervisor.model_copy(update={"reap_poll_s": 1.0})
    clock = lease_clock()
    keeper = supervisor_module.Keeper(settings, clock)
    child = subprocess.Popen(["sleep", "30"])  # noqa: S607 - a child that outlasts the bound
    keeper.pid = child.pid
    try:
        keeper.stop(3.0)
    except ChildProcessError:
        pass
    assert clock.slept == [1.0] * 4
    child.kill()
    child.wait()


@pytest.mark.logic
def test_a_supervisor_leaves_within_exit_bound_s() -> None:
    """A supervisor takes its exit bound from its settings."""
    settings = PROFILE.supervisor.model_copy(update={"exit_bound_s": 9.0})
    assert supervisor_module.Supervisor(settings=settings)._keeper.settings.exit_bound_s == 9.0


@pytest.mark.logic
def test_a_torch_index_request_waits_timeout_s(monkeypatch: pytest.MonkeyPatch) -> None:
    """`compile_lock`'s index reads are bounded by `timeout_s`."""
    seen: list[float] = []

    def urlopen(url: str, timeout: float) -> Any:  # noqa: ANN401
        seen.append(timeout)
        raise OSError("stop here")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match="stop here"):
        envs._wheel_on_index("torch", "1", "cpu", "3.12", ("x",), 11.0)
    assert seen == [11.0]


@pytest.mark.logic
def test_a_hardware_probe_is_bounded_by_its_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """`probe_hardware` runs `nvidia-smi` within `timeout_s`; the packaged `sizing.device_query_s` when None."""
    seen: list[float] = []

    def run(cmd: list[str], **kwargs: Any) -> Any:  # noqa: ANN401
        seen.append(kwargs["timeout"])
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", run)
    hardware.probe_hardware(timeout_s=3.5)
    hardware.probe_hardware()
    assert set(seen) == {3.5, PROFILE.sizing.device_query_s}


class _Popen:
    pid = 4242

    def __init__(self) -> None:
        self.waited: list[float | None] = []

    def poll(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        self.waited.append(timeout)
        return 0


class _Reply:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "_Reply":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


@pytest.mark.logic
def test_the_vllm_keys_bound_startup_the_poll_the_health_read_the_stop_and_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease_clock: Callable[..., ManualClock]
) -> None:
    """Each `vllm` key is obeyed: start-up wait, health poll, health read, stop grace and request bound."""
    sha = "a" * 40
    settings = {
        "max_model_len": 4096,
        "max_num_seqs": 4,
        "dtype": "bfloat16",
        "device_memory_bytes": 40 * 2**30,
        "unbudgeted_bytes": 2 * 2**30,
        "kv_cache_dtype": "auto",
        "generation_config": "vllm",
        "limit_mm_per_prompt": {"image": 0},
        "enable_prefix_caching": False,
        "flashinfer_sampler": False,
    }
    update = {"startup_s": 3.0, "poll_s": 1.0, "health_s": 6.0, "stop_s": 8.0, "request_s": 9.0}
    clock = lease_clock()
    env = EnvHandle(
        python=str(tmp_path / "bin" / "python"), python_version="3.12", lock_sha="l", wheel_set="w", torch_index=None
    )
    model = ResolvedModel(ref=ModelRef.parse(f"org/model@{sha}"), identity=sha)
    server = VllmServer(
        env,
        model,
        settings,
        start_lock_dir=tmp_path,
        start_margin_s=1,
        lease=PROFILE.lease,
        vllm=PROFILE.vllm.model_copy(update=update),
        clock=clock,
    )
    popen = _Popen()
    server.url = "http://127.0.0.1:1"
    server._server = popen  # type: ignore[assignment]
    asked: list[float] = []

    def refuse(self: urllib.request.OpenerDirector, request: Any, data: Any = None, timeout: float = 0.0) -> Any:  # noqa: ANN401
        asked.append(timeout)
        if "/health" in str(request):
            raise OSError("not up")
        body = json.dumps({"model": server.served_name}).encode()
        return _Reply(body)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)
    with pytest.raises(VllmStartError, match="within 3s"):
        server._await_health()
    assert clock.slept == [1.0] * 4 and set(asked) == {6.0}
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    server.attestation = SimpleNamespace(served_model=server.served_name)  # type: ignore[assignment]
    asked.clear()
    server.chat([{"role": "user", "content": "x"}], sampling={})
    assert asked == [9.0]
    server.stop()
    assert popen.waited == [8.0, None] and sent[0][1] == signal.SIGTERM


@pytest.mark.logic
def test_profile_sections_are_frozen() -> None:
    """A section is a value: a key is not set after load."""
    with pytest.raises(ValidationError):
        PROFILE.lease.wait_s = 1.0  # type: ignore[misc]
    assert isinstance(PROFILE.lease, JobLease) and isinstance(Mapping, type)


@pytest.mark.logic
def test_a_lease_wait_shorter_than_a_dead_holders_break_is_refused() -> None:
    """`wait_s` must outlast `stale_after_s + attribute_delay_s`, the time to break a dead holder's lease."""
    document = {**PROFILE.lease.model_dump(), "attribute_delay_s": 60.0}
    JobLease.model_validate({**document, "wait_s": 360.0})
    with pytest.raises(ValidationError, match="wait_s"):
        JobLease.model_validate({**document, "wait_s": 359.0})


@pytest.mark.logic
def test_the_grace_of_a_timed_out_call_reaches_the_pool_and_a_9_0_profile_needs_none() -> None:
    """The key is optional since `execution-profile@9.1`; without it the pool keeps its own."""
    given = ExecutionProfile.load("laptop", {"pool": {"timeout_grace_s": 3}})
    assert warm.settings(given, 0.0).timeout_grace == 3
    older = {**ExecutionProfile.load("laptop").model_dump(mode="json"), "format": "execution-profile@9.0"}
    del older["pool"]["timeout_grace_s"], older["written"]
    read = ExecutionProfile.model_validate(older)
    assert read.pool.timeout_grace_s is None
    assert warm.settings(read, 0.0).timeout_grace == type(warm.settings(read, 0.0))().timeout_grace
