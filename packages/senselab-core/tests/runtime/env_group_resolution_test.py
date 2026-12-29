"""The env grouping: an env resolves to its group's, a group locks its members' union, a change is recorded."""

import sys
from pathlib import Path

import pytest
from senselab_core.kernel.declare import BackendParams, BackendSpec, Env, TaskParams, TaskSpec
from senselab_core.kernel.identity import EnvLock, ExecutionContext, IdentityPolicy
from senselab_core.runtime.envs import (
    EnvGrouping,
    EnvLockError,
    LockInputs,
    ensure_env,
    grouped_inputs,
    lock_digest,
)
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.keys import Call, Placement, call_identity_of, environment_input
from senselab_core.runtime.profiles import Envs
from senselab_core.runtime.uv import Uv
from senselab_core.testing.leases import packaged_lease

pytestmark = pytest.mark.logic

FAKE_UV = Uv((sys.executable, str(Path(__file__).with_name("fake_uv_fixture.py"))))
LEASE: JobLease = packaged_lease(30.0, 0.01, 0)
GROUPS = "format: env-grouping@1\ngroups:\n- name: speech\n  envs: [pyannote, speechbrain]\n"


def _env(name: str, *requirements: str, python: str = "3.12", cuda: tuple[int, int] | None = None) -> LockInputs:
    return LockInputs(name, requirements, python, "2026-10-02T00:00:00Z", max_cuda=cuda, base=("numpy",))


def test_grouping_resolves_an_env_to_its_group() -> None:
    """A member's env becomes its group's of the same kind; a host env and an env in no group are unchanged."""
    grouping = EnvGrouping.parse(GROUPS)
    assert grouping.resolve(Env.isolated("pyannote")) == Env.isolated("speech")
    assert grouping.resolve(Env.server("speechbrain")) == Env.server("speech")
    assert grouping.resolve(Env.isolated("crisperwhisper")) == Env.isolated("crisperwhisper")
    assert grouping.resolve(Env.host()) == Env.host()
    assert grouping.group_of("speech") == "speech"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("format: env-grouping@2\ngroups: []\n", "format"),
        ("format: env-grouping@1\ngroups:\n- {name: A, envs: [a]}\n", "name"),
        ("format: env-grouping@1\ngroups:\n- {name: g, envs: []}\n", "no envs"),
        ("format: env-grouping@1\ngroups:\n- {name: g, envs: [a]}\n- {name: h, envs: [a]}\n", "more than one group"),
        ("format: env-grouping@1\ngroups:\n- {name: g, envs: [a]}\n- {name: g, envs: [b]}\n", "twice"),
        ("format: env-grouping@1\ngroups:\n- {name: b, envs: [a]}\n- {name: g, envs: [b]}\n", "shadows"),
        ("format: env-grouping@1\ngroups:\n- {name: g, envs: [a], extra: 1}\n", "keys"),
    ],
)
def test_a_malformed_grouping_is_refused(text: str, match: str) -> None:
    """Another format, a bad or repeated name, an empty group, an env in two groups and a name shadowing an env fail."""
    with pytest.raises(EnvLockError, match=match):
        EnvGrouping.parse(text)


def test_group_inputs_carry_every_member_requirement() -> None:
    """A group's lock inputs are the union of its members', named by the group; a lone member keeps its digest."""
    envs = {"a": _env("a", "x", "y"), "b": _env("b", "y", "z"), "c": _env("c", "w")}
    grouping = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: ab, envs: [a, b]}\n")
    got = grouped_inputs(envs, grouping)
    assert sorted(got) == ["ab", "c"]
    assert got["ab"].name == "ab" and got["ab"].requirements == ("x", "y", "z")
    assert lock_digest(got["c"]) == lock_digest(envs["c"])


@pytest.mark.parametrize(
    ("other", "reason"),
    [(_env("b", "z", python="3.13"), "python"), (_env("b", "z", cuda=(12, 8)), "max_cuda")],
)
def test_envs_of_another_python_or_cuda_ceiling_cannot_be_one_group(other: LockInputs, reason: str) -> None:
    """The grouping is refused, naming the reason, rather than locked under one member's settings."""
    grouping = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: ab, envs: [a, b]}\n")
    with pytest.raises(EnvLockError, match=reason):
        grouped_inputs({"a": _env("a", "x"), "b": other}, grouping)


def test_a_group_resolves_at_the_later_upload_cutoff_whatever_the_member_order() -> None:
    """A group's cutoff is its latest member's, not the first listed."""
    envs = {"a": _env("a", "x"), "b": LockInputs("b", ("z",), "3.12", "2026-10-10T00:00:00Z", base=("numpy",))}
    for members in ("[a, b]", "[b, a]"):
        grouping = EnvGrouping.parse(f"format: env-grouping@1\ngroups:\n- {{name: ab, envs: {members}}}\n")
        assert grouped_inputs(envs, grouping)["ab"].exclude_newer == "2026-10-10T00:00:00Z"


def test_a_grouping_naming_an_env_without_inputs_is_refused() -> None:
    """A group member must have lock inputs, so a typo cannot drop a backend's requirements."""
    grouping = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: ab, envs: [a, typo]}\n")
    with pytest.raises(EnvLockError, match="typo"):
        grouped_inputs({"a": _env("a", "x")}, grouping)


class _Beam(BackendParams):
    beam: int = 1


def _placement(env: Env) -> Placement:
    spec = BackendSpec(
        task="t",
        name="b",
        version="1",
        stack="fake",
        env=env,
        devices=("cpu",),
        batch_invariant=False,
        worker="senselab_worker.fake",
        load_stub={},
        params=_Beam,
    )
    return Placement(backend=spec, backend_params=_Beam(), device="cpu")


def _context(tmp_path: Path, grouping: EnvGrouping, body: str) -> ExecutionContext:
    lock = tmp_path / f"{body}.txt"
    lock.write_text(
        "# senselab env lock: demo\n# python: 3.12\n# torch: none\n# torch-index: none\n"
        f"numpy==2.1.0 \\\n    --hash=sha256:{'0' * 64}\n# {body}\n"
    )
    handle = ensure_env(
        grouping.resolve(Env.isolated("demo")),
        lock,
        tmp_path / "envs",
        settings=Envs(server_start_margin_s=1.0),
        lease=LEASE,
        device="cpu",
        try_s=None,
        uv=FAKE_UV,
    )
    return ExecutionContext(
        **handle.context_fields(),
        platform="linux-x86_64",
        numerics={"device_kind": "cpu"},
        decoder=None,
        host="node",
        protocol="p",
        model_source=None,
        env_license=None,
    )


def test_group_change_changes_recorded_context_not_key(tmp_path: Path) -> None:
    """Grouping `demo` with another env changes the context (its group and lock) and leaves the call's key alone."""
    alone = EnvGrouping.parse("format: env-grouping@1\ngroups: []\n")
    grouped = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: demo-group, envs: [demo, other]}\n")
    before, after = _context(tmp_path, alone, "alone"), _context(tmp_path, grouped, "grouped")
    assert before.driver["env_group"] == "demo" and after.driver["env_group"] == "demo-group"
    assert before.env_lock != after.env_lock and before.fingerprint() != after.fingerprint()
    task = TaskSpec(name="t", version="1", kind="transform", inputs={"audio": "Audio"}, outputs={}, params=TaskParams)
    call = Call(task=task, params=TaskParams(), inputs={"audio": "content:" + "a" * 64})
    placement = _placement(Env.isolated("demo"))
    key = call_identity_of(call, placement).digest()
    assert call_identity_of(call, _placement(grouped.resolve(placement.backend.env))).digest() == key
    for context in (before, after):
        assert environment_input(IdentityPolicy(name="p"), placement, context.env_lock) is None
    keyed = IdentityPolicy(name="k", environment={"b": "keyed"})
    keys = [environment_input(keyed, placement, c.env_lock) for c in (before, after)]
    assert keys[0] == EnvLock(digest=before.env_lock) and keys[0] != keys[1]


def test_a_group_named_like_an_env_outside_it_is_refused() -> None:
    """A group may take a member's name, never that of an env it does not hold, or it would replace that env's lock."""
    envs = {"a": _env("a", "x"), "b": _env("b", "y"), "c": _env("c", "z")}
    refused = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: c, envs: [a, b]}\n")
    with pytest.raises(EnvLockError, match="'c'"):
        grouped_inputs(envs, refused)
    allowed = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: a, envs: [a, b]}\n")
    assert sorted(grouped_inputs(envs, allowed)) == ["a", "c"]


def test_envs_that_leave_out_different_distributions_cannot_be_one_group() -> None:
    """A distribution one member leaves out of its lock would be left out of a member that requires it."""
    leaving = LockInputs("a", ("x",), "3.12", "2026-10-02T00:00:00Z", excluded=("onnxruntime",))
    grouping = EnvGrouping.parse("format: env-grouping@1\ngroups:\n- {name: ab, envs: [a, b]}\n")
    with pytest.raises(EnvLockError, match="excluded"):
        grouped_inputs({"a": leaving, "b": _env("b", "onnxruntime")}, grouping)
    same = LockInputs("b", ("y",), "3.12", "2026-10-02T00:00:00Z", excluded=("onnxruntime",))
    assert grouped_inputs({"a": leaving, "b": same}, grouping)["ab"].excluded == ("onnxruntime",)
