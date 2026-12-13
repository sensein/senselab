"""`call_identity_of`, a call and its placement to its `CallIdentity`, and `environment_input`."""

from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import BackendParams, BackendSpec, Env, TaskParams, TaskSpec
from senselab_core.kernel.identity import CallIdentity, EnvLock, IdentityPolicy, policy_slice
from senselab_core.kernel.plan import slice_identity
from senselab_core.runtime.keys import (
    Call,
    MissingProfileSlice,
    Placement,
    call_identity_of,
    environment_input,
    profile_slices,
)

TASK = TaskSpec(name="t", version="1", kind="transform", inputs={"audio": "Audio"}, outputs={}, params=TaskParams)
CALL = Call(task=TASK, params=TaskParams(), inputs={"audio": "content:" + "a" * 64})
LOCK = "1" * 64


class _Beam(BackendParams):
    beam: int = 1


def _placement(**backend: object) -> Placement:
    spec = BackendSpec(
        task="t",
        name="b",
        version="1",
        stack="fake",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=False,
        worker="senselab_worker.fake",
        load_stub={},
        params=_Beam,
        **backend,
    )
    return Placement(backend=spec, backend_params=_Beam(), device="cpu", batch_formation="sorted:8", chunk_grid="30s")


@pytest.mark.logic
def test_output_affecting_enters_key_only_when_declared() -> None:
    """A placement's batch formation and chunk grid reach the call identity only when the backend declares them."""
    undeclared = _placement()
    key = call_identity_of(CALL, undeclared)
    assert (key.batch_formation, key.chunk_grid) == (None, None)
    other = replace(undeclared, batch_formation="sorted:16", chunk_grid="10s")
    assert call_identity_of(CALL, other).digest() == key.digest()
    declared = _placement(output_affecting=("batch_formation", "chunk_grid"))
    key = call_identity_of(CALL, declared)
    assert (key.batch_formation, key.chunk_grid) == ("sorted:8", "30s")
    assert call_identity_of(CALL, replace(declared, batch_formation="other")).digest() != key.digest()
    assert call_identity_of(CALL, replace(declared, chunk_grid="other")).digest() != key.digest()


@pytest.mark.logic
def test_bucket_index_is_not_in_the_key() -> None:
    """Two buckets of one grid give one call identity; another grid another; an indexed bucket is refused."""
    declared = _placement(output_affecting=("batch_formation",))
    one, two = (call_identity_of(CALL, replace(declared, batch_formation=f"bucket:g1:{i}")) for i in (0, 7))
    assert one == two and one.batch_formation == "bucket:g1"
    assert call_identity_of(CALL, replace(declared, batch_formation="bucket:g2:0")) != one
    with pytest.raises(ValidationError, match="formation class"):
        CallIdentity.model_validate({**one.model_dump(), "batch_formation": "bucket:g1:0"})


@pytest.mark.logic
def test_backend_version_enters_key() -> None:
    """The backend's name, version and params reach the call identity."""
    placement = _placement()
    key = call_identity_of(CALL, placement)
    assert (key.backend, key.backend_version, dict(key.backend_params)) == ("b", "1", {"beam": 1})
    bumped = replace(placement, backend=placement.backend.model_copy(update={"version": "2"}))
    assert call_identity_of(CALL, bumped).digest() != key.digest()
    tuned = replace(placement, backend_params=_Beam(beam=4))
    assert call_identity_of(CALL, tuned).digest() != key.digest()


@pytest.mark.logic
def test_inputs_are_not_in_the_call_identity() -> None:
    """A call's inputs are its node's other inputs, never its call identity's."""
    other = replace(CALL, inputs={"audio": "content:" + "b" * 64})
    assert call_identity_of(other, _placement()) == call_identity_of(CALL, _placement())


@pytest.mark.logic
def test_declared_slices_reach_the_key_by_identity() -> None:
    """A task's declared slices are cut by dotted path, keyed by identity, and enter the key; nothing else is read."""
    reads = TaskSpec.model_validate({**dict(TASK), "profile_slices": ("run.agg.name", "dataset.fitted.onset")})
    profile = DatasetProfile(name="toy", fitted={"onset": 0.5, "peak": 1.0})
    cut = profile_slices(reads, {"agg": {"name": "mean"}, "x": 1}, profile)
    assert cut == {"run.agg.name": slice_identity("mean"), "dataset.fitted.onset": slice_identity(0.5)}
    assert profile_slices(reads, {"agg": {"name": "mean"}}, DatasetProfile(name="other", fitted={"onset": 0.5})) == cut
    key = call_identity_of(replace(CALL, profile_slices=cut), _placement())
    assert dict(key.profile_slices) == cut
    with pytest.raises(MissingProfileSlice, match="no dataset profile"):
        profile_slices(reads, {"agg": {"name": "mean"}})
    with pytest.raises(MissingProfileSlice, match="'name'"):
        profile_slices(reads, {"agg": {}}, profile)


@pytest.mark.logic
@pytest.mark.parametrize(
    "field,value",
    [
        ("device", "cuda"),
        ("why", "another reason"),
        ("resource_class", "gpu:h100"),
        ("batch_size", 16),
        ("partition", "${GPU_PARTITION}"),
    ],
)
def test_nonkey_placement_fields_never_in_key(field: str, value: Any) -> None:  # noqa: ANN401 - a field value
    """Varying a placement field the call identity does not read leaves it, with and without output-affecting ones."""
    for declared in ((), ("batch_formation", "chunk_grid")):
        base = _placement(output_affecting=declared)
        varied = replace(base, **{field: value})
        assert call_identity_of(CALL, varied) == call_identity_of(CALL, base)


@pytest.mark.logic
def test_environment_mode_is_per_backend() -> None:
    """A backend's own entry wins over `*`; a backend of neither is `context`, and only `keyed` gives an input."""
    policy = IdentityPolicy(name="p", environment={"b": "keyed", "*": "context"})
    assert environment_input(policy, _placement(), LOCK) == EnvLock(digest=LOCK)
    other = _placement().backend.model_copy(update={"name": "c"})
    assert environment_input(policy, replace(_placement(), backend=other), LOCK) is None
    assert IdentityPolicy(name="q", environment={}).environment_mode("b") == "context"
    assert environment_input(IdentityPolicy(name="d"), _placement(), LOCK) is None


@pytest.mark.logic
def test_keyed_lock_is_not_in_the_policy_slice() -> None:
    """A `keyed` environment mode changes the policy's digest, never its slice over hashers."""
    context, keyed = IdentityPolicy(name="p"), IdentityPolicy(name="p", environment={"*": "keyed"})
    assert policy_slice(context.types) == policy_slice(keyed.types) and context.digest() != keyed.digest()
