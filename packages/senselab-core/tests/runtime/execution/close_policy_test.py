"""The packaged `close` identity policy: precisions from the comparison tolerances, graph inputs keyed under it."""

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
from content_keys_fixture import (
    EMBEDDED,
    EMBEDDED_EDGES,
    USE,
    packaged,  # noqa: F401 - the autouse fixture of every test here
)
from content_keys_fixture import config_of as _config
from content_keys_fixture import graph_of as _graph
from content_keys_fixture import keys_of as _keys
from content_keys_fixture import planned as _plan
from content_keys_fixture import ran as _run
from content_keys_fixture import terminal as _terminal
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import Keyed, content_identity, input_identity, source_identity
from senselab_core.kernel.identity import (
    EXACT,
    EXACT_SLICE,
    RELATIVE_FLOOR,
    Grid,
    IdentityPolicy,
    TypeHasher,
    bucket,
    bucket_edge,
    quantised,
)
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, type_tag, wire_form
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile
from senselab_core.runtime.execution.executor import EntryAddress, PortRef
from senselab_core.runtime.execution.nodes import (
    checksum_of,
    input_refs,
    node_class,
    node_inputs,
    plan_config,
    plan_keys,
)
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.identity_policies import (
    identity_policy,
    register_identity_policy,
    unregister_identity_policy,
)
from senselab_core.runtime.planner import CALL_NODE, Plan, plan
from senselab_core.testing.pools import POOL_PROFILE
from senselab_core.testing.values import samples_of

CLOSE = "close"
NOISE_ULPS = 4  # invariant: a few units in the last place, the noise of one computation on two platforms
PROPERTY_SEED = 11  # invariant: any seed; the pairs only have to cover each grid's linear and relative regions
PROPERTY_PAIRS = 2000  # invariant: enough pairs per grid that both regions and both signs are drawn
SPAN = 1000  # invariant: wide enough to reach the relative region of every grid and many linear buckets
VECTOR = 0.25  # invariant: the centre of a 0.1-wide bucket, far from either edge


def _close_types() -> list[str]:
    return sorted(identity_policy(CLOSE).types)


def _type_of(tag: str) -> type[Frozen]:
    return next(cls for cls in WIRE_FORMATS.values() if type_tag(cls) == tag)


def _nudged(value: object, grid: Grid) -> object:
    """Return `value` moved `NOISE_ULPS` places in the direction that keeps its bucket.

    An integer moves by 1 under a whole-number linear grid wider than 2; under any other grid it cannot move by less
    than the precision and is returned as it is.
    """
    a = numpy.asarray(value)
    if a.dtype.kind in "iu" and not (grid.relative == 0 and grid.step.is_integer() and grid.step > 2):
        return value
    out = numpy.empty_like(a)
    for i, x in numpy.ndenumerate(a):
        moves = [x + 1, x - 1] if a.dtype.kind in "iu" else [x, x]
        if a.dtype.kind == "f":
            for _ in range(NOISE_ULPS):
                moves = [
                    numpy.nextafter(moves[0], a.dtype.type(numpy.inf)),
                    numpy.nextafter(moves[1], a.dtype.type(-numpy.inf)),
                ]
        out[i] = next(y for y in moves if bucket(y, grid) == bucket(x, grid))
    return out if isinstance(value, numpy.ndarray) else out.item()


def _noisy(node: object, hasher: TypeHasher, path: str = "") -> object:
    """Return wire form `node` with each leaf `hasher` quantises nudged within its bucket, and no derived identity."""
    if isinstance(node, Mapping):
        children = ((k, v, f"{path}.{k}" if path else str(k)) for k, v in node.items())
        return {k: _noisy(v, hasher, p) for k, v, p in children if p != "identity"}
    if isinstance(node, list | tuple):
        return [_noisy(v, hasher, f"{path}[{i}]") for i, v in enumerate(node)]
    numeric = isinstance(node, numpy.ndarray | int | float) and not isinstance(node, bool)
    grid = hasher.grid(path) if numeric else None
    return node if grid is None else _nudged(node, grid)


def _downstream_key(placed: Plan, identity: Keyed, entry: str) -> str:
    """Return the checksum of node `u` of `placed` reading a port of `identity` from the entry of checksum `entry`."""
    given = node_inputs(placed, "u", plan_config(placed).identity_policy)
    address = EntryAddress(checksum=f"python-{entry * 64}", fingerprint=entry * 64)
    ref = PortRef(entry=address, port="vector", port_identity=identity.identity, port_hasher=identity.hasher)
    return checksum_of(node_class(placed, "u", given)(**given.given(), in_vector=ref))


@pytest.mark.contract
@pytest.mark.parametrize("tag", _close_types())
def test_float_output_within_tolerance_reuses_downstream(tag: str) -> None:
    """An output differing by a few ulps from another has its content identity, so the job reading it has one key."""
    close = identity_policy(CLOSE)
    placed, _ = _plan(_graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]"), [{"number": "1"}], _config(CLOSE))
    moved = 0
    for value in samples_of(_type_of(tag)):
        if source_identity(value) is not None:
            continue
        noisy = from_wire_form(cast(Mapping[str, Any], _noisy(wire_form(value), close.hasher(tag))))
        if input_identity(noisy) == input_identity(value):
            continue
        moved += 1
        held, near = content_identity(value, close), content_identity(noisy, close)
        assert held == near and held.hasher != EXACT_SLICE
        assert _downstream_key(placed, held, "1") == _downstream_key(placed, near, "2")
    assert moved


def _draw(rng: random.Random, grid: Grid) -> float:
    """Return a value of either sign up to `SPAN` seams from 0; a grid of no `relative` has its seam at the floor's."""
    seam = grid.step / (grid.relative or RELATIVE_FLOOR)
    return rng.choice((-1, 1)) * rng.uniform(0, SPAN * seam)


@pytest.mark.contract
def test_boundary_value_misses_never_wrong_hit(tmp_path: Path) -> None:
    """A value just across a bucket edge misses and reruns; values farther apart than the precision never share one."""
    grid = identity_policy(CLOSE).hasher("embedding@1").precision["vector"]
    below, above = bucket_edge(grid, VECTOR)
    graph = _graph(EMBEDDED, EMBEDDED_EDGES, number="list[json]")
    placed, values = _plan(graph, [{"number": repr(below)}], _config(CLOSE))
    first, _, _ = _run(placed, values, tmp_path / "below")
    across, across_values = _plan(graph, [{"number": repr(above)}], _config(CLOSE))
    second, _, events = _run(across, across_values, tmp_path / "above", results=tmp_path / "below" / "pool" / "store")
    assert first.done and second.done and _keys(first, "u") != _keys(second, "u")
    assert _terminal(events, "u") == [("finished", None)]
    rng = random.Random(PROPERTY_SEED)
    for tag, hasher in identity_policy(CLOSE).types.items():
        for field, held in hasher.precision.items():
            for _ in range(PROPERTY_PAIRS):
                a = _draw(rng, held)
                b = a + rng.choice((-1, 1)) * (held.step + held.relative * abs(a)) * rng.uniform(2.0, 8.0)
                assert quantised(a, held) != quantised(b, held), (tag, field, a, b)


@pytest.mark.logic
def test_an_rtol_below_the_floor_never_shares_a_digest_beyond_the_tolerance() -> None:
    """Under `close` at `rtol` 1e-15, embeddings farther apart than `atol + rtol * |x|` above the seam differ."""
    config = RunConfig(
        config=RunConfigFile.load(
            {"identity": {"policy": CLOSE}, "thresholds": {"embedding": {"atol": 1e-9, "rtol": 1e-15}}}
        )
    )
    held, near = (Embedding(vector=[v], space="s") for v in (1e6, 1e6 + 1e-8))
    policy = config.identity_policy
    assert content_identity(held, policy).identity != content_identity(near, policy).identity


def _embedding_call(vector: float, config: RunConfig) -> tuple[Plan, dict[str, object]]:
    """Return a plan of `USE` reading an in-memory embedding of `[vector]`, and its bound values."""
    call = TaskCall.model_validate({"task": USE.name, "inputs": {"vector": Embedding(vector=[vector], space="m")}})
    placed = plan(call, config=config, execution=POOL_PROFILE)
    return placed, bind_sources(placed)


@pytest.mark.contract
def test_in_memory_graph_input_within_tolerance_hits_under_close(tmp_path: Path) -> None:
    """An in-memory graph input a few ulps from a stored job's is served under `close` and reruns under `bytes`."""
    near_value = float(numpy.nextafter(VECTOR, numpy.inf))
    store = tmp_path / "first" / "pool" / "store"
    for policy, expected in ((CLOSE, ("cache_hit", "exact")), ("bytes", ("finished", None))):
        placed, values = _embedding_call(VECTOR, _config(policy))
        first, _, _ = _run(placed, values, tmp_path / "first", results=store)
        near, near_values = _embedding_call(near_value, _config(policy))
        again, _, events = _run(near, near_values, tmp_path / f"near-{policy}", results=store)
        assert first.done and again.done and near.manifest != placed.manifest
        assert _terminal(events, CALL_NODE) == [expected]


@pytest.mark.logic
def test_manifest_and_plan_hash_independent_of_policy() -> None:
    """The manifest and the plan hash are one under every policy; a quantised graph input's key is not."""
    exact, exact_values = _embedding_call(VECTOR, _config("bytes"))
    close, close_values = _embedding_call(VECTOR, _config(CLOSE))
    assert exact.manifest == close.manifest and exact.hash == close.hash and exact_values == close_values
    assert plan_keys(exact, input_refs(exact, exact_values)) != plan_keys(close, input_refs(close, close_values))


@pytest.mark.logic
def test_user_registered_policy_changes_keys() -> None:
    """A registered policy, and one a run config defines, key a quantised input under their own hashers."""
    coarse = Grid(step=1.0, relative=0.0)
    mine = IdentityPolicy(
        name="close-policy-mine", types={"embedding@1": TypeHasher(canonical="quantised", precision={"vector": coarse})}
    )
    register_identity_policy(mine)
    try:
        keys = {}
        for name in ("bytes", CLOSE, mine.name):
            placed, values = _embedding_call(VECTOR, _config(name))
            keys[name] = plan_keys(placed, input_refs(placed, values))
        section = {"policy": "own", "policies": {"own": {"embedding@1": {"canonical": "quantised"}}}}
        own = RunConfig(config=RunConfigFile.load({"identity": section, "thresholds": {"embedding": {"atol": 0.5}}}))
        placed, values = _embedding_call(VECTOR, own)
        keys["own"] = plan_keys(placed, input_refs(placed, values))
    finally:
        unregister_identity_policy(mine.name)
    assert len({tuple(sorted(k.values())) for k in keys.values()}) == len(keys)
    assert own.config_hash != _config(CLOSE).config_hash


@pytest.mark.logic
def test_close_precisions_come_from_comparison_tolerances() -> None:
    """Each `close` hasher's grids are its type's close fields at the run config's thresholds, `atol` as the step."""
    for thresholds in (
        RunConfigFile.load().thresholds,
        RunConfigFile.load({"thresholds": {"time_ns": {"atol": 5e6}}}).thresholds,
    ):
        close = identity_policy(CLOSE, thresholds)
        for tag, hasher in close.types.items():
            expected = {
                pattern: Grid(
                    step=thresholds.by_name[str(rule.threshold)].atol,
                    relative=thresholds.by_name[str(rule.threshold)].rtol,
                )
                for pattern, rule in COMPARISONS[tag].fields
                if rule.kind == "close" and thresholds.by_name[str(rule.threshold)].atol > 0
            }
            assert dict(hasher.precision) == expected and expected, tag


@pytest.mark.logic
def test_bytewise_stable_type_is_exact_under_close() -> None:
    """A type `close` does not quantise is hashed exact under it: one identity under `bytes` and `close`."""
    close = identity_policy(CLOSE)
    stable = sorted({str(type_tag(c)) for c in WIRE_FORMATS.values()} - set(close.types))
    assert stable
    for tag in stable:
        assert close.hasher(tag) == EXACT
        for value in samples_of(_type_of(tag)):
            assert content_identity(value, close) == content_identity(value, identity_policy("bytes"))
            assert content_identity(value, close).hasher == EXACT_SLICE
