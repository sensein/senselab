"""Absence compiled onto pydra: each port's `absent` mode is its pydra field's, and pydra propagates every `Absent`."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from elements_fixture import BOTH, DROPPED, FILLED, JOIN, KEPT, MAYBE, SOME, THRESHOLDED, TITLE, packaged_here
from runs_fixture import ended as _ended
from runs_fixture import run_results
from runs_fixture import run_served as _run
from runs_fixture import sent as _sent
from senselab_core.kernel import prov
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import absence
from senselab_core.runtime.execution.events import Event, run_dir_of
from senselab_core.runtime.execution.records import CHECKSUM_ATTRIBUTE, add_plan_entity
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.planner import NotRunYet, Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, session_root
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent
from senselab_core.vendor.pydra.engine.runner import AbsentNode, Round

pytestmark = pytest.mark.contract

NAMES = ("x", "content", "z")
"""Record names: `MAYBE` gives the second a content absence."""
NO_SPEECH = Absent(cause_class="content", cause="no-speech")
UNFITTED_PROFILE = DatasetProfile(name="unfitted", fitted={"threshold": None})
"""A profile whose `threshold` is not fitted, so a `THRESHOLDED` node is absent at plan time."""
PARTICIPANTS = ("p1", "p2", "p1")
"""The records' participants: the absent record is alone in its group."""


def _task(node: str, task: Any, **fields: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec and node fields
    return {"id": node, "task": task.name, "task_version": "1", **fields}


def _edge(source: str, target: str, kind: str = "plain", **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"source": source, "target": target, "kind": kind, **fields}


def _inner(node: str, task: Any, port: str) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    """Return a pipeline of one `task` node reading its input `port`, its `value` the pipeline's."""
    return {
        "inputs": {port: "json"},
        "nodes": [_task(node, task)],
        "edges": [_edge(f"input.{port}", f"{node}.{port}")],
        "outputs": {"value": f"{node}.value"},
    }


def _maybe(*extra: dict[str, Any]) -> dict[str, Any]:
    """Return a graph of `t` (`MAYBE`) mapped over the records' names, with the `extra` nodes and edges."""
    return {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", MAYBE), *(n for n in extra if "id" in n)],
        "edges": [_edge("input.name", "t.maybe", "map"), *(e for e in extra if "source" in e)],
    }


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(document: Mapping[str, Any], names: Sequence[str] = NAMES, profile: DatasetProfile | None = None) -> Plan:
    records = [
        Record(
            id=f"r{i}",
            entities={"participant": PARTICIPANTS[i % len(PARTICIPANTS)]},
            inputs={"name": ValueInput(value=n)},
        )
        for i, n in enumerate(names)
    ]
    return plan(
        Graph.model_validate(document),
        RecordSet(records),
        config=RunConfig(),
        dataset_profile=profile,
        execution=POOL_PROFILE,
    )


PROPAGATING = {
    "flat": (_maybe(_task("r", TITLE), _edge("t.value", "r.title")), "r", (1,)),
    "pipeline": (
        _maybe({"id": "p", "kind": "pipeline", "graph": _inner("r", TITLE, "title")}, _edge("t.value", "p.title")),
        "p/r",
        (1,),
    ),
    "over": (_maybe(_task("j", JOIN, over="participant"), _edge("t.value", "j.values")), "j", (1,)),
    "collect": (
        _maybe(
            _task("u", TITLE),
            _task("j", JOIN),
            _edge("input.name", "u.title", "map"),
            _edge("t.value", "j.values", "collect", position=0),
            _edge("u.value", "j.values", "collect", position=1),
        ),
        "j",
        (1,),
    ),
}


@pytest.mark.parametrize("shape", sorted(PROPAGATING))
def test_absent_propagates_without_dispatch(tmp_path: Path, shape: str) -> None:
    """A propagating reader of an absent value completes absent by pydra, never sent to the pool; others run."""
    document, reader, element = PROPAGATING[shape]
    outcome, _, events = _run(_plan(document), tmp_path)
    assert outcome.done and {e: a.canonical_digest() for e, a in outcome.absent[reader].items()} == {
        element: NO_SPEECH.canonical_digest()
    }
    assert element not in _sent(events, reader) and _sent(events, reader)
    assert _ended(events, reader)[element] == "absent"
    [event] = [e for e in events if e.node == reader and e.kind == "absent"]
    assert event.absent is not None and event.absent.canonical_digest() == NO_SPEECH.canonical_digest()


def _reading_both(other: str, absent_port: str, *, nested: bool) -> tuple[dict[str, Any], str]:
    """Return a graph whose last node reads `t` at `absent_port` and `other` at its other port, and that node's id.

    `other` is another step's output (`step`) or the input the pipeline is given (`input`); `nested` puts the reader
    in a pipeline of its own, whose inputs the two values are.
    """
    ports = ("left", "right")
    [other_port] = set(ports) - {absent_port}
    inner = {
        "inputs": dict.fromkeys(ports, "json"),
        "nodes": [_task("b", BOTH)],
        "edges": [_edge(f"input.{port}", f"b.{port}") for port in ports],
        "outputs": {"value": "b.value"},
    }
    source = {"step": _edge("u.value", f"b.{other_port}"), "input": _edge("input.name", f"b.{other_port}", "map")}
    document = _maybe(
        _task("u", TITLE),
        {"id": "b", "kind": "pipeline", "graph": inner} if nested else _task("b", BOTH),
        _edge("input.name", "u.title", "map"),
        _edge("t.value", f"b.{absent_port}"),
        source[other],
    )
    return document, "b/b" if nested else "b"


@pytest.mark.parametrize("names", [NAMES, ("content",)], ids=["several", "one"])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "pipeline"])
@pytest.mark.parametrize("absent_port", ["left", "right"])
@pytest.mark.parametrize("other", ["step", "input"])
def test_a_skipped_reader_may_read_another_value(  # noqa: PLR0913 - the shape's four parts
    tmp_path: Path, other: str, absent_port: str, names: tuple[str, ...], *, nested: bool
) -> None:
    """A step absent by one input reads another value at its other port, in either order: the other records finish."""
    document, reader = _reading_both(other, absent_port, nested=nested)
    outcome, values, events = _run(_plan(document, names), tmp_path)
    skipped = {(names.index("content"),)}
    present = {(i,): n for i, n in enumerate(names) if n != "content"}
    beside = {e: f"t:{n}" if other == "step" else n for e, n in present.items()}
    read = {e: (f"m:{n}", beside[e]) if absent_port == "left" else (beside[e], f"m:{n}") for e, n in present.items()}
    assert outcome.done and set(outcome.absent[reader]) == skipped
    assert all(a.canonical_digest() == NO_SPEECH.canonical_digest() for a in outcome.absent[reader].values())
    assert values.get(reader, {}) == {e: "&".join(pair) for e, pair in read.items()}
    assert _sent(events, reader) == set(present)
    assert _ended(events, reader) == {**dict.fromkeys(present, "finished"), **dict.fromkeys(skipped, "absent")}


ACCEPTING = {
    "flat": (_maybe(_task("k", KEPT), _edge("t.value", "k.kept")), "k"),
    "pipeline": (
        _maybe({"id": "p", "kind": "pipeline", "graph": _inner("k", KEPT, "kept")}, _edge("t.value", "p.kept")),
        "p/k",
    ),
}


@pytest.mark.parametrize("shape", sorted(ACCEPTING))
def test_accept_mode_passes_absent(tmp_path: Path, shape: str) -> None:
    """An accepting reader runs once on the absent value and reads the `Absent` the upstream job stored.

    On an empty store each job is `finished`: a second call would be served the first one's entry, `cache_hit`.
    """
    document, reader = ACCEPTING[shape]
    outcome, values, events = _run(_plan(document), tmp_path)
    assert outcome.done and not outcome.absent.get(reader)
    assert values[reader] == {(0,): "k:m:x", (1,): "absent:no-speech", (2,): "k:m:z"}
    assert _sent(events, reader) == {(0,), (1,), (2,)}
    assert _ended(events, reader) == dict.fromkeys([(0,), (1,), (2,)], "finished")


DROPPING = {
    "gather": (_maybe(_task("d", DROPPED), _edge("t.value", "d.items", "gather")), {(): "m:x+m:z"}),
    "over": (
        _maybe(_task("d", DROPPED, over="participant"), _edge("t.value", "d.items")),
        {(0,): "m:x+m:z", (1,): ""},
    ),
}


@pytest.mark.parametrize("shape", sorted(DROPPING))
def test_drop_mode_gathers_present_only(tmp_path: Path, shape: str) -> None:
    """A dropping reader of a gathered or grouped value reads its present members alone, in record order."""
    document, expected = DROPPING[shape]
    outcome, values, _ = _run(_plan(document), tmp_path)
    assert outcome.done and values["d"] == expected


def test_fill_mode_is_refused_at_plan() -> None:
    """A task filling an absent input is refused when planned: its fill is a value, and its port reads references."""
    with pytest.raises(NotRunYet, match="fill"):
        _plan(_maybe(_task("f", FILLED), _edge("t.value", "f.filled")))


def test_absent_not_accepted_fails_typed(tmp_path: Path) -> None:
    """An `Absent` inside a value its port does not accept fails the reader's job typed; its backend never sees it."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("s", SOME), _task("j", JOIN)],
        "edges": [_edge("input.name", "s.some", "map"), _edge("s.values", "j.values")],
    }
    outcome, _, _ = _run(_plan(document, ("x", "y")), tmp_path)
    failures = [r.failure for r in outcome.results["j"]]
    assert len(failures) == 2 and all(f is not None and f.type == "AbsentNotAccepted" for f in failures)


def test_unfitted_is_a_pydra_constant(tmp_path: Path) -> None:
    """A node absent at plan time is never sent: pydra completes its jobs absent, and its readers' by propagation."""
    unfitted = Absent(cause_class="content", cause="unfitted")
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", THRESHOLDED), _task("r", TITLE)],
        "edges": [_edge("input.name", "t.level", "map"), _edge("t.value", "r.title")],
    }
    placed = _plan(document, profile=UNFITTED_PROFILE)
    outcome, _, events = _run(placed, tmp_path)
    every = {(i,): unfitted for i in range(len(NAMES))}
    assert outcome.done and outcome.absent["t"] == every and outcome.absent["r"] == every
    assert not _sent(events, "t") and not _sent(events, "r")
    assert not any(outcome.results.values())


def test_a_node_absent_as_a_whole_is_refused() -> None:
    """A round naming a node absent as a whole is refused: no node senselab compiles is reported so."""
    found = AbsentNode(node="h", absent=PydraAbsent("content:unfitted"), inherits=None, path=())
    absence.refuse_absent_nodes(Round())
    with pytest.raises(absence.AbsentNodeFound, match="'h'"):
        absence.refuse_absent_nodes(Round(absent_nodes=[found]))


def _twice(tmp_path: Path, name: str) -> tuple[list[Event], list[Event]]:
    """Run `t` (`MAYBE`) on `name` and `r` reading it twice over one store; return each run's events."""
    placed = _plan(_maybe(_task("r", TITLE), _edge("t.value", "r.title")), (name,))
    store = tmp_path / "store"
    first, second = (_run(placed, tmp_path / attempt, store) for attempt in ("first", "second"))
    for outcome, _, _ in (first, second):
        assert outcome.done and set(outcome.absent["r"]) == {(0,)}
    return first[2], second[2]


def test_environment_absent_recomputed_on_resume(tmp_path: Path) -> None:
    """A job whose output is an environment absence is run again by the next run, never served from the store."""
    first, second = _twice(tmp_path, "environment")
    assert _ended(first, "t") == {(0,): "finished"} and _ended(second, "t") == {(0,): "finished"}
    assert _sent(second, "t") == {(0,)}


def test_content_absent_reused_on_resume(tmp_path: Path) -> None:
    """A job whose output is a content absence is served by the next run, and its reader completes absent again."""
    first, second = _twice(tmp_path, "content")
    assert _ended(first, "t") == {(0,): "finished"} and _ended(second, "t") == {(0,): "cache_hit"}
    assert _ended(second, "r") == {(0,): "absent"}


def test_an_accepted_absent_no_job_stored_is_read_as_its_value(tmp_path: Path) -> None:
    """An accepting reader of a node absent at plan time runs on the `Absent` itself: no job stored it to be read.

    Its three jobs read one `Absent`, so one runs and the other two are its twins.
    """
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", THRESHOLDED), _task("k", KEPT)],
        "edges": [_edge("input.name", "t.level", "map"), _edge("t.value", "k.kept")],
    }
    outcome, values, events = _run(_plan(document, profile=UNFITTED_PROFILE), tmp_path)
    assert outcome.done and values["k"] == dict.fromkeys([(0,), (1,), (2,)], "absent:unfitted")
    assert sorted(_ended(events, "k").values()) == ["cache_hit", "cache_hit", "finished"]


def test_an_accepted_absent_a_job_stored_is_used_from_its_producer(tmp_path: Path) -> None:
    """An accepting reader of an `Absent` its producer stored uses the producer's output, as for any value read."""
    placed = _plan(_maybe(_task("k", KEPT), _edge("t.value", "k.kept")), ["x", "content"])
    outcome, values, _ = _run(placed, tmp_path)
    assert outcome.done and values["k"][(1,)] == "absent:no-speech"
    produced = {r.job.element: r.output_identity for r in outcome.results["t"]}
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    run_dir = run_dir_of(placed.hash, session_root(tmp_path / "pool"))
    provenance.write(run_dir)
    used: dict[str, set[str]] = {}
    for activity in ProvStore.read(run_dir).activities():
        node = activity.node()
        held = node.get("prov:used", [])
        refs = cast("list[dict[str, str]]", held if isinstance(held, list) else [held])
        used[str(prov.literal_value(node[CHECKSUM_ATTRIBUTE]))] = {u["@id"] for u in refs}
    readers = {r.job.element: used[r.key_digest] for r in outcome.results["k"]}
    assert readers == {e: {produced[e]} for e in ((0,), (1,))}


def test_results_give_a_propagated_absent_graph_output_as_its_absent(tmp_path: Path) -> None:
    """A record whose graph output's job ended absent gives that `Absent`, its class and cause, as the output."""
    document = {**_maybe(_task("k", TITLE), _edge("t.value", "k.title")), "outputs": {"value": "k.value"}}
    given = {r.id: o for r, o in run_results(_plan(document), tmp_path)}
    assert {i: o.outputs["value"] for i, o in given.items() if isinstance(o, Output)} == {
        "r0": "t:m:x",
        "r1": NO_SPEECH,
        "r2": "t:m:z",
    }
