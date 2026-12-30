"""Element reads are pydra's resolution: each job reads what `GraphRunner.upstream` and its resolved inputs name.

Records hold lists of different lengths (`ROWS`), so every element split is a partial node keyed `(row, item)`.
"""

import ast
import importlib
import inspect
import pkgutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import senselab_core.runtime
from backends.elements_backend_fixture import segment
from elements_fixture import BOTH, FRAGILE, HEAR, JOIN, LISTED, SPLIT, TAG, TITLE, packaged_here
from loops_fixture import loop_plan, looped
from routes_fixture import CLASSIFIED, ONE_CASE, TWO_CASES, route_plan
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode, node_splits
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.leaves import leaf_graph
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import compiler, fragments, reads, runner
from senselab_core.runtime.execution.events import EventLog, read_events
from senselab_core.runtime.execution.executor import EntryAddress, JobRef, ResultRef
from senselab_core.runtime.execution.nodes import RECORD_FIELD, RECORDS, input_refs, port_input
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.execution.unformed import EMPTY_LIST, NOT_FORMED, why_unformed
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.lazy import LazyOutField
from senselab_core.vendor.pydra.engine.workflow import Workflow
from senselab_core.vendor.pydra.utils.general import attrs_values

ROWS = [("b,c", "x"), ("d,e,f", "y")]
"""Each record's spans and name: two and three items, no letter `a`, which `FRAGILE` refuses."""
ITEMS = [(r, i) for r, (spans, _) in enumerate(ROWS) for i in range(len(spans.split(",")))]

SPLITS = [("input.spans", "split.spans", "map"), ("input.name", "title.title", "map")]
HEARD = [*SPLITS, ("split.segments", "hear.audio", "map")]
GATHERED = [*HEARD, ("hear.value", "join.values", "gather")]
RECORD_SIDE = [*SPLITS, ("split.segments", "tag.segment", "map"), ("title.value", "tag.label", "plain")]
ELEMENT_SIDE = [*HEARD, ("split.segments", "tag.segment", "map"), ("hear.value", "tag.label", "plain")]
SIBLINGS = [
    *HEARD,
    ("split.segments", "frag.fragile", "map"),
    ("hear.value", "both.left", "plain"),
    ("frag.value", "both.right", "plain"),
]
GATHER_AND_RECORD = [*HEARD, ("hear.value", "listed.values", "gather"), ("title.value", "listed.label", "plain")]
ELEMENT_AND_RECORD = [*HEARD, ("hear.value", "both.left", "plain"), ("title.value", "both.right", "plain")]
COLLECTED_ELEMENTS = [
    *HEARD,
    ("split.segments", "frag.fragile", "map"),
    ("frag.value", "join.values", "collect"),
    ("hear.value", "join.values", "collect"),
]
CHAINED_ELEMENTS = [
    *HEARD,
    ("hear.value", "both.left", "plain"),
    ("hear.value", "both.right", "plain"),
    ("both.value", "pair.left", "plain"),
    ("hear.value", "pair.right", "plain"),
]
CHAINED_GATHER = [
    *HEARD,
    ("hear.value", "both.left", "plain"),
    ("hear.value", "both.right", "plain"),
    ("both.value", "join.values", "gather"),
]
GROUPED = [*SPLITS, ("title.value", "group.values", "plain"), ("group.value", "gtitle.title", "plain")]
OVER_RECORDS_AND_GROUP = [
    *GROUPED,
    ("gtitle.value", "glisted.label", "plain"),
    ("title.value", "glisted.values", "plain"),
]
OVER_OF_GROUPS = [*GROUPED, ("group.value", "gboth.left", "plain"), ("gtitle.value", "gboth.right", "plain")]
GROUP_READS_GROUPS = [*GROUPED, ("group.value", "pair.left", "plain"), ("gtitle.value", "pair.right", "plain")]
OVER = {"group", "glisted", "gboth"}
"""The nodes run once per participant."""
TASKS: dict[str, TaskSpec] = {
    "split": SPLIT,
    "title": TITLE,
    "hear": HEAR,
    "frag": FRAGILE,
    "tag": TAG,
    "both": BOTH,
    "pair": BOTH,
    "join": JOIN,
    "listed": LISTED,
    "group": JOIN,
    "gtitle": TITLE,
    "glisted": LISTED,
    "gboth": BOTH,
}
PAIRED = {
    "record-side": RECORD_SIDE,
    "element-side": ELEMENT_SIDE,
    "siblings": SIBLINGS,
    "gather-and-record": GATHER_AND_RECORD,
    "element-and-record": ELEMENT_AND_RECORD,
    "chained-elements": CHAINED_ELEMENTS,
    "collected-elements": COLLECTED_ELEMENTS,
    "over-records-and-group": OVER_RECORDS_AND_GROUP,
    "over-of-groups": OVER_OF_GROUPS,
    "group-reads-groups": GROUP_READS_GROUPS,
}


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(
    edges: Sequence[tuple[str, str, str]], rows: Sequence[tuple[str, str]] = ROWS
) -> tuple[Plan, dict[str, object]]:
    used = {e[1].split(".")[0] for e in edges} | {e[0].split(".")[0] for e in edges} - {"input"}
    graph = Graph(
        inputs={"spans": "list[json]", "name": "list[json]"},
        nodes=tuple(
            TaskNode(id=n, task=t.name, task_version="1", over="participant" if n in OVER else None)
            for n, t in TASKS.items()
            if n in used
        ),
        edges=tuple(
            Edge(
                source=s,
                target=t,
                kind=k,
                position=[e for e in edges if e[1] == t].index((s, t, k)) if k == "collect" else None,
            )
            for s, t, k in edges
        ),
    )
    records = [
        Record(
            id=f"r{i}",
            entities={"participant": f"p{i}"},
            inputs={"spans": ValueInput(value=s), "name": ValueInput(value=n)},
        )
        for i, (s, n) in enumerate(rows)
    ]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    return placed, {bind_input("x", "json", v)[0]: v for row in rows for v in row}


def _run(
    placed: Plan, values: Mapping[str, object], root: Path
) -> tuple[runner.RunOutcome, dict[str, dict[tuple[int, ...], Any]]]:
    """Run `placed` on a pool served here; return its outcome and each node's `value` by element."""
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
        found = {
            node: {r.job.element: _value(session.store, r) for r in refs if r.failure is None}
            for node, refs in outcome.results.items()
        }
    return outcome, found


def _value(store: Any, ref: ResultRef) -> object:  # noqa: ANN401 - the session's store
    assert ref.entry is not None and ref.output_identity is not None
    outputs = read_outputs(store, ref.entry, ref.output_identity)
    assert outputs is not None
    return outputs.get("value")


def _split(placed: Plan, row: int, letters: str) -> ResultRef:
    """Return a stored split result of record `row`, one recording per letter."""
    identities = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate(letters))
    checksum = "python-" + str(row + 1) * 64
    return ResultRef(
        job=JobRef(plan_hash=placed.hash, node="split", element=(row,)),
        key_digest=checksum,
        entry=EntryAddress(checksum=checksum, fingerprint="4" * 64),
        output_identity="output:" + "2" * 64,
        lineage="9" * 64,
        port_identities={"segments": "content:" + "3" * 64},
        port_hashers={"segments": EXACT_SLICE},
        element_identities={"segments": identities},
        element_hashers={"segments": (EXACT_SLICE,) * len(identities)},
    )


@pytest.mark.logic
def test_recorded_reads_come_from_pydras_upstream_mapping() -> None:
    """A job reads the result `GraphRunner.upstream` names for its input, at the item its `ElementRef` names.

    The runner names the other record's split for the job of element `(0, 1)`: its read follows the runner.
    """
    placed, _ = _plan(HEARD, [("b,c", "x"), ("d,e", "y")])
    own, other = _split(placed, 0, "bc"), _split(placed, 1, "de")
    job = SimpleNamespace(task=SimpleNamespace(**{port_input("audio"): own.element("segments", 1)}))

    class _Split:
        name = "split"

    other_job: Any = _Split()
    named = SimpleNamespace(upstream=lambda _: {port_input("audio"): [(other_job, (1,))]})
    refs = {"own": own, other_job: other}
    given = reads.Given()
    found = reads.upstream_reads(placed, "hear", named, {(0, 1): job}, refs, given, RunConfig().identity_policy)
    assert found == {(0, 1): {"audio": [fragments.upstream_ref(other, "segments", 1)]}}


@pytest.mark.logic
def test_no_positional_element_derivation() -> None:
    """No runtime module maps an element tuple to an upstream element: the derivation's functions are gone."""
    gone = {"item_elements", "node_elements"}
    for info in pkgutil.walk_packages(senselab_core.runtime.__path__, "senselab_core.runtime."):
        module = importlib.import_module(info.name)
        assert not gone & set(vars(module)), info.name
    assert "upstream" not in inspect.signature(fragments.node_fragment).parameters
    assert not hasattr(runner._Driver, "_upstream")
    tree = ast.parse(inspect.getsource(reads))
    indexed = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript)
        and (getattr(n.value, "id", None) == "element" or getattr(n.value, "attr", None) == "element")
    ]
    assert not indexed, [ast.unparse(n) for n in indexed]


@pytest.mark.contract
def test_gather_over_elements_is_per_record_in_item_order(tmp_path: Path) -> None:
    """A gather of an element node reads each record's elements, in item order, as one list."""
    outcome, values = _run(*_plan(GATHERED), tmp_path)
    hear = values["hear"]
    assert outcome.done and sorted(hear) == ITEMS
    assert values["join"] == {(r,): "+".join(hear[(r, i)] for r2, i in ITEMS if r2 == r) for r in range(len(ROWS))}


@pytest.mark.contract
def test_element_split_with_record_bound_side_input(tmp_path: Path) -> None:
    """An element split also fed per record reads its own record's value beside each of its items."""
    outcome, values = _run(*_plan(RECORD_SIDE), tmp_path)
    assert outcome.done and sorted(values["tag"]) == ITEMS
    assert {e: v.split("/")[0] for e, v in values["tag"].items()} == {(r, i): f"t:{ROWS[r][1]}" for r, i in ITEMS}


@pytest.mark.contract
def test_plain_input_from_per_element_node_into_element_split(tmp_path: Path) -> None:
    """An element split reading a per-element node pairs each item with that node's same element."""
    outcome, values = _run(*_plan(ELEMENT_SIDE), tmp_path)
    hear = values["hear"]
    assert outcome.done and sorted(values["tag"]) == ITEMS
    assert values["tag"] == {e: f"{hear[e]}/{hear[e]}" for e in ITEMS}


@pytest.mark.contract
def test_sibling_element_nodes_zip_not_product(tmp_path: Path) -> None:
    """A node reading two element nodes over one list runs once per element, each pair of the same element."""
    outcome, values = _run(*_plan(SIBLINGS), tmp_path)
    hear, frag = values["hear"], values["frag"]
    assert outcome.done and sorted(values["both"]) == ITEMS
    assert values["both"] == {e: f"{hear[e]}&{frag[e]}" for e in ITEMS}


EMPTY = [("b,c", "x"), ("", "y")]
"""Two records, the second's list empty."""


@pytest.mark.contract
@pytest.mark.parametrize(
    ("edges", "node", "empty"),
    [(GATHERED, "join", ""), (GATHER_AND_RECORD, "listed", "t:y:")],
    ids=["gathered", "gather-and-record"],
)
def test_gather_of_an_empty_list_is_an_empty_group(
    edges: list[tuple[str, str, str]], node: str, empty: str, tmp_path: Path
) -> None:
    """A record whose list is empty gathers the empty list; the run finishes."""
    outcome, values = _run(*_plan(edges, EMPTY), tmp_path)
    assert outcome.done and values[node][(1,)] == empty


@pytest.mark.contract
@pytest.mark.parametrize(
    "edges",
    [
        [*SIBLINGS, ("both.value", "join.values", "gather")],
        [*ELEMENT_AND_RECORD, ("both.value", "join.values", "gather")],
        [
            *SIBLINGS,
            ("both.value", "pair.left", "plain"),
            ("both.value", "pair.right", "plain"),
            ("pair.value", "join.values", "gather"),
        ],
        [*CHAINED_ELEMENTS, ("pair.value", "join.values", "gather")],
    ],
    ids=["siblings", "element-and-record", "after-siblings", "chained"],
)
def test_gather_over_a_per_element_node_not_split_itself(edges: list[tuple[str, str, str]], tmp_path: Path) -> None:
    """A record's elements of such a node are its list, in item order, and a record with no items has the empty list."""
    placed, registry = _plan(edges, EMPTY)
    outcome, values = _run(placed, registry, tmp_path)
    last = next(source.split(".")[0] for source, target, _ in edges if target == "join.values")
    assert outcome.done and values["join"] == {(0,): "+".join(values[last][(0, i)] for i in range(2)), (1,): ""}


@pytest.mark.contract
def test_gather_of_a_second_step_per_element_is_per_record(tmp_path: Path) -> None:
    """Two steps an element over lists of unequal lengths, gathered: each record's elements in order."""
    outcome, values = _run(*_plan(CHAINED_GATHER), tmp_path)
    both = values["both"]
    assert outcome.done
    assert values["join"] == {(r,): "+".join(both[e] for e in ITEMS if e[0] == r) for r in range(len(ROWS))}


@pytest.mark.contract
def test_gather_of_a_step_per_element_that_reads_a_list(tmp_path: Path) -> None:
    """A step that collects an element node into a list is gathered per record, over lists of unequal lengths."""
    collected = [*HEARD, ("hear.value", "join.values", "collect"), ("title.value", "listed.label", "plain")]
    outcome, values = _run(*_plan([*collected, ("join.value", "listed.values", "gather")]), tmp_path)
    join, titles = values["join"], values["title"]
    assert outcome.done
    assert values["listed"] == {
        (r,): f"{titles[(r,)]}:{'+'.join(join[e] for e in ITEMS if e[0] == r)}" for r in range(len(ROWS))
    }


@pytest.mark.contract
def test_gather_of_an_element_split_that_reads_an_element_node(tmp_path: Path) -> None:
    """An element split fed by a step over the same items is gathered per record, an empty record's too."""
    outcome, values = _run(
        *_plan([*ELEMENT_SIDE, ("tag.value", "join.values", "gather")], [*ROWS, ("", "z")]), tmp_path
    )
    tag = values["tag"]
    assert outcome.done
    assert values["join"] == {(r,): "+".join(tag[e] for e in ITEMS if e[0] == r) for r in range(3)}


@pytest.mark.contract
def test_gather_of_a_second_step_per_element_of_an_empty_list_is_empty(tmp_path: Path) -> None:
    """The record with no items gathers the empty list, and its reader runs on it."""
    outcome, values = _run(*_plan([*CHAINED_GATHER, ("join.value", "gtitle.title", "plain")], EMPTY), tmp_path)
    assert outcome.done and set(values["join"]) == set(values["gtitle"]) == {(0,), (1,)}
    assert values["join"][(1,)] == ""


@pytest.mark.contract
def test_an_empty_list_runs_beside_a_record_with_a_failed_item(tmp_path: Path) -> None:
    """Only the record whose item failed is blocked; the one with no items gathers the empty list."""
    second = [
        *SPLITS,
        ("split.segments", "frag.fragile", "map"),
        ("frag.value", "both.left", "plain"),
        ("frag.value", "both.right", "plain"),
        ("both.value", "join.values", "gather"),
    ]
    _, values = _run(*_plan(second, [("b,c", "x"), ("c,a", "y"), ("", "z")]), tmp_path)
    ended = {(e.job.node, e.job.element): e for e in read_events(tmp_path / "run") if e.job and e.kind != "queued"}
    assert set(values["join"]) == {(0,), (2,)} and values["join"][(2,)] == ""
    assert (ended["join", (1,)].kind, ended["join", (1,)].failure) == ("blocked", None)


@pytest.mark.logic
def test_a_job_that_nothing_stopped_says_it_was_never_formed() -> None:
    """With every item given, the reason is no empty list; an item that failed, or was blocked, is the reason."""
    placed, _ = _plan(CHAINED_GATHER)
    given: dict[Any, Any] = {(r, i): SimpleNamespace(failure=None) for r, i in ITEMS}
    failed = {**given, (1, 2): SimpleNamespace(failure=EMPTY_LIST)}
    assert why_unformed(placed, "join", (1,), {"both": given}, {}) == NOT_FORMED
    assert why_unformed(placed, "join", (1,), {"both": failed}, {}) == ("both",)
    assert why_unformed(placed, "join", (0,), {"both": failed}, {}) == NOT_FORMED
    assert why_unformed(placed, "join", (0,), {}, {"both": {(0, 1)}}) == ("both",)
    assert why_unformed(placed, "join", (0,), {}, {}) == EMPTY_LIST


@pytest.mark.contract
def test_collected_sibling_elements_pair_per_element(tmp_path: Path) -> None:
    """Two element nodes collected into one port pair per element, read in position order."""
    outcome, values = _run(*_plan(COLLECTED_ELEMENTS), tmp_path)
    assert outcome.done and values["join"] == {e: f"{v}+{v}" for e, v in values["hear"].items()}
    assert sorted(values["join"]) == ITEMS


@pytest.mark.contract
def test_gather_and_record_node_pair_per_record(tmp_path: Path) -> None:
    """A gather of an element node read beside a per-record node pairs per record: no cross-record product."""
    outcome, values = _run(*_plan(GATHER_AND_RECORD), tmp_path)
    hear = values["hear"]
    joined = {r: "+".join(hear[(r2, i)] for r2, i in ITEMS if r2 == r) for r in range(len(ROWS))}
    assert outcome.done
    assert values["listed"] == {(r,): f"t:{ROWS[r][1]}:{joined[r]}" for r in range(len(ROWS))}


@pytest.mark.contract
def test_element_node_reads_its_record_node(tmp_path: Path) -> None:
    """A node reading an element node and a per-record node runs per element, with its own record's value."""
    outcome, values = _run(*_plan(ELEMENT_AND_RECORD), tmp_path)
    hear = values["hear"]
    assert outcome.done and values["both"] == {(r, i): f"{hear[(r, i)]}&t:{ROWS[r][1]}" for r, i in ITEMS}


def _stateful(node: Any) -> set[str]:  # noqa: ANN401 - a pydra node
    """Return the upstream nodes `node` reads or is gated on, in a list or not, with a state after their combiner."""
    found = set()
    for held in [*attrs_values(node._task).values(), *node.gates.values()]:
        for value in held if isinstance(held, list) else [held]:
            if isinstance(value, LazyOutField):
                state = value._node.state
                if state is not None and state.splitter_rpn_final:
                    found.add(value._node.name)
    return found


def _named(node: Any) -> set[str]:  # noqa: ANN401 - a pydra node
    """Return the upstream nodes `node`'s splitter names: each `_<node>` term and each split field's source."""
    splitter = node._task._splitter
    terms = splitter if isinstance(splitter, tuple) else (splitter,) if isinstance(splitter, str) else ()
    inputs = attrs_values(node._task)
    return {t[1:] for t in terms if t.startswith("_")} | {
        inputs[t]._node.name for t in terms if not t.startswith("_") and isinstance(inputs.get(t), LazyOutField)
    }


def _of_records(node: Any) -> bool:  # noqa: ANN401 - a pydra node
    """Whether `node` is split over the records, and no node before it is split over items or gathered."""
    states = {node.name: node.state}
    left = [node.state]
    for state in left:
        left += [before for name, (before, _) in state.other_states.items() if name not in states]
        states |= {name: before for name, (before, _) in state.other_states.items()}
    return all(s.splitter_rpn == [f"{RECORDS}.{RECORD_FIELD}"] and not s.combiner for s in states.values())


@pytest.mark.logic
def test_each_node_before_a_step_is_looked_at_once() -> None:
    """A chain of diamonds, in which two nodes read each join, takes one look at each node, not one for each path."""
    looked: list[str] = []

    class Held:
        """The part of a pydra state that `paired` reads; it notes each look."""

        combiner: list[str] = []

        def __init__(self, name: str, *before: "Held") -> None:
            self.name = name
            self.other_states: dict[str, tuple[Held, None]] = {b.name: (b, None) for b in before}

        @property
        def splitter_rpn(self) -> list[str]:
            looked.append(self.name)
            return [f"{RECORDS}.{RECORD_FIELD}"]

    join, made = Held("j"), 1
    for k in range(12):
        sides = [Held(f"{side}{k}", join) for side in "ab"]
        join, made = Held(f"j{k}", *sides), made + 3
    split = SimpleNamespace(split=lambda named: named)
    assert compiler.paired(split, cast("Any", {"a": Held("a", join), "b": Held("b", join)})) == "_a"
    assert sorted(looked) == sorted(set(looked)) and len(looked) == made + 2


@pytest.mark.logic
@pytest.mark.parametrize("edges", list(PAIRED.values()), ids=list(PAIRED))
def test_every_node_names_all_its_stateful_upstreams(edges: list[tuple[str, str, str]]) -> None:
    """Each compiled node reading two or more stateful upstreams pairs them in one scalar splitter naming them all.

    A graph node's compiled node keeps a state after its combiner exactly when the plan splits it.
    """
    _check_named(_plan(edges)[0])


@pytest.mark.logic
@pytest.mark.parametrize(
    "document", [TWO_CASES, ONE_CASE, CLASSIFIED], ids=["two-cases", "one-case", "classifier-gate"]
)
def test_every_routed_node_pairs_all_its_stateful_upstreams_and_gates(document: dict[str, Any]) -> None:
    """A route's branch nodes and selects read their stateful reads and gates at one record's key (`_check_named`)."""
    _check_named(route_plan(document, [("yes", "no"), ("no", "yes")]))


@pytest.mark.logic
@pytest.mark.parametrize("max_rounds", [None, 2], ids=["unbounded", "bounded"])
def test_every_node_beside_a_loop_names_all_its_stateful_upstreams(max_rounds: int | None) -> None:
    """A loop, its output selects and its readers keep the plan's splits and name every stateful upstream they pair.

    `b` reads the loop's output beside the records.
    """
    document = looped(max_rounds)
    paired = {
        "nodes": [*document["nodes"], {"id": "b", "task": BOTH.name, "task_version": "1"}],
        "edges": [
            *document["edges"],
            {"source": "l.value", "target": "b.left"},
            {"source": "input.start", "target": "b.right", "kind": "map"},
        ],
    }
    _check_named(loop_plan({**document, **paired}, ["0|u3", "0|u1"]))


def _check_named(placed: Plan) -> None:
    """Assert each compiled node of `placed` pairs every stateful node it reads or is gated on, two or more.

    Its splitter names one of them where each is split over the records alone and the node over no items, and pydra's
    state of the node then holds the one record axis; else it names them all.
    """
    constructed = Workflow.construct(compiler.compile_plan(placed, input_refs(placed, bind_sources(placed))))
    axes = node_splits(leaf_graph(placed.logical.graph)) | node_splits(placed.logical.graph)
    checked = 0
    for node in constructed.nodes:
        held = compiler.graph_node([node.name])
        if held is not None:
            assert bool(node.state is not None and node.state.splitter_rpn_final) == bool(axes[held]), node.name
        stateful = _stateful(node)
        if len(stateful) < 2:
            continue
        checked += 1
        splitter = node._task._splitter
        over_items = isinstance(splitter, tuple) and not all(t.startswith("_") for t in splitter)
        if not over_items and all(_of_records(constructed[name]) for name in stateful):
            assert isinstance(splitter, str) and _named(node) < stateful, node.name
            assert node.state.splitter_rpn_final == [f"{RECORDS}.{RECORD_FIELD}"], node.name
        else:
            assert _named(node) == stateful, node.name
    assert checked
