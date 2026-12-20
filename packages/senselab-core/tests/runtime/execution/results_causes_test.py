"""Each blocked record or group of a run's results names a failure upstream of it, on small random graphs.

The graphs are planned for real; their jobs' ends are drawn at random and blocked as their reads say, then read back.
"""

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, JOIN, LISTED, TITLE, packaged_here
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph, order
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import FaultRecord, JobRef
from senselab_core.runtime.execution.results import NotRun, read_results
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.logic

SEEDS = range(150)
"""The random graphs drawn: enough that every kind of read and blocked scope occurs many times."""
PARTICIPANTS = ("p1", "p2", "p1", "p3", "p2")
"""Each record's participant: three groups, ragged and out of record order."""
FAIL = 0.25
"""The chance a job whose reads all ran fails; a quarter leaves both failed and blocked scopes in most graphs."""
OK = Absent(cause_class="content", cause="unfitted")
"""What a job that ran gives, so no store is read."""

Job = tuple[str, tuple[int, ...]]


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _node(node: str, task: Any, *reads: tuple[str, str, str], over: str | None = None) -> dict[str, Any]:  # noqa: ANN401
    """A node of `task` with its edges, each read `(source node, port, kind)`."""
    fields = {"over": over} if over else {}
    edges = [{"source": f"{s}.value", "target": f"{node}.{port}", "kind": kind} for s, port, kind in reads]
    return {"node": {"id": node, "task": task.name, "task_version": "1", **fields}, "edges": edges}


def _drawn(rng: random.Random, n: str, of: dict[str, list[str]]) -> tuple[str, dict[str, Any]]:
    """Draw node `n` reading the nodes `of` each kind; return its kind and the node with its edges."""
    record, labels = rng.choice(of["record"]), of["once"] + of["group"]
    right = rng.choice(of["record"] + of["once"])
    choices: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("record", lambda: _node(n, BOTH, (record, "left", "plain"), (right, "right", "plain"))),
        ("once", lambda: _node(n, JOIN, (record, "values", "gather"))),
        ("group", lambda: _node(n, JOIN, (record, "values", "plain"), over="participant")),
    ]
    if of["once"]:
        choices.append(("once", lambda: _node(n, TITLE, (rng.choice(of["once"]), "title", "plain"))))
    if of["group"]:
        choices.append(("group", lambda: _node(n, TITLE, (rng.choice(of["group"]), "title", "plain"))))
    if labels:
        listed = (record, "values", "plain"), (rng.choice(labels), "label", "plain")
        choices.append(("group", lambda: _node(n, LISTED, *listed, over="participant")))
    kind, make = rng.choice(choices)
    return kind, make()


def _graph(rng: random.Random) -> tuple[dict[str, Any], dict[str, str], dict[str, list[str]]]:
    """Draw a graph; return it, each node's kind (`record`, `group` or `once`) and the nodes each reads."""
    nodes, edges = [_node("n0", TITLE)["node"]], [{"source": "input.name", "target": "n0.title", "kind": "map"}]
    kinds: dict[str, str] = {"n0": "record"}
    reads: dict[str, list[str]] = {"n0": []}
    for i in range(1, rng.randint(2, 7)):
        n = f"n{i}"
        of = {k: [m for m, kind in kinds.items() if kind == k] for k in ("record", "group", "once")}
        kinds[n], drawn = _drawn(rng, n, of)
        nodes.append(drawn["node"])
        edges += drawn["edges"]
        reads[n] = [e["source"].split(".", 1)[0] for e in drawn["edges"]]
    outputs = {f"o{n}": f"{n}.value" for n, kind in kinds.items() if kind != "once"}
    document = {"inputs": {"name": "list[json]"}, "nodes": nodes, "edges": edges, "outputs": outputs}
    return document, kinds, reads


def _plan(document: dict[str, Any]) -> Plan:
    records = [
        Record(id=f"r{i}", entities={"participant": p}, inputs={"name": ValueInput(value=f"x{i}")})
        for i, p in enumerate(PARTICIPANTS)
    ]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


@dataclass
class _Simulated:
    """A drawn graph's jobs, what each reads and how each ended: a job fails at random once its reads all ran."""

    kinds: dict[str, str]
    reads: dict[str, list[str]]
    groups: tuple[tuple[int, ...], ...]
    ends: dict[Job, str] = field(default_factory=dict)

    def jobs(self, node: str) -> list[Job]:
        """The jobs of `node`: one per record, per group, or one."""
        count = {"record": len(PARTICIPANTS), "group": len(self.groups)}.get(self.kinds[node])
        return [(node, ())] if count is None else [(node, (i,)) for i in range(count)]

    def direct(self, job: Job) -> list[Job]:
        """The jobs `job` reads: its record's, its group's or its group's records', every one past a once job."""
        node, element = job
        kind = self.kinds[node]
        rows = element if kind == "record" else self.groups[element[0]] if kind == "group" else None
        group_of = {row: g for g, held in enumerate(self.groups) for row in held}
        found: list[Job] = []
        for parent in self.reads[node]:
            if rows is None or self.kinds[parent] == "once":
                found += self.jobs(parent)
            elif self.kinds[parent] == "record":
                found += [(parent, (r,)) for r in rows]
            else:
                found += sorted({(parent, (group_of[r],)) for r in rows})
        return found

    def events(self, rng: random.Random, plan_hash: str) -> list[Event]:
        """End every job in graph order; return its terminal event, a failure's message naming its job."""
        events: list[Event] = []
        for node in self.kinds:
            for job in self.jobs(node):
                ran = all(self.ends[d] == "absent" for d in self.direct(job))
                self.ends[job] = "blocked" if not ran else "failed" if rng.random() < FAIL else "absent"
                failure = FaultRecord(fault="content", type="Planted", message=str(job), gap=False, charged=True)
                ends: dict[str, dict[str, Any]] = {
                    "failed": {"fault": "content", "failure": failure},
                    "absent": {"absent": OK},
                    "blocked": {},
                }
                ref = JobRef(plan_hash=plan_hash, node=node, element=job[1])
                events.append(
                    Event(
                        kind=self.ends[job],
                        node=node,
                        job=ref,
                        attempt="a1",
                        ordinal=1,
                        writer="w",
                        seq=len(events),
                        t_ns=0,
                        **ends[self.ends[job]],
                    )
                )
        return events

    def nearest(self, job: Job, position: dict[str, int]) -> tuple[set[Job], Job | None]:
        """Return the failed jobs upstream of `job`, and the one it names: nearest, then by graph order and element."""
        level, seen, named = [job], {job}, None
        while level:
            level = sorted({read for held in level for read in self.direct(held)} - seen)
            seen.update(level)
            failed = [held for held in level if self.ends[held] == "failed"]
            named = named or min(failed, key=lambda held: (position[held[0]], held[1]), default=None)
        return {held for held in seen if self.ends[held] == "failed"}, named


def test_a_blocked_record_or_group_names_the_nearest_failure_upstream_of_it() -> None:
    """A record or group that reads blocked names the nearest failure upstream of its first blocked job.

    Its first stopped job in graph order is blocked; of the failed jobs nearest it, the first in graph order and then by
    element is named, so the cause is never None and always a job it reads, directly or through others.
    """
    checked = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        document, kinds, reads = _graph(rng)
        placed = _plan(document)
        drawn = _Simulated(kinds, reads, placed.groups.get("participant", ()))
        results = read_results(placed, drawn.events(rng, placed.hash), lambda *_: None)
        position = {node: i for i, node in enumerate(order(placed.graph))}
        scopes = [("record", (r,), given) for r, (_, given) in enumerate(results)]
        scopes += [("group", (g,), given) for g, (_, given) in enumerate(results.groups.get("participant", []))]
        for kind, element, given in scopes:
            if isinstance(given, NotRun):
                stopped = [n for n in kinds if kinds[n] == kind and drawn.ends[(n, element)] != "absent"]
                first = (min(stopped, key=position.__getitem__), element)
                failed, named = drawn.nearest(first, position)
                assert drawn.ends[first] == "blocked" and named is not None, (seed, first)
                assert given.kind == "blocked" and given.because is not None, (seed, first)
                assert given.because.message in {str(held) for held in failed}, (seed, first, given.because.message)
                assert given.because.message == str(named), (seed, first, given.because.message, named)
                checked += 1
    assert checked > len(SEEDS)
