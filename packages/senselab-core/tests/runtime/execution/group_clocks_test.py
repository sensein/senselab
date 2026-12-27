"""A group's list of values that two groups share as one entry: each group has its own record's time and faults."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from backends.elements_backend_fixture import NS_PER_SPAN, RATE, samples
from elements_fixture import ADMITTED, ECHO, FIRST, FIRST_ADMITTED, HEAR_ON, JOIN, QUIET, packaged_here
from routes_fixture import edge, task
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.run import bind_sources, start
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

DAY = "day"


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _audio(letter: str, clock: str, start_ns: int) -> Audio:
    anchor = TimeAnchor(clock_id=clock, absolute_start_ns=start_ns)
    return Audio.from_array(samples(letter), RATE).model_copy(update={"anchor": anchor})


def _of_groups(
    root: Path,
    recordings: Mapping[str, Audio],
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    groups: Mapping[str, str] | None = None,
    **shared: Audio,
) -> dict[str, Any]:
    """Return what node `j` gives each group, by its key.

    `groups` gives each recording's group, by default its name; `shared` are the other inputs of the graph.
    """
    [port] = [e["target"].rpartition(".")[2] for e in edges if e["target"].startswith("j.")]
    document = {
        "inputs": {"recording": "list[Audio]", **dict.fromkeys(shared, "Audio")},
        "nodes": [task("s", QUIET), *nodes],
        "edges": [edge("input.recording", "s.quiet", "map"), *edges],
        "outputs": {"of_group": "j.audio" if port == "first" else "j.value"},
    }
    rows = [
        {"id": k, "inputs": {"recording": v}, "entities": {"site": (groups or {}).get(k, k)}}
        for k, v in recordings.items()
    ]
    placed = plan(
        Graph.model_validate(document),
        from_records(rows),
        config=RunConfig(),
        execution=POOL_PROFILE,
        inputs=shared,
    )
    with served(root / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=bind_sources(placed))
        run.wait(timeout=120)
        report = check_provenance(run.run_dir)
        assert not report.problems, report.problems
        return run.results().outputs("of_group")


@pytest.mark.parametrize("reader", [FIRST, FIRST_ADMITTED], ids=["propagates", "accepts"])
def test_a_group_reads_a_shared_entry_at_its_own_records_time(tmp_path: Path, reader: TaskSpec) -> None:
    """Both recordings hold the same sound, at another time of the day: each group's result has its own."""
    starts = {"p": 1000 * NS_PER_SPAN, "q": 5000 * NS_PER_SPAN}
    found = _of_groups(
        tmp_path,
        {site: _audio(site, DAY, start) for site, start in starts.items()},
        [task("e", ECHO), {**task("j", reader), "over": "site"}],
        [edge("s.segments", "e.echo", "map"), edge("e.audio", "j.first", "gather")],
    )
    assert {site: held["anchor"]["absolute_start_ns"] for site, held in found.items()} == starts


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
@pytest.mark.parametrize("groups", [{"p": "p", "q": "q"}, {"p": "p", "q": "p"}], ids=["another group", "one group"])
def test_a_member_refused_for_its_clock_fails_its_own_group_and_no_other(
    tmp_path: Path, reader: TaskSpec, groups: dict[str, str]
) -> None:
    """Both recordings hold the same sound, `q` not on the clock of `on`: the group of `q` is that fault."""
    [port] = reader.inputs
    found = _of_groups(
        tmp_path,
        {"p": _audio("p", DAY, 0), "q": _audio("q", "another", 0)},
        [task("h", HEAR_ON), {**task("j", reader), "over": "site"}],
        [
            edge("s.segments", "h.audio", "map"),
            edge("input.on", "h.on"),
            edge("h.value", f"j.{port}", "gather"),
        ],
        groups,
        on=_audio("o", DAY, 0),
    )
    refused = found.pop(groups["q"])
    assert isinstance(refused, FaultRecord) and refused.type == "InconsistentInputs"
    assert all(isinstance(held, str) for held in found.values()) and len(found) == len(set(groups.values())) - 1
