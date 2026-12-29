"""Items and lists of stored results as inputs: what planning reads of an entry, and what a run is given."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import ECHO, FIRST, HEAR, JOIN, MAYBE, SPLIT, TITLE, packaged_here
from lineage_fixture import lineage_plan
from routes_fixture import edge, task
from senselab_core.kernel.dataset import HeldInput, Record, StoredInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import ClockFrame, TimeAnchor
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import InputMismatch, InputUnreadable, RunConfig
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import terminal_events
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.execution.run import bind_sources, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

pytestmark = pytest.mark.contract
Inputs = Mapping[str, StoredInput | HeldInput]
Ran = Callable[[Plan], ResultSet]
LETTERS = "a,b,c,a"
LIVE = TimeAnchor(clock_id="wall", absolute_start_ns=5 * 10**9)
"""A start and a clock that no stored value has."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.fixture
def ran(tmp_path: Path) -> Iterator[Ran]:
    """Run a plan on one pool, whose store every plan of the test reads."""
    with served(tmp_path / "pool", POOL_PROFILE, store=tmp_path / "store") as (session, _):

        def run(placed: Plan) -> ResultSet:
            made = start(placed, session, values=bind_sources(placed))
            assert made.wait(timeout=120).done
            assert check_provenance(made.run_dir).problems == ()
            return made.results()

        yield run


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Return the list each output port that is read from the store is added to."""
    found: list[str] = []
    read = PortableStore.read

    def counted(store: PortableStore, *args: Any, outputs: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401 - pydra's
        found.extend(["all"] if outputs is None else [name for name in outputs if name.startswith("port_")])
        return read(store, *args, outputs=outputs, **kwargs)

    monkeypatch.setattr(PortableStore, "read", counted)
    return found


def _made(ran: Ran, spec: TaskSpec, port: str, name: str) -> StoredInput:
    """Run `spec` over `name` and return output `port` as an input."""
    source = next(iter(spec.inputs))
    out = next(iter(spec.outputs))
    placed = lineage_plan(
        [task("t", spec)], [edge("input.name", f"t.{source}", "map")], [name], outputs={port: f"t.{out}"}
    )
    [(_, output)] = ran(placed)
    assert isinstance(output, Output)
    entry = output.entries[port]
    return StoredInput(
        checksum=entry.checksum, fingerprint=entry.fingerprint, outputs=output.identities[port], port=out
    )


def _plan(tmp_path: Path, spec: TaskSpec, inputs: Inputs, policy: str = "close") -> Plan:
    """Return `spec` planned over one record per input of `inputs`."""
    [(source, port_type)], [out] = spec.inputs.items(), spec.outputs
    graph = {
        "inputs": {"x": f"list[{port_type}]"},
        "nodes": [task("t", spec)],
        "edges": [edge("input.x", f"t.{source}", "map")],
        "outputs": {"made": f"t.{out}"},
    }
    records = RecordSet([Record(id=name, inputs={"x": given}) for name, given in inputs.items()])
    config = RunConfig(config=RunConfigFile.load({"identity": {"policy": policy}}))
    return plan(Graph.model_validate(graph), records, config=config, execution=POOL_PROFILE, store=tmp_path / "store")


def _outputs(results: ResultSet) -> list[Any]:
    assert not results.failures, results.failures
    held = [o.outputs["made"] for _, o in results if isinstance(o, Output)]
    return [from_wire_form(v) if isinstance(v, Mapping) else v for v in held]


def _items(made: StoredInput) -> dict[str, StoredInput]:
    return {f"r{i}": made.model_copy(update={"item": i}) for i in range(len(LETTERS.split(",")))}


@pytest.mark.parametrize(("policy", "times"), [("close", 0), ("bytes", 1)], ids=["recorded", "another policy"])
def test_planning_reads_a_list_at_most_once(
    tmp_path: Path, ran: Ran, reads: list[str], policy: str, times: int
) -> None:
    """The entry records what a plan needs of each item; under another policy the list is read once for all."""
    made = _made(ran, SPLIT, "segments", LETTERS)
    reads.clear()
    placed = _plan(tmp_path, HEAR, _items(made), policy)
    assert reads == ["port_segments"] * times
    held = [row.inputs["x"] for row in placed.manifest.rows]
    assert held[0] == held[3] and len(set(held)) == 3  # noqa: PLR2004 - three letters


def test_each_record_is_given_the_item_it_names(tmp_path: Path, ran: Ran) -> None:
    """The sums of the letters come back in the order of the items."""
    made = _made(ran, SPLIT, "segments", LETTERS)
    first, second, third, again = (float(v) for v in _outputs(ran(_plan(tmp_path, HEAR, _items(made)))))
    assert first == again < second < third


def test_an_item_past_the_end_is_refused_at_planning(tmp_path: Path, ran: Ran) -> None:
    """The error names the record and the item."""
    made = _made(ran, SPLIT, "segments", "a")
    with pytest.raises(InputUnreadable, match="record 'r'.*no item 1"):
        _plan(tmp_path, HEAR, {"r": made.model_copy(update={"item": 1})})


def test_a_sound_is_refused_by_a_port_of_another_type(tmp_path: Path, ran: Ran) -> None:
    """The type of an item is known without reading it."""
    made = _made(ran, SPLIT, "segments", "a")
    with pytest.raises(InputMismatch, match="record 'r'.*list"):
        _plan(tmp_path, FIRST, {"r": made.model_copy(update={"item": 0})})


def test_the_frame_of_a_stored_input_gives_the_start_of_what_is_made(tmp_path: Path, ran: Ran) -> None:
    """An entry holds no start; the input's own is on the output."""
    item = _items(_made(ran, SPLIT, "segments", "b"))["r0"]
    [plain] = _outputs(ran(_plan(tmp_path, ECHO, {"r": item})))
    assert isinstance(plain, Audio) and plain.anchor.absolute_start_ns is None
    framed = item.model_copy(update={"frame": ClockFrame.of({"parent": LIVE})})
    [moved] = _outputs(ran(_plan(tmp_path, ECHO, {"r": framed})))
    assert isinstance(moved, Audio) and moved.anchor == LIVE


def test_a_stored_absence_is_refused_at_planning(tmp_path: Path, ran: Ran) -> None:
    """The message says that it is not supported yet."""
    with pytest.raises(InputMismatch, match="record 'r'.*a stored absence cannot be given"):
        _plan(tmp_path, TITLE, {"r": _made(ran, MAYBE, "value", "content")})


def test_an_entry_of_other_outputs_is_refused_at_planning(tmp_path: Path, ran: Ran) -> None:
    """An address that holds another result than the input names is not used."""
    made = _made(ran, SPLIT, "segments", "a")
    other = made.model_copy(update={"outputs": "output:" + "0" * 64, "item": 0})
    with pytest.raises(InputUnreadable, match="record 'r'.*not in the store"):
        _plan(tmp_path, HEAR, {"r": other})


@pytest.mark.parametrize("policy", ["close", "bytes"])
@pytest.mark.parametrize("order", [("stored", "held"), ("held", "stored")], ids="-".join)
def test_a_stored_and_a_held_sound_of_equal_content_are_given_in_one_run(
    tmp_path: Path, ran: Ran, order: tuple[str, str], policy: str
) -> None:
    """The held one's start does not make the stored one another input."""
    item = _items(_made(ran, SPLIT, "segments", "b"))["r0"]
    [sound] = _outputs(ran(_plan(tmp_path, ECHO, {"r": item})))
    given: dict[str, StoredInput | HeldInput] = {
        "stored": item,
        "held": HeldInput(value=sound.model_copy(update={"anchor": LIVE})),
    }
    placed = _plan(tmp_path, HEAR, {f"r{i}": given[name] for i, name in enumerate(order)}, policy)
    one, two = _outputs(ran(placed))
    assert one == two


def test_a_whole_stored_list_has_another_key_than_the_held_list(tmp_path: Path, ran: Ran) -> None:
    """Both give the same value, and neither serves the other: a held list is keyed by its members."""
    made = _made(ran, SPLIT, "segments", "b,a")
    parts = {f"r{i}": made.model_copy(update={"item": i}) for i in (0, 1)}
    items = _outputs(ran(_plan(tmp_path, ECHO, parts)))
    stored = ran(_plan(tmp_path, FIRST, {"r": made}))
    lineage = str(stored.lineage("made", "r"))
    assert "elements_test.split" in lineage and "not recorded" not in lineage
    held = ran(_plan(tmp_path, FIRST, {"r": HeldInput(value=items)}))
    assert [a.identity for a in _outputs(stored)] == [a.identity for a in _outputs(held)]
    assert held.run is not None
    assert {e.kind for e in terminal_events(held.run.events(own=True)).values()} == {"finished"}


def test_a_stored_input_stands_in_a_list_beside_a_step(tmp_path: Path, ran: Ran) -> None:
    """A member that an earlier run stored is read from the store, and the lineage names the step that made it."""
    made = _made(ran, TITLE, "value", "a")
    graph = {
        "inputs": {"x": "list[json]"},
        "nodes": [task("t", TITLE), task("j", JOIN)],
        "edges": [
            edge("input.x", "t.title", "map"),
            edge("input.x", "j.values", "map") | {"position": 0},
            edge("t.value", "j.values", "collect") | {"position": 1},
        ],
        "outputs": {"made": "j.value"},
    }
    records = RecordSet([Record(id="r", inputs={"x": made})])
    placed = plan(
        Graph.model_validate(graph), records, config=RunConfig(), execution=POOL_PROFILE, store=tmp_path / "store"
    )
    results = ran(placed)
    assert _outputs(results) == ["t:a+t:t:a"]
    assert "not recorded" not in str(results.lineage("made", "r"))
