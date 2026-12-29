"""The manifest of a graph's inputs: bound from a dataset's records and broadcast values, or from a task call."""

import os
from collections.abc import Collection, Mapping
from typing import Any

from senselab_core.kernel.dataset import Dataset, InputManifest, ManifestRow
from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.graph import INPUT, Graph, LeafGraph, split
from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.call import (
    ITEM_ID,
    ClocksGiven,
    TaskCall,
    bind_input,
    bind_shared,
    is_json,
    refuse_absent,
    refuse_two_clocks,
)
from senselab_core.runtime.datasets import OpenStored, record_bind, sourced_manifest

Bound = tuple[InputManifest, dict[str, Any], dict[InputIdentity, object], dict[str, str], ClocksGiven]
"""What `bind_manifest` returns."""


class RecordBinding(ValueError):
    """A graph over a dataset whose inputs the records and the broadcast values do not bind; `ports` names them."""

    def __init__(self, ports: tuple[str, ...], message: str) -> None:
        """Hold the graph's input `ports` and name them in the message."""
        super().__init__(f"graph inputs {list(ports)}: {message}")
        self.ports = ports


def _record_ports(graph: Graph) -> tuple[dict[str, str], dict[str, str]]:
    """Return the graph inputs a dataset's records bind, with the type each record gives, and the broadcast inputs.

    A record-bound input is a `list[T]` every edge of which is a `map` edge; every record gives each one, so they are
    zipped by record. Every other input is broadcast: one value, given once, for every element.

    Raises:
        RecordBinding: no input is record-bound, or a `list[T]` input is fed by both `map` and other edges.
    """
    record: dict[str, str] = {}
    broadcast: dict[str, str] = {}
    for port, declared in sorted(graph.inputs.items()):
        item = list_item(declared)
        kinds = {e.kind for e in graph.edges if e.source == f"input.{port}"}
        if item is not None and kinds == {"map"}:
            record[port] = item
        elif "map" in kinds:
            raise RecordBinding((port,), f"a record list is fed only by map edges, got {sorted(kinds)}")
        else:
            broadcast[port] = declared
    if not record:
        port, kind = next(iter(sorted(graph.inputs.items())), ("audio", "Audio"))
        listed = kind if list_item(kind) else f"list[{kind}]"
        raise RecordBinding(
            tuple(sorted(graph.inputs)),
            "a graph over a dataset maps at least one list[T] input, one element per record, such as "
            f'pipeline.map(pipeline.input("{port}", "{listed}"))',
        )
    return record, broadcast


def bind_manifest(  # noqa: PLR0913 - the graph and what binds its inputs
    graph: Graph,
    dataset: Dataset | None,
    call: TaskCall | None,
    spec: TaskSpec | None,
    bind: Mapping[str, str],
    inputs: Mapping[str, object],
    accepting: Collection[str],
    placed: Collection[str] = (),
    open_stored: OpenStored | None = None,
    optional: Collection[str] = (),
) -> Bound:
    """Return the records' manifest, the sources its inputs are read from, the live values and the resolved bind.

    The sources are `{"rows": [{port: source}], "shared": {port: source}}`, a row per manifest row and the broadcast
    inputs once (`_source`); the live values are those of the `{"memory": <identity>}` sources, by identity. Over a
    dataset each row holds its record's identity for every record-bound input and the broadcast identity of every
    other input. The resolved bind is `bind` with any automatic binding added (`record_bind`). `accepting` names the
    graph inputs that may be an `Absent` (`accepting_inputs`), `placed` those read by a task that keys a clip's place
    (`placed_inputs`), and `optional` those a record, `inputs` or the call may leave out (`optional_inputs`): a row
    lacks each it leaves out. The last part is what each input is, by identity.
    """
    live: dict[InputIdentity, object] = {}
    if dataset is not None:
        if call is not None and call.inputs:
            raise ValueError("a call planned over a dataset takes its inputs from the records; it gives none itself")
        record, broadcast = _record_ports(graph)
        inputs = {port: value for port, value in inputs.items() if value is not None or port not in optional}
        if not set(broadcast) - set(optional) <= set(inputs) <= set(broadcast):
            raise RecordBinding(
                tuple(sorted(broadcast)), f"the broadcast inputs are given once as inputs; got {sorted(inputs)}"
            )
        for port in sorted(set(broadcast) - set(inputs)):
            if held := [r.id for r in dataset.records() if port in r.inputs]:
                raise RecordBinding((port,), f"read once for all records, and record {held[0]!r} gives its own; map it")
        if set(bind) - set(record):
            raise RecordBinding(tuple(sorted(set(bind) - set(record))), "bind names record-bound inputs only")
        bound = {port: bind_shared(port, kind, inputs[port]) for port, kind in broadcast.items() if port in inputs}
        refuse_absent({port: value for port, (_, value, _) in bound.items()}, accepting)
        shared = {port: identity for port, (identity, _, _) in bound.items()}
        bind = record_bind(dataset, record, bind, optional)
        clocks = _clocks_given(bound, placed)
        built, rows, live = sourced_manifest(
            *(dataset, record),
            bind=bind,
            accepting=accepting,
            clocks=clocks,
            placed=placed,
            open_stored=open_stored,
            optional=optional,
        )
        manifest = InputManifest(
            rows=tuple(ManifestRow(id=r.id, entities=r.entities, inputs={**r.inputs, **shared}) for r in built.rows)
        )
        sources = {port: _source(inputs[port], identity, value, live) for port, (identity, value, _) in bound.items()}
        return manifest, {"rows": rows, "shared": sources}, live, bind, clocks
    if bind or inputs:
        raise ValueError("bind and inputs name the inputs of a graph over a dataset; there is no dataset")
    if call is None or spec is None:
        if graph.inputs:
            raise ValueError(f"the graph has inputs {sorted(graph.inputs)}; they are bound from a dataset's records")
        return InputManifest(), {"rows": [], "shared": {}}, live, {}, {}
    return _call_manifest(call, spec)


def _call_manifest(call: TaskCall, spec: TaskSpec) -> Bound:
    """Return what `bind_manifest` does for a call on its own inputs."""
    given = spec.given(call.inputs)
    bound = {port: bind_input(port, spec.inputs[port], value) for port, value in given.items()}
    refuse_absent({port: value for port, (_, value, _) in bound.items()}, spec.accepting)
    clocks = _clocks_given(bound, {*spec.span_keyed, *spec.source_keyed})
    live: dict[InputIdentity, object] = {}
    identities = {port: identity for port, (identity, _, _) in bound.items()}
    manifest = InputManifest(rows=(ManifestRow(id=ITEM_ID, entities={}, inputs=identities),))
    row = {port: _source(given[port], identity, value, live) for port, (identity, value, _) in bound.items()}
    return manifest, {"rows": [row], "shared": {}}, live, {}, clocks


def _clocks_given(
    bound: Mapping[str, tuple[InputIdentity, object, str | None]], placed: Collection[str]
) -> ClocksGiven:
    """Return the clocks of the inputs `bound` by port, those in `placed` keyed by place (`refuse_two_clocks`)."""
    given: ClocksGiven = {}
    for port, (identity, value, _) in bound.items():
        refuse_two_clocks(given, f"input {port!r}", identity, value, placed=port in placed)
    return given


def accepting_inputs(leaves: LeafGraph, specs: Mapping[str, TaskSpec]) -> set[str]:
    """Return the inputs of `leaves` that no port of a task in `specs` reads without accepting an `Absent`."""
    read = [(split(e.source), split(e.target)) for e in leaves.edges]
    refused = {
        name
        for (source, name), (node, port) in read
        if source == INPUT and node in specs and port not in specs[node].accepting
    }
    return set(leaves.inputs) - refused


def placed_inputs(leaves: LeafGraph, specs: Mapping[str, TaskSpec]) -> set[str]:
    """Return the inputs of `leaves` that a task in `specs` reads by a port that keys a clip's place."""
    read = [(split(e.source), split(e.target)) for e in leaves.edges]
    return {
        name
        for (source, name), (node, port) in read
        if source == INPUT and node in specs and port in (*specs[node].span_keyed, *specs[node].source_keyed)
    }


def _source(given: object, identity: InputIdentity, value: object, live: dict[InputIdentity, object]) -> object:
    """Return what an input given as `given` is read from.

    That is its path as text or its JSON value; any other object is `{"memory": identity}`, its bound `value` added to
    `live`.
    """
    if isinstance(given, os.PathLike):
        return os.fspath(given)
    if is_json(given):
        return given
    live[identity] = value
    return {"memory": identity}
