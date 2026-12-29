"""An entry is reused as long as the identity rules of the types it uses are the ones it was stored under (#976)."""

import dataclasses
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
from content_keys_fixture import (
    CHAIN,
    CHAIN_EDGES,
    EMBED,
    EMBEDDED,
    EMBEDDED_EDGES,
    HEAR,
    STEM,
    _this_interpreter,
    config_of,
    graph_of,
    packaged,  # noqa: F401 - the autouse fixture of every test here
    planned,
    ran,
    terminal,
    use_lock,
)
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.identity import EXACT_SLICE, Grid, IdentityPolicy, TypeHasher
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import TYPE_TAGS, wire_form
from senselab_core.runtime import call
from senselab_core.runtime.call import use_packaged
from senselab_core.runtime.execution.events import read_events
from senselab_core.runtime.execution.outcomes import RuledOutTally
from senselab_core.runtime.execution.outputs import decoded, port_identities
from senselab_core.runtime.execution.port_tags import port_tags
from senselab_core.runtime.execution.portable import IDENTITY_POLICY, JOB, other_slice
from senselab_core.runtime.execution.records import policy_record
from senselab_core.runtime.identity_policies import register_identity_policy, unregister_identity_policy
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.testing.values import samples_of


def _quantised(field: str, step: float) -> TypeHasher:
    return TypeHasher(canonical="quantised", precision={field: Grid(step=step, relative=0.0)})


def _policy(**types: TypeHasher) -> IdentityPolicy:
    return IdentityPolicy(name="p", types={k.replace("_", "-") + "@1": h for k, h in types.items()})


def _spec(inputs: dict[str, str], outputs: dict[str, str]) -> TaskSpec:
    return TaskSpec(name="t", version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams)


def _entry(policy: IdentityPolicy, spec: TaskSpec) -> dict[str, Any]:
    return {JOB: {IDENTITY_POLICY: policy_record(policy, "b", port_tags(spec))}}


AGREEMENT = _spec({"audio": "Audio"}, {"agreement": "RecognizerAgreement"})
AUDIO = Audio.from_array(numpy.array([0.5, 0.25], dtype=numpy.float32), 8000)
SAMPLES = _quantised("groups.*.data", 1.0)
ONE, TWO = _quantised("vector", 1.0), _quantised("vector", 2.0)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("before", "after", "other"),
    [
        (_policy(timemap=ONE), _policy(timemap=ONE, trials=ONE), False),
        (_policy(timemap=ONE, trials=ONE), _policy(timemap=ONE, trials=TWO), False),
        (_policy(timemap=ONE), _policy(timemap=TWO), True),
        (_policy(), _policy(timemap=ONE), True),
        (_policy(timemap=ONE), _policy(), True),
    ],
    ids=["type-added", "unused-changed", "used-changed", "exact-to-quantised", "quantised-to-exact"],
)
def test_an_entry_is_of_other_rules_only_for_a_type_it_uses(
    before: IdentityPolicy, after: IdentityPolicy, other: bool
) -> None:
    """The rule of a type no port carries does not matter; that of one a port carries does, in both directions."""
    entry = _entry(before, _spec({"map": "TimeMap"}, {"value": "json"}))
    assert not other_slice(entry, before) and other_slice(entry, after) is other


@pytest.mark.logic
def test_a_nested_type_counts() -> None:
    """The rule of a type held inside a port's value counts, here the intervals of a `RecognizerAgreement`."""
    rule = IdentityPolicy(name="p", types={"intervals@3": _quantised("values.*", 1.0)})
    assert other_slice(_entry(_policy(), AGREEMENT), rule) and other_slice(_entry(rule, AGREEMENT), _policy())
    assert not other_slice(_entry(_policy(), _spec({"audio": "Audio"}, {"value": "json"})), rule)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("declared", "carried"),
    [
        ("list[Embedding]", {"embedding@1"}),
        ("list[list[Embedding]]", {"embedding@1"}),
        ("Embedded", {"embedding@1", "embedding-rows@1"}),
        ("Recording", {"recording@3", "audio@3", "accelerometry@1", "regular-recording@1", "regular-group@3"}),
        ("json", set()),
    ],
)
def test_the_declared_ports_name_the_types_of_an_entry(declared: str, carried: set[str]) -> None:
    """A type counts when its port may hold it, though this job's list was empty or its value an `Absent`."""
    for spec in (_spec({"x": declared}, {"y": "json"}), _spec({"x": "json"}, {"y": declared})):
        assert carried <= port_tags(spec) <= TYPE_TAGS and "absent@1" in port_tags(spec)


@pytest.mark.logic
def test_an_entry_that_records_no_types_is_not_reused() -> None:
    """An entry stored with the digest of the whole policy says nothing about its types."""
    entry = _entry(_policy(), AGREEMENT)
    del entry[JOB][IDENTITY_POLICY]["types"]
    assert other_slice(entry, _policy())


def _policies(**types: dict[str, TypeHasher]) -> list[IdentityPolicy]:
    return [IdentityPolicy(name=f"entry-types-{name}", types=held) for name, held in types.items()]


@pytest.mark.contract
@pytest.mark.parametrize("here", [True, False], ids=["coordinator-looks-up", "worker-looks-up"])
def test_a_run_computes_only_what_a_changed_rule_concerns_and_says_how_much(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, here: bool
) -> None:
    """A changed rule of an unused type leaves every entry in use; one of `Embedding` runs its jobs again."""
    embedded = {"embedding@1": ONE}
    policies = _policies(
        first=embedded, unused={**embedded, "timemap@1": _quantised("drift_ppm", 1.0)}, used={"embedding@1": TWO}
    )
    for policy in policies:
        register_identity_policy(policy)
    graph = graph_of([*CHAIN, *EMBEDDED], [*CHAIN_EDGES, *EMBEDDED_EDGES], text="list[json]", number="list[json]")
    rows = [{"text": "x~1", "number": "0.25"}, {"text": "y~1", "number": "3"}]
    store = tmp_path / "first" / "pool" / "store"
    hits, new = [("cache_hit", "exact")] * 2, [("finished", None)] * 2
    try:
        first, values = planned(graph, rows, config_of(policies[0].name))
        ran(first, values, tmp_path / "first")
        found = {}
        for policy in policies[1:]:
            caplog.clear()
            moved = dataclasses.replace(first, config=config_of(policy.name))
            with caplog.at_level(logging.WARNING, logger="senselab"):
                outcome, _, events = ran(moved, values, tmp_path / policy.name, results=store, here=here)
            assert outcome.done
            said = [r.getMessage() for r in caplog.records if "identity rules" in r.getMessage()]
            found[policy.name] = ([terminal(events, n) for n in "abe"], said)
    finally:
        for policy in policies:
            unregister_identity_policy(policy.name)
    assert found["entry-types-unused"] == ([hits, hits, hits], [])
    ends, said = found["entry-types-used"]
    assert ends == [hits, hits, new] and [s.split(":")[0].split(" ")[:2] for s in said] == [
        ["node", "e"],
        ["2", "stored"],
    ]


def _queued(events: Sequence[Any]) -> Counter[str]:
    return Counter(e.node for e in events if e.kind == "queued")


class _Said(logging.Handler):
    """Each warning about identity rules, with how often jobs of each node were logged queued before it."""

    def __init__(self, run: Path) -> None:
        super().__init__(logging.WARNING)
        self.run, self.said = run, []  # type: ignore[var-annotated]

    def emit(self, record: logging.LogRecord) -> None:
        """Hold the message and the counts."""
        if "identity rules" in (text := record.getMessage()):
            self.said.append((text, _queued(read_events(self.run))))


@pytest.mark.contract
def test_the_plan_and_the_run_say_which_results_the_identity_rules_alone_keep_out(tmp_path: Path) -> None:
    """The plan gives the number; the run names a node once, before a job of it is sent, and ends with the total.

    A result of another env lock too, or of a refused license, is out for a second reason: none of it is said.
    """
    use_packaged(dataclasses.replace(call.packaged(), env_built=lambda *_: True, env_read=_this_interpreter))
    policies = _policies(before={"embedding@1": ONE}, after={"embedding@1": TWO})
    edges = [("input.text", "a.text", "map"), ("a.value", "e.number", "plain"), ("input.number", "n.number", "map")]
    graph = graph_of([("a", STEM), ("e", EMBED), ("n", EMBED)], edges, text="list[json]", number="list[json]")
    rows = [{"text": "0.25~1", "number": "5"}, {"text": "3~1", "number": "7"}]
    logger = logging.getLogger("senselab")
    heard: dict[str, _Said] = {}
    explained: dict[str, str] = {}
    queued: dict[str, Counter[str]] = {}
    node_ends: dict[str, list[tuple[str, str | None]]] = {}
    for policy in policies:
        register_identity_policy(policy)
    try:
        first, values = planned(graph, rows, config_of(policies[0].name))
        after = config_of(policies[1].name)
        refused = dataclasses.replace(after, licenses=LicensePolicy(refuse=frozenset({"MIT"})))
        for name, config, lock in (("rules", after, "one"), ("lock", after, "two"), ("license", refused, "one")):
            root = tmp_path / name
            use_lock("one")
            ran(first, values, root / "before")
            use_lock(lock)
            store, moved = root / "before" / "pool" / "store", dataclasses.replace(first, config=config)
            explained[name] = moved.explain(values=values, store=store, root=root / "runs")
            heard[name] = _Said(root / "after" / "run")
            logger.addHandler(heard[name])
            _, _, events = ran(moved, values, root / "after", results=store)
            logger.removeHandler(heard[name])
            node_ends[name], queued[name] = terminal(events, "n"), _queued(events)
    finally:
        for handler in heard.values():
            logger.removeHandler(handler)
        for policy in policies:
            unregister_identity_policy(policy.name)
    [line] = [text for text in explained["rules"].splitlines() if "identity rules" in text]
    assert "4 stored results cannot be reused" in line
    *nodes, (total, _) = heard["rules"].said
    assert sorted(text.split(":")[0] for text, _ in nodes) == ["node e", "node n"]
    for text, before in nodes:
        node = text.split(":")[0].removeprefix("node ")
        assert queued["rules"][node] - before[node] == len(rows)
    assert total.startswith("4 stored results")
    assert node_ends["lock"] == node_ends["rules"] == [("finished", None)] * 2
    assert {n: "identity rules" in explained[n] or bool(heard[n].said) for n in ("lock", "license")} == {
        "lock": False,
        "license": False,
    }


@pytest.mark.logic
def test_a_node_is_named_once_however_many_batches_it_has(caplog: pytest.LogCaptureFixture) -> None:
    """Two batches of a node, one of them met twice, give one line for the node and a total of keys."""
    tally = RuledOutTally()
    with caplog.at_level(logging.WARNING, logger="senselab"), tally:
        for node, key, out in (("e", "1", True), ("e", "2", True), ("e", "2", True), ("n", "3", False)):
            tally.add(node, key, out)
    assert [r.getMessage().split(":")[0] for r in caplog.records] == [
        "node e",
        "2 stored results were not reused and are computed again",
    ]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("declared", "value", "keyed"),
    [
        ("list[Embedding]", Embedding(vector=[0.25], space="s"), False),
        ("json", Embedding(vector=[0.25], space="s"), False),
        ("list[Embedding]", [Embedding(vector=[0.25], space="s")], True),
        ("Embedded", Embedding(vector=[0.25], space="s"), True),
        ("Recording", AUDIO, True),
        ("RegularSeries", AUDIO, True),
        ("EmbeddingGroups", samples_of(EmbeddingGroups)[0], True),
    ],
    ids=["one-at-a-list-port", "json-port", "list", "protocol", "subclass", "protocol-of-a-subclass", "group"],
)
def test_a_rule_reaches_an_output_only_through_a_type_its_port_declares(
    declared: str, value: object, keyed: bool
) -> None:
    """An output read as a kernel type is of a listed type; one its port does not read is hashed exact by any policy."""
    spec = _spec({"x": "json"}, {"y": declared})
    types = {"embedding@1": ONE, "audio@3": SAMPLES, "embedding-groups@2": _quantised("similarity", 1.0)}
    policy = IdentityPolicy(name="p", types=types)
    form = [wire_form(v) for v in value] if isinstance(value, list) else wire_form(cast(Any, value))
    hasher = port_identities(decoded(spec, {"y": form}), policy)["y"].hasher
    assert (hasher != EXACT_SLICE) is keyed
    if keyed:
        assert port_tags(spec) & set(types)


@pytest.mark.logic
def test_hear_reads_audio() -> None:
    """The fixture's `hear` counts what an `Audio` holds, and no type of another task."""
    assert port_tags(HEAR) == {"absent@1", "audio@3", "regular-group@3"}
