"""An entry is reused as long as the identity rules of the types it uses are the ones it was stored under (#976)."""

import dataclasses
import logging
from pathlib import Path
from typing import Any, cast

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
)
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.identity import Grid, IdentityPolicy, TypeHasher
from senselab_core.kernel.wire import TYPE_TAGS
from senselab_core.runtime import call
from senselab_core.runtime.call import use_packaged
from senselab_core.runtime.execution.absence import ENVIRONMENT
from senselab_core.runtime.execution.events import read_events
from senselab_core.runtime.execution.port_tags import port_tags
from senselab_core.runtime.execution.portable import ABSENT_SECTION, IDENTITY_POLICY, JOB, other_slice
from senselab_core.runtime.execution.records import policy_record
from senselab_core.runtime.execution.ruled_out import RuledOut
from senselab_core.runtime.identity_policies import register_identity_policy, unregister_identity_policy


def _quantised(field: str, step: float) -> TypeHasher:
    return TypeHasher(canonical="quantised", precision={field: Grid(step=step, relative=0.0)})


def _policy(**types: TypeHasher) -> IdentityPolicy:
    return IdentityPolicy(name="p", types={k.replace("_", "-") + "@1": h for k, h in types.items()})


def _spec(inputs: dict[str, str], outputs: dict[str, str]) -> TaskSpec:
    return TaskSpec(name="t", version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams)


def _entry(policy: IdentityPolicy, spec: TaskSpec) -> dict[str, Any]:
    return {JOB: {IDENTITY_POLICY: policy_record(policy, "b", port_tags(spec))}}


AGREEMENT = _spec({"audio": "Audio"}, {"agreement": "RecognizerAgreement"})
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
        ("Recording", {"recording@3", "audio@3", "accelerometry@1", "regular-group@3"}),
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
    """A changed rule of an unused type leaves every entry in use; one of `Embedding` runs its jobs again, said once."""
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
    assert ends == [hits, hits, new] and len(said) == 1 and said[0].startswith("2 stored results")


class _Entries:
    """A store of recorded contexts by key; `gone` cannot be read."""

    def __init__(self, contexts: dict[str, list[dict[str, Any]]]) -> None:
        self.contexts = contexts

    def stored(self, checksum: str) -> list[tuple[None, dict[str, Any], str]]:
        """Return the entries of `checksum` as `PortableStore.stored` does."""
        if checksum == "gone":
            raise OSError(checksum)
        return [(None, context, "") for context in self.contexts.get(checksum, [])]


@pytest.mark.logic
def test_a_key_is_ruled_out_when_all_its_results_are_of_other_rules() -> None:
    """A key with a result of the same rules, with no result, or with an absence of an environment alone is not."""
    used = _spec({"map": "TimeMap"}, {"value": "json"})
    old, new = _entry(_policy(), used), _entry(_policy(timemap=ONE), used)
    absence = {JOB: {**old[JOB], ABSENT_SECTION: [ENVIRONMENT]}}
    entries = _Entries({"old": [old], "both": [old, new], "new": [new], "absence": [absence], "mixed": [absence, old]})
    found = RuledOut(cast(Any, entries), _policy(timemap=ONE), threads=2)
    found.ask([*entries.contexts, "none", "gone"])
    assert found.keys == {"old", "mixed"}


class _Said(logging.Handler):
    """Each warning about identity rules, with the nodes of the jobs that were computed when it was logged."""

    def __init__(self, run: Path) -> None:
        super().__init__(logging.WARNING)
        self.run, self.said = run, []  # type: ignore[var-annotated]

    def emit(self, record: logging.LogRecord) -> None:
        """Hold the message and the nodes whose jobs finished."""
        if "identity rules" in (text := record.getMessage()):
            done = {e.node for e in read_events(self.run) if e.kind == "finished"} if self.run.exists() else set()
            self.said.append((text, done))


@pytest.mark.contract
def test_a_run_says_before_each_step_that_its_stored_results_cannot_be_reused(tmp_path: Path) -> None:
    """The plan names the number and the reason; the run logs it before a job of the node is computed.

    `e` reads the output of `a`, so its keys are known only once `a` was served; `n` reads a graph input.
    """
    use_packaged(dataclasses.replace(call.packaged(), env_built=lambda *_: True, env_read=_this_interpreter))
    policies = _policies(before={"embedding@1": ONE}, after={"embedding@1": TWO})
    for policy in policies:
        register_identity_policy(policy)
    edges = [("input.text", "a.text", "map"), ("a.value", "e.number", "plain"), ("input.number", "n.number", "map")]
    graph = graph_of([("a", STEM), ("e", EMBED), ("n", EMBED)], edges, text="list[json]", number="list[json]")
    rows = [{"text": "0.25~1", "number": "5"}, {"text": "3~1", "number": "7"}]
    store = tmp_path / "first" / "pool" / "store"
    logger = logging.getLogger("senselab")
    heard = _Said(tmp_path / "second" / "run")
    logger.addHandler(heard)
    try:
        first, values = planned(graph, rows, config_of(policies[0].name))
        ran(first, values, tmp_path / "first")
        moved = dataclasses.replace(first, config=config_of(policies[1].name))
        explained = moved.explain(values=values, store=store, root=tmp_path / "runs")
        assert not heard.said and "identity rules" not in first.explain(values=values, store=store)
        ran(moved, values, tmp_path / "second", results=store)
    finally:
        logger.removeHandler(heard)
        for policy in policies:
            unregister_identity_policy(policy.name)
    [line] = [text for text in explained.splitlines() if "identity rules" in text]
    assert "4 stored results cannot be reused" in line
    [start, node, end] = heard.said
    assert start[0].startswith("2 stored results") and not start[1]
    assert node[0].startswith("node e: ") and "e" not in node[1]
    assert end[0].startswith("4 stored results")


@pytest.mark.logic
def test_hear_reads_audio() -> None:
    """The fixture's `hear` counts what an `Audio` holds, and no type of another task."""
    assert port_tags(HEAR) == {"absent@1", "audio@3", "regular-group@3"}
