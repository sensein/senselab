"""The runtime side of `Absent`: its cause vocabulary, its pydra form and the reuse rule for absence."""

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy
import pytest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.identity import NO_EQUIVALENCE, ExecutionContext, ReusePolicy
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import InputMismatch, RunConfig, bind_input
from senselab_core.runtime.execution import absence
from senselab_core.runtime.execution.nodes import PORT
from senselab_core.runtime.execution.outputs import OutputTypeMismatch, as_stored, decoded, read_port
from senselab_core.runtime.execution.records import policy_record
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.store import output_identity
from senselab_core.testing.values import samples_of
from senselab_worker import codec
from senselab_worker.canonical import jcs_dumps
from senselab_worker.faults import ContentFault

HERE = cast(ExecutionContext, samples_of(ExecutionContext)[0])
CONTENT = (
    "unfitted",
    "no-verified-producer",
    "not-routed",
    "no-speech",
    "out-of-protocol",
    "not-measured",
    "not-requested",
    "no-video",
    "no-audio",
    "no-frames",
    "unreadable",
    "too-short",
    "too-long",
    "invalid-reply",
    "not-stated",
    "no-face",
    "too-small",
    "invalid-vector",
)
ENVIRONMENT = ("awaiting-review", "resource-unavailable")
CAUSES = [("content", c) for c in CONTENT] + [("environment", c) for c in ENVIRONMENT]
UNLICENSED_OK = RunConfig(licenses=LicensePolicy(allow_unlicensed_hits=True))
SPEC = TaskSpec(
    name="absence_test.t",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"v": "Metric", "many": "list[Metric]", "j": "json", "rows": "EmbeddingRows", "groups": "EmbeddingGroups"},
    params=TaskParams,
)
RECORD = {"scheme": "pydra-identity@2", "kind": "python", "inputs": {"text": "senselab_content@1:" + "0" * 64}}
"""A node job's record."""
CHECKSUM = "python-" + hashlib.sha256(jcs_dumps(RECORD)).hexdigest()
"""pydra's checksum of `RECORD`."""


def _absent(cause_class: str, cause: str, source: str | None = None) -> Absent:
    return Absent.model_validate({"cause_class": cause_class, "cause": cause, "source": source})


def _form(cause_class: str, cause: str, source: str | None = None) -> dict[str, Any]:
    return wire_form(_absent(cause_class, cause, source))


@pytest.mark.logic
def test_the_vocabulary_classes_its_causes() -> None:
    """The packaged vocabulary names the content and the environment causes."""
    vocabulary = absence.vocabulary()
    assert (vocabulary.content, vocabulary.environment) == (CONTENT, ENVIRONMENT)


@pytest.mark.logic
@pytest.mark.parametrize(("cause_class", "cause"), CAUSES)
def test_every_vocabulary_cause_is_accepted_in_its_class(cause_class: str, cause: str) -> None:
    """A cause of the vocabulary passes in the class that lists it."""
    given = _absent(cause_class, cause)
    assert absence.check_cause(given) is given


@pytest.mark.logic
@pytest.mark.parametrize(("cause_class", "cause"), [("content", "bogus"), ("environment", "unfitted")])
def test_unknown_cause_refused_naming_vocabulary(cause_class: str, cause: str) -> None:
    """A cause outside its class is refused, and the error lists the vocabulary so the fix is in the message."""
    with pytest.raises(absence.UnknownCause) as caught:
        absence.check_cause(_absent(cause_class, cause))
    message = str(caught.value)
    assert repr(cause) in message
    assert all(c in message for c in (*CONTENT, *ENVIRONMENT))


@pytest.mark.logic
def test_any_declared_port_reads_an_absence_form() -> None:
    """A port declared with a kernel type, a list or a plain type reads an absence form as an `Absent`."""
    form = _form("content", "no-speech", "n/1")
    for declared in ("Metric", "list[Metric]", "sha256", "json"):
        read = read_port("t", "v", declared, form)
        assert isinstance(read, Absent)
        assert (read.cause_class, read.cause, read.source) == ("content", "no-speech", "n/1")


@pytest.mark.logic
@pytest.mark.parametrize(
    "outputs",
    [
        {"v": _form("content", "bogus")},
        {"many": [_form("content", "no-speech"), _form("environment", "unfitted")]},
        {"j": {"x": [{"y": _form("content", "bogus")}]}},
        {"j": {"x": {"format": "absent@1.0", "cause": "unfitted"}}},
    ],
)
def test_an_invalid_absence_anywhere_in_the_outputs_is_a_content_fault(outputs: dict[str, Any]) -> None:
    """A cause outside the vocabulary, or a malformed form, at a port or nested in a list or object is refused."""
    with pytest.raises(OutputTypeMismatch) as caught:
        decoded(SPEC, outputs)
    assert isinstance(caught.value, ContentFault)


def _rows(cause: str) -> EmbeddingRows:
    return EmbeddingRows(vectors=[[1.0, 0.0], [numpy.nan, numpy.nan]], missing=(None, cause), space="s")


@pytest.mark.logic
def test_a_row_without_an_embedding_has_a_content_cause_of_the_vocabulary() -> None:
    """A row's cause is one an `Absent` may have, of the content alone: from a backend and from a caller."""
    form = wire_form(_rows("too-small"))
    assert decoded(SPEC, {"rows": form})["rows"] == _rows("too-small")
    assert bind_input("rows", "EmbeddingRows", _rows("too-small"))[1] == _rows("too-small")
    for cause in ("bogus", "resource-unavailable"):
        with pytest.raises(OutputTypeMismatch, match=f"'{cause}' is not a content cause"):
            decoded(SPEC, {"rows": wire_form(_rows(cause))})
        with pytest.raises(InputMismatch, match=f"'{cause}' is not a content cause"):
            bind_input("rows", "EmbeddingRows", _rows(cause))


@pytest.mark.logic
def test_the_groups_name_an_absent_value_by_a_content_cause_of_the_vocabulary() -> None:
    """A value the environment could not give now is no value left out, so its cause is refused as a made-up one is."""
    held = cast(EmbeddingGroups, samples_of(EmbeddingGroups)[0])
    for cause in ("bogus", "resource-unavailable"):
        named = held.model_copy(update={"absent_source": numpy.array([9]), "absent_cause": (cause,)})
        with pytest.raises(OutputTypeMismatch, match=f"'{cause}' is not a content cause"):
            decoded(SPEC, {"groups": wire_form(named)})


@pytest.mark.logic
def test_outputs_declared_of_the_same_rows_have_as_many() -> None:
    """Three faces with two embeddings would give a later face another one's time; an absent output is not counted."""
    spec = SPEC.model_copy(update={"outputs": {"faces": "Intervals", "rows": "EmbeddingRows"}, "same_rows": ()})
    paired = TaskSpec.model_validate(spec.model_copy(update={"same_rows": ("faces", "rows")}).model_dump())

    def faces(count: int) -> dict[str, Any]:
        at = numpy.arange(count)
        found = Intervals(
            start_ns=at, end_ns=at + 1, label=numpy.array(["face"] * count, dtype=str), clock_id="c", time_step_ns=1
        )
        return wire_form(found)

    rows = wire_form(_rows("too-small"))
    assert set(decoded(paired, {"faces": faces(2), "rows": rows})) == {"faces", "rows"}
    decoded(paired, {"faces": faces(3), "rows": _form("content", "no-video")})
    with pytest.raises(OutputTypeMismatch, match=r"faces.*3.*rows.*2"):
        decoded(paired, {"faces": faces(3), "rows": rows})


@pytest.mark.logic
def test_the_same_absence_from_two_nodes_has_one_stored_identity() -> None:
    """`source` is provenance: stored outputs drop it, so two node names give one output identity."""
    identities = {
        output_identity(as_stored(SPEC, {"v": _form("content", "unfitted", source), "j": 1}, frozenset())[1])
        for source in ("node/1", "node/2", None)
    }
    assert len(identities) == 1


@pytest.mark.logic
def test_the_worker_codec_carries_an_absence_form_unchanged(tmp_path: Path) -> None:
    """A backend returns an absence as its wire form, an object of a result message; the codec adds nothing to it."""
    message = {"id": "r", "item": "0", "outputs": {"value": _form("environment", "resource-unavailable")}}
    assert codec.decode(codec.encode(message, "result", array_dir=tmp_path), "result", array_dir=tmp_path) == message


@pytest.mark.logic
def test_classes_in_finds_each_class_held_in_outputs() -> None:
    """The classes of every absence in an outputs mapping, nested in lists and objects, as a sorted tuple."""
    content, environment = _form("content", "unfitted"), _form("environment", "awaiting-review")
    assert absence.classes_in({"a": 1, "b": [content, {"x": content}]}) == ("content",)
    assert absence.classes_in({"a": [{"x": environment}], "b": content}) == ("content", "environment")
    assert absence.classes_in({"a": [1, "x"], "b": {"c": None}}) == ()


def _pydra() -> Any:  # noqa: ANN401 - the pydra module
    return pytest.importorskip("senselab_core.vendor.pydra.engine.absent")


@pytest.mark.logic
@pytest.mark.parametrize(("cause_class", "cause"), CAUSES)
def test_absent_round_trips_wire_and_pydra(cause_class: str, cause: str) -> None:
    """Through the wire form and through pydra's `Absent`, class, cause and source survive."""
    pydra = _pydra()
    given = _absent(cause_class, cause, "node/2")
    assert isinstance(read_port("t", "v", "json", wire_form(given)), Absent)
    there = absence.to_pydra(given)
    assert isinstance(there, pydra.Absent)
    assert there.source == "node/2"
    back = absence.from_pydra(there)
    assert back == given
    assert back.source == "node/2"


@pytest.mark.logic
def test_not_routed_is_pydras_own_cause_both_ways() -> None:
    """Pydra writes `not-routed` with no class: it is a content cause, and goes back to pydra as that same cause."""
    pydra = _pydra()
    mine = absence.from_pydra(pydra.Absent(cause=pydra.NOT_ROUTED, source="gate"))
    assert (mine.cause_class, mine.cause, mine.source) == ("content", "not-routed", "gate")
    assert absence.to_pydra(mine) == pydra.Absent(cause=pydra.NOT_ROUTED, source="gate")
    assert absence.to_pydra(_absent("content", "unfitted")).cause == "content:unfitted"


@pytest.mark.logic
@pytest.mark.parametrize("cause", ["free text", "other:unfitted", "content:bogus", "environment:unfitted"])
def test_a_pydra_cause_outside_the_vocabulary_is_refused(cause: str) -> None:
    """A pydra `Absent` whose cause is not `<class>:<cause>` of the vocabulary does not become a senselab one."""
    pydra = _pydra()
    with pytest.raises(absence.UnknownCause, match="content"):
        absence.from_pydra(pydra.Absent(cause=cause))


def _context(classes: object) -> dict[str, Any]:
    from senselab_core.runtime.execution import portable

    policy = policy_record(UNLICENSED_OK.identity_policy, "b", [])
    section = {
        portable.ABSENT_SECTION: classes,
        "identity_policy": policy,
        **dict.fromkeys(portable.REQUIRED, {}),
    }
    return {**HERE.model_dump(mode="json"), portable.JOB: section}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("classes", "refused"),
    [([], False), (["content"], False), (["environment"], True), (["content", "environment"], True), ("x", True)],
)
def test_a_context_refuses_what_holds_an_environment_absence(classes: object, refused: bool) -> None:
    """Only an entry whose outputs hold no environment absence may be served; a malformed record is not served."""
    pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")
    from senselab_core.runtime.execution import portable

    assert portable.refuses(_context(classes)) is refused
    assert portable.refuses(HERE.model_dump(mode="json")) is False
    assert portable.refuses({**HERE.model_dump(mode="json"), portable.JOB: "x"}) is True


def _carry() -> Any:  # noqa: ANN401 - a JobCarry
    """A real `JobCarry`, looked up in `HERE`, whose only live parts are its key, run, backend and context."""
    from senselab_core.runtime.execution import portable

    return portable.JobCarry(
        job=None,  # type: ignore[arg-type]
        key_digest=CHECKSUM,
        placement=SimpleNamespace(backend=SimpleNamespace(name="b")),  # type: ignore[arg-type]
        env=None,  # type: ignore[arg-type]
        expected=None,
        profile=SimpleNamespace(identity_digest=lambda: "p"),  # type: ignore[arg-type]
        code_license=None,
        context=HERE,
        run=UNLICENSED_OK,
        attempt="a",
        decoder=None,
        store=Path(),
        work=Path(),
        lookup=True,
    )


@pytest.mark.logic
def test_a_job_records_the_absence_classes_its_call_noted() -> None:
    """The section a job commits holds the classes its call noted, once: the next job of the key notes none."""
    pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")
    from senselab_core.runtime.execution import portable

    portable.ran("k" * 64, datetime.now(timezone.utc), "output:x", {}, {}, ("environment",))
    assert portable.noted("k" * 64)[portable.ABSENT_SECTION] == ["environment"]
    assert portable.noted("k" * 64)[portable.ABSENT_SECTION] == []


def _store(tmp_path: Path, name: str) -> Any:  # noqa: ANN401 - a pydra PortableStore
    store_type = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.store").PortableStore
    from senselab_core.runtime.execution import portable

    return store_type(
        tmp_path / name,
        trust="shared",
        identity=portable.SenselabIdentity(),
        reuse=portable.SenselabReuse(),
        work_dir=lambda _c, _f, attempt: tmp_path / "work" / attempt,
    )


def _serves(store: Any) -> bool:  # noqa: ANN401 - a pydra PortableStore
    """Whether `store` would serve the job of `CHECKSUM` looked up in `HERE` (`PortableStore.verdict`)."""
    verdict = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse").Verdict
    found, _ = store.verdict(SimpleNamespace(checksum=CHECKSUM, context=_context([]), task=_task()))
    return found is verdict.SERVE


def _publish(store: Any, classes: list[str], value: object) -> None:  # noqa: ANN401

    store.publish(CHECKSUM, RECORD, _context(classes), {f"{PORT}v": value}, None, None)


@pytest.mark.logic
@pytest.mark.parametrize(("classes", "served"), [(["environment"], False), (["content"], True), ([], True)])
def test_environment_absent_never_served_and_content_absent_served(
    tmp_path: Path, classes: list[str], served: bool
) -> None:
    """A probe finds an entry unless its outputs hold an environment absence; a content absence is a result."""
    pytest.importorskip("senselab_core.vendor.pydra.engine.submitter")

    store = _store(tmp_path, "s")
    _publish(store, classes, _form("environment" if classes == ["environment"] else "content", "unfitted"))
    assert _serves(store) is served


@pytest.mark.logic
@pytest.mark.parametrize("section", ["port_clocks", "element_clocks"])
def test_an_entry_recorded_without_a_clock_section_is_replaced_never_served(tmp_path: Path, section: str) -> None:
    """An entry whose record lacks the clocks its ports carry is found as `Replace`, so its job runs once again."""
    reuse = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse")
    from senselab_core.runtime.execution import portable

    store = _store(tmp_path, "s")
    context = _context([])
    context[portable.JOB] = {k: v for k, v in context[portable.JOB].items() if k != section}
    store.publish(CHECKSUM, RECORD, context, {f"{PORT}v": 1}, None, None)
    assert not _serves(store)
    assert isinstance(store.find(SimpleNamespace(checksum=CHECKSUM, context=_context([]), task=_task())), reuse.Replace)


def _task() -> Any:  # noqa: ANN401 - a pydra task as the store reads it: its job and its declared outputs
    python = pytest.importorskip("senselab_core.vendor.pydra.compose.python")

    def nothing() -> dict[str, Any]:
        return {}

    declared = python.define(nothing, outputs={f"{PORT}v": Any}, name="Declared")
    return SimpleNamespace(carried=_carry(), Outputs=declared.Outputs)


@pytest.mark.logic
def test_recompute_commits_over_unserved_environment_entry(tmp_path: Path) -> None:
    """An environment-absent entry is found as `Replace`, committed over, and the fresh entry is then served."""
    reuse = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse")
    from senselab_core.runtime.execution import portable

    store = _store(tmp_path, "s")
    _publish(store, ["environment"], _form("environment", "awaiting-review"))
    job = SimpleNamespace(checksum=CHECKSUM, context=_context([]), task=_task())
    found = store.find(job)
    assert isinstance(found, reuse.Replace)
    committed = store.publish(
        CHECKSUM,
        RECORD,
        _context([]),
        {f"{PORT}v": 1},
        None,
        None,
        replace=True,
        expected=found.replaces,
    )
    assert committed.stored and _serves(store)
    assert portable.held_outputs(store.read(committed.entry, None)) == {"v": 1}


@pytest.mark.logic
def test_a_second_lookup_of_a_job_forgets_what_the_first_noted(tmp_path: Path) -> None:
    """A result of other identity rules is noted; once it is replaced, a lookup of the same job notes none."""
    from senselab_core.runtime.execution import portable

    store, task = _store(tmp_path, "s"), _task()
    job = SimpleNamespace(checksum=CHECKSUM, context=_context([]), task=task)
    old = _context([])
    old[portable.JOB] = {
        **old[portable.JOB],
        portable.IDENTITY_POLICY: {**old[portable.JOB][portable.IDENTITY_POLICY], "slice": "another"},
    }
    store.publish(CHECKSUM, RECORD, old, {f"{PORT}v": 0}, None, None)
    store.verdict(job)
    assert portable.ruled_out(task)
    found = store.find(job)
    store.publish(CHECKSUM, RECORD, _context([]), {f"{PORT}v": 1}, None, None, replace=True, expected=found.replaces)
    assert _serves(store) and not portable.ruled_out(task)


@pytest.mark.logic
def test_an_environment_absent_entry_is_replaced_by_the_hook_and_misses_in_the_store(tmp_path: Path) -> None:
    """The hook's verdict on an environment-absent entry is REPLACE, and a plain lookup finds nothing."""
    verdict = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse").Verdict
    from senselab_core.runtime.execution import portable

    store = _store(tmp_path, "s")
    _publish(store, ["environment"], _form("environment", "awaiting-review"))
    task = _task()
    [candidate] = portable.ranked(store.stored(CHECKSUM), HERE, ReusePolicy.EXACT, "b", NO_EQUIVALENCE)
    assert portable.SenselabReuse().verdict(candidate, {}, task) is verdict.REPLACE
    assert store.lookup(CHECKSUM, _context([]), task) is None
