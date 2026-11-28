"""The runtime side of `Absent`: its cause vocabulary, its pydra form and the reuse rule for absence."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.identity import NO_EQUIVALENCE, ExecutionContext, ReusePolicy
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.execution import absence
from senselab_core.runtime.execution.outputs import OutputTypeMismatch, read_port
from senselab_core.testing.values import samples_of
from senselab_worker import codec

HERE = cast(ExecutionContext, samples_of(ExecutionContext)[0])
CONTENT = ("unfitted", "not-routed", "no-speech", "out-of-protocol")
ENVIRONMENT = ("awaiting-review", "resource-unavailable")
CAUSES = [("content", c) for c in CONTENT] + [("environment", c) for c in ENVIRONMENT]


def _absent(cause_class: str, cause: str, source: str | None = None) -> Absent:
    return Absent.model_validate({"cause_class": cause_class, "cause": cause, "source": source})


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
def test_an_absence_is_read_at_any_declared_port_and_checked() -> None:
    """Any declared port reads an absence form as an `Absent`; a cause outside the vocabulary is refused."""
    form = wire_form(_absent("content", "no-speech", "n/1"))
    for declared in ("Metric", "list[Metric]", "sha256", "json"):
        read = read_port("t", "v", declared, form)
        assert isinstance(read, Absent)
        assert (read.cause_class, read.cause, read.source) == ("content", "no-speech", "n/1")
    with pytest.raises(OutputTypeMismatch, match="bogus"):
        read_port("t", "v", "Metric", {**form, "cause": "bogus"})


@pytest.mark.logic
def test_the_worker_codec_carries_an_absence_form_unchanged(tmp_path: Path) -> None:
    """A backend returns an absence as its wire form, an object of a result message; the codec adds nothing to it."""
    form = wire_form(_absent("environment", "resource-unavailable"))
    message = {"id": "r", "item": "0", "outputs": {"value": form}}
    assert codec.decode(codec.encode(message, "result", array_dir=tmp_path), "result", array_dir=tmp_path) == message


@pytest.mark.logic
def test_classes_in_finds_each_class_held_in_outputs() -> None:
    """The classes of every absence in an outputs mapping, nested in lists and objects, as a sorted tuple."""
    content, environment = (
        wire_form(_absent(*c)) for c in (("content", "unfitted"), ("environment", "awaiting-review"))
    )
    assert absence.classes_in({"a": 1, "b": [content, {"x": content}]}) == ("content",)
    assert absence.classes_in({"a": [{"x": environment}], "b": content}) == ("content", "environment")
    assert absence.classes_in({"a": [1, "x"], "b": {"c": None}}) == ()


def _pydra() -> Any:  # noqa: ANN401 - the pydra module
    return pytest.importorskip("pydra.engine.absent")


@pytest.mark.logic
@pytest.mark.parametrize(("cause_class", "cause"), CAUSES)
def test_absent_round_trips_wire_and_pydra(cause_class: str, cause: str) -> None:
    """Through the wire form and through pydra's `Absent` (cause `<class>:<cause>`), class, cause and source survive."""
    pydra = _pydra()
    given = _absent(cause_class, cause, "node/2")
    assert isinstance(read_port("t", "v", "json", wire_form(given)), Absent)
    there = absence.to_pydra(given)
    assert isinstance(there, pydra.Absent)
    assert (there.cause, there.source) == (f"{cause_class}:{cause}", "node/2")
    back = absence.from_pydra(there)
    assert back == given
    assert back.source == "node/2"


@pytest.mark.logic
def test_pydras_own_not_routed_is_a_content_absence() -> None:
    """Pydra writes `not-routed` with no class; it is a content cause."""
    pydra = _pydra()
    back = absence.from_pydra(pydra.Absent(cause=pydra.NOT_ROUTED, source="gate"))
    assert (back.cause_class, back.cause, back.source) == ("content", "not-routed", "gate")


@pytest.mark.logic
@pytest.mark.parametrize("cause", ["free text", "other:unfitted", "content:bogus", "environment:unfitted"])
def test_a_pydra_cause_outside_the_vocabulary_is_refused(cause: str) -> None:
    """A pydra `Absent` whose cause is not `<class>:<cause>` of the vocabulary does not become a senselab one."""
    pydra = _pydra()
    with pytest.raises(absence.UnknownCause, match="content"):
        absence.from_pydra(pydra.Absent(cause=cause))


def _store_entry(cause_class: str | None) -> tuple[Any, dict[str, Any]]:
    """A stored entry under the context `here`, and its recorded context, noting `cause_class` as an output's class."""
    from senselab_core.runtime.execution import portable

    here = HERE
    section = {portable.ABSENT_SECTION: [] if cause_class is None else [cause_class]}
    return SimpleNamespace(fingerprint=here.fingerprint()), {**here.model_dump(mode="json"), portable.JOB: section}


def _ranked(cause_class: str | None) -> list[Any]:
    from senselab_core.runtime.execution import portable

    here = HERE
    entry, context = _store_entry(cause_class)
    return portable.ranked([(entry, context, "d")], here, ReusePolicy.EXACT, "b", NO_EQUIVALENCE)


@pytest.mark.logic
def test_environment_absent_never_served() -> None:
    """An entry whose outputs hold an environment absence is not a candidate, though its context is the job's own."""
    pytest.importorskip("pydra")
    assert _ranked("environment") == []


@pytest.mark.logic
@pytest.mark.parametrize("cause_class", [None, "content"])
def test_content_absent_served(cause_class: str | None) -> None:
    """An entry with no absence, or only a content one, is a candidate: a content absence is a result."""
    pytest.importorskip("pydra")
    assert len(_ranked(cause_class)) == 1


@pytest.mark.logic
def test_a_job_notes_the_classes_of_its_outputs_in_its_recorded_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """The context a job commits records the absence classes its outputs hold, which `ranked` reads."""
    pytest.importorskip("pydra")
    from senselab_core.runtime.execution import portable

    here = HERE
    doc = SimpleNamespace(
        section=lambda: {},
        execute_context=lambda: here,
        profile=SimpleNamespace(identity_digest=lambda: "p"),
    )
    monkeypatch.setattr(portable, "doc_of", lambda _task: doc)
    portable.ran("k" * 64, datetime.now(timezone.utc), "output:x", ("environment",))
    job = SimpleNamespace(task=None, checksum="k" * 64)
    context = portable.SenselabIdentity().context(job, "execute")
    assert context[portable.JOB][portable.ABSENT_SECTION] == ["environment"]


@pytest.mark.logic
@pytest.mark.xfail(strict=True, reason="pydra keeps the first writer of an address (F1)")
def test_recompute_commits_over_unserved_environment_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry pydra wrote and senselab refuses is replaced by the recomputed result, which is then served."""
    pytest.importorskip("pydra")
    from pydra.engine.portable.store import PortableStore
    from senselab_core.kernel.identity import LogicalKey
    from senselab_core.runtime.call import RunConfig
    from senselab_core.runtime.execution import portable
    from senselab_core.runtime.store import key_record

    here = HERE
    key = LogicalKey(
        task="t.score",
        task_version="1",
        backend="b",
        backend_version="1",
        model=None,
        params={},
        backend_params={},
        inputs={},
    )
    doc = SimpleNamespace(equivalence=NO_EQUIVALENCE, execute_context=lambda: here, run=RunConfig(), key=key)
    monkeypatch.setattr(portable, "doc_of", lambda _task: doc)
    monkeypatch.setattr(portable, "record_reuse", lambda *_a, **_k: None)
    store = PortableStore(
        tmp_path / "store",
        trust="shared",
        identity=portable.SenselabIdentity(),
        reuse=portable.SenselabReuse(),
        work_dir=lambda _c, _f, attempt: tmp_path / "work" / attempt,
    )

    def context(classes: list[str]) -> dict[str, Any]:
        return {**here.model_dump(mode="json"), portable.JOB: {portable.ABSENT_SECTION: classes}}

    def publish(classes: list[str], value: object) -> None:
        store.publish(key.digest(), key_record(key), context(classes), {portable.OUTPUTS: {"v": value}}, None, None)

    publish(["environment"], wire_form(_absent("environment", "awaiting-review")))
    assert store.lookup(key.digest(), context([]), SimpleNamespace()) is None
    publish([], 1)
    served = store.lookup(key.digest(), context([]), SimpleNamespace())
    assert served is not None
    assert served.outputs[portable.OUTPUTS] == {"v": 1}
