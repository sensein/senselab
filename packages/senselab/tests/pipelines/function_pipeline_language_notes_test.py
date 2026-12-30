"""A call of a pipeline says how each of its steps came to its language, named by step."""

import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from senselab._api import languages
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import warm
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

import senselab as sl


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001
    """Every env is the running interpreter, as the fake stack opens them; nothing is built."""
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture(autouse=True)
def said_cleared() -> Iterator[None]:
    """Let each test hear the language lines again."""
    languages._SAID.clear()
    languages._SAID_STEPS.clear()
    yield


@pytest.fixture(autouse=True)
def own_store(tmp_path: Path) -> Iterator[None]:
    """Run the packaged tools in this interpreter, on the CPU, in a store of their own."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            registry.add_backend(backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
            yield
    finally:
        warm.close_default_sessions()
        use_packaged(previous)


def _spoken(text: str, language: str | None = None) -> Transcript:
    return Transcript(segments=(TranscriptNode(text=text),), language=language)


@sl.pipeline
def scored(
    first_reference: Transcript,
    first_hypothesis: Transcript,
    reference: Transcript,
    hypothesis: Transcript,
) -> Any:  # noqa: ANN401
    """Two scorings: one step named, one named by its tool."""
    first = sl.metrics.Wer().named("first")(reference=first_reference, hypothesis=first_hypothesis)
    return {
        "first_metric": first.metric,
        "metric": sl.metrics.Wer()(reference=reference, hypothesis=hypothesis).metric,
    }


@sl.pipeline
def inner_scored(reference: Transcript, hypothesis: Transcript) -> Any:  # noqa: ANN401
    """One scoring, inside another pipeline."""
    return {"metric": sl.metrics.Wer().named("inner_wer")(reference=reference, hypothesis=hypothesis).metric}


@sl.pipeline
def outer_scored(
    first_reference: Transcript,
    first_hypothesis: Transcript,
    reference: Transcript,
    hypothesis: Transcript,
) -> Any:  # noqa: ANN401
    """A scoring of its own, and one inside `inner_scored`."""
    first = sl.metrics.Wer().named("first")(reference=first_reference, hypothesis=first_hypothesis)
    return {
        "first_metric": first.metric,
        "metric": inner_scored(reference=reference, hypothesis=hypothesis).metric,
    }


def _given() -> tuple[Transcript, Transcript, Transcript, Transcript]:
    return _spoken("one two"), _spoken("one two"), _spoken("one two"), _spoken("one three")


@pytest.mark.logic
def test_a_call_has_the_language_notes_of_every_step() -> None:
    """Each step that has a note is named, named or not, with its task and its note."""
    result = scored(*_given())
    assert [
        (note.step, note.task, [(n.language_from, n.languages) for n in note.notes]) for note in result.language_notes
    ] == [
        ("first", "metrics.wer", [("assumed", ("en",))]),
        ("wer", "metrics.wer", [("assumed", ("en",))]),
    ]
    assert result.language_notes[0].record == "call" and result.language_notes[0].element == (0,)


@pytest.mark.logic
def test_a_step_served_from_the_store_still_says_its_language() -> None:
    """A second call, served from the store, gives the same language notes as the first."""
    first, second = scored(*_given()), scored(*_given())
    assert second.language_notes == first.language_notes and len(second.language_notes) == 2
    assert all(origin.reused is not None for origin in second.origins.values())


@pytest.mark.logic
def test_a_nested_pipeline_names_its_steps_as_the_reply_notes_do() -> None:
    """A step inside a pipeline inside a pipeline is named by its flattened path."""
    result = outer_scored(*_given())
    assert [(note.step, note.task) for note in result.language_notes] == [
        ("first", "metrics.wer"),
        ("inner_scored__inner_wer", "metrics.wer"),
    ]


@pytest.mark.logic
def test_a_pipeline_with_no_language_step_has_no_language_notes() -> None:
    """Steps whose language is named, or that work in no language, add nothing."""
    named = tuple(_spoken("one two", language="en") for _ in range(4))
    assert scored(*named).language_notes == ()


@pytest.mark.logic
def test_a_tool_call_still_gives_its_own_language_note() -> None:
    """A single tool's call gives the same note as before, named as its reply notes name its step."""
    result = sl.metrics.Wer()(reference=_spoken("one two"), hypothesis=_spoken("one two"))
    assert [(note.step, note.task) for note in result.language_notes] == [("call", "metrics.wer")]
    assert result.language_notes[0].notes == result.language


@pytest.mark.logic
def test_a_call_prints_the_language_of_each_step(caplog: pytest.LogCaptureFixture) -> None:
    """The printed lines name each step, as a tool's call names its task."""
    scored(*_given())
    said = [record.getMessage() for record in caplog.records if "English was assumed" in record.getMessage()]
    assert len(said) == 2
    assert "step 'first' of metrics.wer" in said[0] and "step 'wer' of metrics.wer" in said[1]
