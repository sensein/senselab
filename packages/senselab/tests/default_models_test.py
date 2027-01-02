"""What a user is told of the model a tool takes when none is named."""

import re
from pathlib import Path

import pytest
from senselab._api.default_models import NOT_COMPARED, RULE, DefaultModel, default_model, refused_names
from senselab.reference import _render, _site
from senselab.reference._catalog import catalogue
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import packaged

import senselab as sl

ENTRIES = packaged().catalogue.entries
DEFAULTS = sorted(task for entry in ENTRIES for task in entry.default_for)


@pytest.mark.contract
def test_each_default_says_why_it_is_one() -> None:
    """A default without a reason beside it in the catalogue fails here."""
    assert sorted(task for entry in ENTRIES for task in entry.why_default) == DEFAULTS


@pytest.mark.contract
def test_describe_the_page_and_the_model_reference_give_one_text() -> None:
    """The text has the rule once, and `sl.describe` has none for a tool without a default."""
    table = _render.models_page()
    for entry in catalogue()["tasks"]:
        said = sl.describe(entry["name"])["default_model_why"]
        page = _site.task_page(entry)
        if entry["name"] not in DEFAULTS:
            assert said is None and RULE not in page
            continue
        assert said.count(RULE) == 1 and said in page
        [entry_of] = [e for e in ENTRIES if entry["name"] in e.default_for]
        assert entry_of.why_default[entry["name"]].why in table
    assert RULE in table and RULE in " ".join(_concepts().split())


SIGN_UP, REFUSED, GPU = "sign-up", "until you accept", "NVIDIA GPU"
EXCEPTIONS = {
    "audio.enhance": (REFUSED,),
    "audio.scene_quality": (SIGN_UP, REFUSED),
    "audio.turn_taking": (REFUSED,),
    "audio.vocal_affect": (REFUSED,),
    "text.decide": (GPU,),
    "text.embeddings": (REFUSED,),
    "text.judge_masking": (GPU,),
    "text.pii_spans": (GPU,),
    "video.face_embeddings": (REFUSED,),
    "video.facial_affect": (REFUSED,),
    "video.localize_events": (GPU,),
    "video.track_people": (SIGN_UP, REFUSED, GPU),
}
"""The defaults that many people cannot use, and why; a change of this list is a decision of its own."""


def _found(task: str) -> DefaultModel:
    found = default_model(task, REGISTRY.backends(task), packaged().catalogue)
    assert found is not None
    return found


@pytest.mark.contract
def test_the_defaults_that_many_people_cannot_use_are_these_and_say_so() -> None:
    """The records say it: the sign-up, the terms of all that is loaded, and the devices."""
    said = {task: _found(task).exceptions for task in DEFAULTS}
    assert sorted(task for task, exceptions in said.items() if exceptions) == sorted(EXCEPTIONS)
    for task, expected in EXCEPTIONS.items():
        assert len(said[task]) == len(expected)
        assert all(mark in text for mark, text in zip(expected, said[task], strict=True))
        assert "exception" in _found(task).text


@pytest.mark.contract
@pytest.mark.parametrize("task", sorted(EXCEPTIONS))
def test_an_exception_names_a_model_without_the_obstacle_or_says_there_is_none(task: str) -> None:
    """Such a model has no sign-up, is not refused, and, where the default needs a GPU, runs without one."""
    found, backends = _found(task), {b.name: b for b in REGISTRY.backends(task)}
    others = []
    for e in ENTRIES:
        serving = [backends[n] for n in e.backends if n in backends]
        if task not in e.tasks or e.id == found.entry.id or not serving or e.license.gated:
            continue
        if refused_names(serving[:1], [e], packaged().catalogue):
            continue
        if not found.needs_gpu or any("cpu" in b.devices for b in serving):
            others.append(e.id)
    if others:
        assert any(f"`{other}`" in found.said.why for other in others)
    else:
        assert "no other model" in found.said.why.lower()


@pytest.mark.contract
@pytest.mark.parametrize("task", DEFAULTS)
def test_a_reason_states_the_terms_and_the_sign_up_of_its_own_record(task: str) -> None:
    """`no sign-up` is said of a model with none, and of no other."""
    found = _found(task)
    assert re.search(r"license|Apache|MIT|BSD|CC-BY|OpenRAIL|terms", found.said.why)
    assert ("no sign-up" in found.said.why) != found.entry.license.gated


@pytest.mark.contract
def test_a_more_accurate_model_is_named_with_its_numbers_and_source() -> None:
    """Without one, the text says that nothing was compared."""
    assert NOT_COMPARED in sl.describe("audio.diarize")["default_model_why"]
    said = sl.describe("video.localize_events")["default_model_why"]
    assert "Muse-Glimmer" in said and "against 19" in said and "(https://github.com/" in said


@pytest.mark.contract
def test_no_page_calls_a_default_the_best_or_recommended() -> None:
    """Only the shared sentence has the word, to say that it is not so."""
    said = " ".join(page.markdown for page in _site.pages(_root())) + _concepts()
    for sentence in re.split(r"(?<=[.:|])\s", " ".join(said.split()).replace(RULE, "")):
        assert not re.search(r"\bdefault\b.*\b(best|recommended)\b|\b(best|recommended)\b.*\bdefault\b", sentence, re.I)


def _root() -> Path:
    return next(p for p in Path(__file__).resolve().parents if (p / "docs_site").is_dir())


def _concepts() -> str:
    return (_root() / "docs_site" / "concepts.md").read_text("utf-8")
