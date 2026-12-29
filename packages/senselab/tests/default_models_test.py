"""What a user is told of the model a tool takes when none is named."""

import re
from pathlib import Path

import pytest
from senselab._api.default_models import NOT_COMPARED, RULE, default_model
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


@pytest.mark.contract
@pytest.mark.parametrize(
    ("task", "exceptions"),
    [
        ("audio.speech_to_text", ()),
        ("audio.diarize", ("sign-up",)),
        ("audio.scene_quality", ("sign-up", "`pyannote/brouhaha`")),
        ("audio.turn_taking", ("60k_epoch4",)),
        ("text.pii_spans", ("GPU",)),
        ("video.facial_affect", ("`py-feat/face_multitask_v2` and `py-feat/retinaface_r34`",)),
    ],
)
def test_a_default_that_many_people_cannot_use_says_so(task: str, exceptions: tuple[str, ...]) -> None:
    """The records say it: the sign-up, the terms of all that is loaded, and the devices."""
    found = default_model(task, REGISTRY.backends(task), packaged().catalogue)
    assert found is not None and len(found.exceptions) == len(exceptions)
    assert all(said in text for said, text in zip(exceptions, found.exceptions, strict=True))
    assert ("exception" in found.text) == bool(exceptions)


@pytest.mark.contract
def test_a_more_accurate_model_is_named_with_its_numbers_and_source() -> None:
    """Without one, the text says that nothing was compared."""
    assert NOT_COMPARED in sl.describe("audio.diarize")["default_model_why"]
    said = sl.describe("video.localize_events")["default_model_why"]
    assert "Muse-Glimmer" in said and "against 19" in said and "(https://github.com/" in said


@pytest.mark.contract
def test_no_page_calls_a_default_the_best_or_recommended() -> None:
    """Only the shared sentence has the word, to say that it is not so."""
    pages = [_render.models_page(), _concepts(), *(_site.task_page(entry) for entry in catalogue()["tasks"])]
    for sentence in re.split(r"(?<=[.:|])\s", " ".join(pages).replace(RULE, "")):
        assert not re.search(r"\bdefault\b.*\b(best|recommended)\b|\b(best|recommended)\b.*\bdefault\b", sentence)


def _concepts() -> str:
    root = next(p for p in Path(__file__).resolve().parents if (p / "docs_site").is_dir())
    return (root / "docs_site" / "concepts.md").read_text("utf-8")
