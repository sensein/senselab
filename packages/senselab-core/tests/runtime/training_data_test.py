"""What is known of the data a model was trained on: its form, its words, and the one line a plan says."""

from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.licenses import license_class, license_record
from senselab_core.runtime.training_data import TrainingData, terms_text, training_line, training_text, training_word

pytestmark = pytest.mark.logic

READ = {"source": "https://example.org/card", "verified": {"date": "2027-01-02", "how": "read"}}
LIMITED = [{"name": "Talks", "terms": "research only", "link": "https://example.org/terms"}]
RESTRICTED = {"known": "restricted", "datasets": ["Talks", "Books"], "restricted": LIMITED, **READ}
OPEN = {"known": "open", "datasets": ["Books"], **READ}
PARTLY = {"known": "partly", "datasets": ["Books"], "note": "The rest has no name.", **READ}
UNKNOWN = {"known": "unknown", **READ}


def _found(fields: dict[str, Any]) -> TrainingData:
    return TrainingData.model_validate(fields)


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        (OPEN, "open: Books"),
        (RESTRICTED, "restricted: Talks (research only, https://example.org/terms)"),
        (PARTLY, "partly known: Books. The rest has no name."),
        (UNKNOWN, "unknown"),
    ],
)
def test_each_of_the_four_kinds_has_its_words(fields: dict[str, Any], said: str) -> None:
    """The word comes first, then the data sets it rests on, with the terms of the restricted ones."""
    assert training_text(_found(fields)) == said and said.startswith(training_word(_found(fields)))


def test_a_model_without_an_entry_is_unknown() -> None:
    """It is written out, and so is a missing license record."""
    assert training_word(None) == training_text(None) == "unknown"
    assert terms_text(None, None) == "no license record; training data: unknown"
    mit = license_record("MIT", source="s", verified={"date": "2027-01-02", "how": "manual"}, gated=False)
    assert terms_text(mit, _found(OPEN)) == "MIT; training data: open: Books"


@pytest.mark.parametrize(
    "bad",
    [
        {**OPEN, "restricted": LIMITED},
        {**RESTRICTED, "restricted": []},
        {**UNKNOWN, "datasets": ["Books"]},
        {**OPEN, "datasets": []},
        {**PARTLY, "note": None},
        {**OPEN, "verified": {"date": "2027-01-02", "how": "from-memory"}},
        {**OPEN, "source": "the card"},
        {**RESTRICTED, "restricted": [{"name": "Talks", "terms": "research only"}]},
        {**OPEN, "known": "fine"},
    ],
)
def test_words_that_contradict_each_other_or_were_not_read_are_refused(bad: dict[str, Any]) -> None:
    """A restricted data set needs a link to its terms, a gap a note, and every entry a source that was read."""
    for good in (OPEN, RESTRICTED, PARTLY, UNKNOWN):
        assert _found(good)
    with pytest.raises(ValidationError):
        _found(bad)


def test_a_plan_has_one_line_that_names_each_model_once_by_kind() -> None:
    """Open data is not told."""
    models: dict[str, dict[str, Any] | None] = {
        "o/a": RESTRICTED,
        "o/b": OPEN,
        "o/c": PARTLY,
        "o/d": None,
        "o/e": RESTRICTED,
    }
    told = [(name, None if fields is None else _found(fields)) for name, fields in models.items()]
    line = training_line([*told, *told])
    assert line.startswith(
        "training data of the models: restricted for o/a, o/e; partly known for o/c; unknown for o/d ("
    )
    assert "\n" not in line and "o/b" not in line
    assert training_line([("o/b", _found(OPEN))]) == training_line([]) == ""


def test_a_catalogue_gives_it_for_a_pinned_model_and_the_license_alone_sets_the_class() -> None:
    """An entry of a user may leave it out; a model the catalogue does not hold has none."""
    entry = {
        "revision": "a" * 40,
        "tasks": [],
        "backends": [],
        "stacks": ["s"],
        "default_for": [],
        "license": {
            "expression": "MIT",
            "source": "card",
            "verified": {"date": "2027-01-02", "how": "hf-card"},
            "gated": False,
        },
    }
    catalogue = Catalogue.model_validate(
        {
            "format": "catalogue@3.0",
            "entries": [{**entry, "id": "o/a", "training_data": RESTRICTED}, {**entry, "id": "o/b"}],
        }
    )

    def resolved(name: str) -> ResolvedModel:
        return ResolvedModel(ref=ModelRef.parse(f"{name}@{'a' * 40}"), identity="a" * 40, license=None)

    assert catalogue.training_data_of(resolved("o/a")) == _found(RESTRICTED)
    assert catalogue.training_data_of(resolved("o/b")) is None and catalogue.training_data_of(resolved("o/c")) is None
    assert [license_class(e.license) for e in catalogue.entries] == [None, None]
