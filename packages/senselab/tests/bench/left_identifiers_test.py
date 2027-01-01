"""`benchmarks/left_identifiers.py`: the texts it makes, what counts as noticed, and how an answer is read."""

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("left_identifiers", BENCHMARKS / "left_identifiers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module()


def test_half_of_the_texts_hold_one_identifier_in_equal_numbers_of_each_condition() -> None:
    """Every condition is as frequent among texts with an identifier as among those without, and no twin holds it."""
    rows = bench.texts()
    left, clean = ([r for r in rows if (r["left"] is None) is none] for none in (False, True))
    assert len(left) == len(clean) >= 100
    for part in (left, clean):
        assert len(set(Counter((r["kind"], r["placeholders"], r["position"]) for r in part).values())) == 1
    for one, twin in zip(left, clean, strict=True):
        assert one["pair"] == twin["pair"] and one["left"] in one["text"] and one["left"] not in twin["text"]
        assert len(re.findall(r"\[[A-Z]+\]", one["text"])) == bench.PLACEHOLDERS[one["placeholders"]]
    assert len({r["text"] for r in rows}) == len(rows)


def test_a_quote_counts_when_it_names_the_identifier_and_not_a_placeholder() -> None:
    """A part of a name counts; a placeholder, or something else in the text, does not."""
    row = {"left": "Rosalind Achterberg"}
    assert bench.noticed(row, ["Achterberg"]) and bench.noticed(row, ["Mrs. Rosalind Achterberg"])
    assert not bench.noticed(row, ["[NAME]", "the garden", "a"])
    assert not bench.noticed({"left": None}, ["[NAME]"]) and bench.noticed({"left": None}, ["the garden"])


def test_the_last_list_of_an_answer_is_read_and_a_missing_one_is_told() -> None:
    """Reasoning before the list may hold another; an answer without one is no answer, not an empty list."""
    assert bench.listed('maybe {"left": ["x"]}, no: {"left": ["Lucia", "a {b}"]}') == ["Lucia", "a {b}"]
    assert bench.listed('{"left": []}') == []
    assert bench.listed("nothing is left") is None


def test_a_neutral_word_takes_the_place_of_each_placeholder() -> None:
    """The word fits the kind and starts a sentence with a capital."""
    assert bench.neutral("[NAME] left. I saw [PLACE].") == "Somebody left. I saw somewhere."


def test_a_plain_text_keeps_its_placeholders_and_holds_its_identifier() -> None:
    """Only the words lose their capitals and marks, in the text and in what is looked for."""
    row = bench.plain({"text": "So, Ann Lee, [NAME] was born on 2019-10-14. Yes.", "left": "Ann Lee"})
    assert row == {"text": "so ann lee [NAME] was born on 2019-10-14 yes", "left": "ann lee"}
    assert bench.neutral(row["text"]) == "so ann lee somebody was born on 2019-10-14 yes"
    assert all(r["left"] in r["text"] for r in map(bench.plain, bench.texts()) if r["left"])
