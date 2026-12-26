"""The text table, the list under it and the data frames that every result of `senselab.evaluation` is shown by."""

import json
import math
import sys
from types import MappingProxyType

import numpy
import pytest
from senselab.evaluation._codes import codes, group_codes
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab_core.runtime.execution.results import MissingExtra

pytestmark = pytest.mark.logic


def test_names_are_flush_left_and_numbers_flush_right() -> None:
    """The first `names` columns are names; no line ends in space."""
    rows = [["whisper", "mine", "0.5", "-"], ["a", "b", "12.25", "3"]]
    want = "first    second  value  n\nwhisper  mine      0.5  -\na        b       12.25  3"
    assert text_table(["first", "second", "value", "n"], rows, names=2) == want


def test_a_list_has_its_title_and_none_without_lines() -> None:
    """A long line is wrapped under its bullet."""
    assert bullets("Notes", ["one", "x " * 70]) == "Notes\n- one\n- " + "x " * 58 + "x\n  " + "x " * 10 + "x"
    assert bullets("Notes", []) == ""
    path = "a-" * 40
    assert bullets("Notes", [f"{path} {path}"]) == f"Notes\n- {path}\n  {path}"
    assert bullets("Notes", ["x" * 200]) == "Notes\n- " + "x" * 200


def test_plain_values_are_valid_json() -> None:
    """Nested lists, numpy values and numbers JSON does not have all become JSON values."""
    value = MappingProxyType(
        {"a": [math.nan, (numpy.float64("nan"), math.inf)], "b": numpy.array([[1, 2]]), "c": numpy.bool_(True)}
    )
    found = plain({"held": value, "n": numpy.int64(3), "t": "x", "none": None})
    assert json.loads(json.dumps(found, allow_nan=False)) == found
    assert found == {"held": {"a": [None, [None, None]], "b": [[1, 2]], "c": True}, "n": 3, "t": "x", "none": None}


def test_groups_are_numbered_by_first_appearance() -> None:
    """The numbers do not depend on how the ids sort."""
    found, count = group_codes(["q", "p", "q", "r"])
    assert (found.tolist(), count) == ([0, 1, 0, 2], 3)
    assert codes(["b", "a", "b"], ("a", "b")).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="^2 of 3 names are not in the vocabulary$"):
        codes(["SECRET", "a", "SECRET"], ("a", "b"))


def test_a_frame_needs_a_known_name_and_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown table and a missing pandas are typed refusals."""
    assert data_frame("one", {"one": (["a"], [{"a": 1}])}).to_dict("list") == {"a": [1]}
    with pytest.raises(ValueError, match="no table 'two'; the tables are one"):
        data_frame("two", {"one": (["a"], [])})
    assert list(data_frame("one", {"one": (["a", "b"], [])}).columns) == ["a", "b"]
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(MissingExtra, match="pandas"):
        data_frame("one", {"one": (["a"], [])})
