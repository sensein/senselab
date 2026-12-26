"""The text table, the list under it and the data frames that every result of `senselab.evaluation` is shown by."""

import sys

import pytest
from senselab.evaluation._codes import codes, group_codes
from senselab.evaluation._output import bullets, data_frame, text_table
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


def test_groups_are_numbered_by_first_appearance() -> None:
    """The numbers do not depend on how the ids sort."""
    found, count = group_codes(["q", "p", "q", "r"])
    assert (found.tolist(), count) == ([0, 1, 0, 2], 3)
    assert codes(["b", "a", "b"], ("a", "b")).tolist() == [1, 0, 1]


def test_a_frame_needs_a_known_name_and_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown table and a missing pandas are typed refusals."""
    assert data_frame("one", {"one": [{"a": 1}]}).to_dict("list") == {"a": [1]}
    with pytest.raises(ValueError, match="no table 'two'; the tables are one"):
        data_frame("two", {"one": []})
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(MissingExtra, match="pandas"):
        data_frame("one", {"one": []})
