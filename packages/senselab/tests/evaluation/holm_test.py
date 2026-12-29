"""`holm`: a known family, what an undefined p-value does to the others, and what is refused."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from senselab.evaluation import holm

pytestmark = pytest.mark.logic

NAMED = st.dictionaries(st.text(min_size=1), st.none() | st.floats(0, 1), min_size=1, max_size=12)


def test_a_known_family() -> None:
    """#645's example: the smallest is multiplied by 4, the next by 3, and none falls below the one before it."""
    found = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert dict(found.p_values) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
    assert list(found.p_values) == ["a", "b", "c", "d"] and (found.family, found.undefined) == (4, 0)
    assert holm({"x": 0.9, "y": 0.5}).p_values == {"x": 1.0, "y": 1.0}


@given(NAMED)
def test_an_undefined_p_value_counts_as_the_largest(named: dict[str, float | None]) -> None:
    """It stays undefined, and the others are what they are with a 1 in its place: never smaller than without it."""
    found = holm(named)
    filled = holm({name: 1.0 if p is None else p for name, p in named.items()}).p_values
    alone = {name: p for name, p in named.items() if p is not None}
    without = holm(alone).p_values if alone else {}
    assert (found.family, found.undefined) == (len(named), len(named) - len(alone))
    for name, p in named.items():
        adjusted = found.p_values[name]
        if p is None:
            assert adjusted is None
            continue
        assert adjusted == filled[name]
        assert p <= adjusted <= 1  # type: ignore[operator]
        assert without[name] <= adjusted  # type: ignore[operator]


def test_nan_is_undefined_and_the_text_says_how_many() -> None:
    """The print has both p-values, the family and the undefined ones, and no verdict; the JSON has no NaN."""
    found = holm({"a": 0.01, "b": float("nan"), "c": None})
    assert found.p_values["a"] == pytest.approx(0.03) and found.undefined == 2
    text = str(found)
    assert text.splitlines()[0] == "Holm: 3 p-values, 2 of them undefined and counted as the largest"
    assert "reject" not in text and "significant" not in text
    assert json.loads(json.dumps(found.to_dict(), allow_nan=False))["p_values"]["b"] is None


@pytest.mark.parametrize("bad", [{}, {"a": 1.2}, {"a": -0.1}, {"a": float("inf")}])
def test_what_is_no_p_value_is_refused(bad: dict[str, float]) -> None:
    """A family needs a p-value, and each is from 0 to 1."""
    with pytest.raises(ValueError, match="p-value"):
        holm(bad)
