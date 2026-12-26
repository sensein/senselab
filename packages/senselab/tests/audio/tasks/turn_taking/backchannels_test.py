"""`audio.backchannels`: short interpausal units inside another speaker's turn."""

from typing import Any

import pytest
import turn_taking_fixture as fx
from senselab.audio.tasks.turn_taking import backchannels
from senselab_core.kernel.declare import REGISTRY, InputsAgree
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

TURNS = fx.intervals(("a", 0.0, 5.0), ("b", 5.0, 9.0))


def _found(*ipus: fx.Row, **params: Any) -> list[fx.Row]:  # noqa: ANN401
    out = fx.run(backchannels, {"ipus": fx.intervals(*ipus), "turns": TURNS}, params)["backchannels"]
    assert out.clock_id == fx.CLOCK
    return fx.rows(out)


@pytest.mark.logic
def test_a_short_unit_whose_middle_is_in_the_other_speaker_s_turn_is_a_backchannel() -> None:
    """A unit at the limit counts; one over it, one in the speaker's own turn and one past every turn do not."""
    limit = ("b", 1.0, 2.0)
    assert _found(limit, ("b", 2.0, 3.001), ("a", 3.0, 3.5), ("a", 9.5, 9.8), max_s=1.0) == [limit]


@pytest.mark.logic
def test_the_middle_decides_at_a_turn_s_edge() -> None:
    """A unit straddling the end of the other's turn is a backchannel while its middle is within the turn."""
    assert _found(("b", 4.6, 5.4), ("b", 4.7, 5.5)) == [("b", 4.6, 5.4)]


@pytest.mark.logic
def test_backchannels_come_in_order_of_start_and_empty_inputs_give_none() -> None:
    """Rows are ordered by start; no unit, or no backchannel, is a result with no row."""
    assert _found(("a", 6.0, 6.3), ("b", 1.0, 1.4)) == [("b", 1.0, 1.4), ("a", 6.0, 6.3)]
    assert _found() == [] and _found(("a", 1.0, 1.4)) == []


@pytest.mark.contract
def test_both_inputs_are_on_one_clock() -> None:
    """The task declares that its times are comparable."""
    assert REGISTRY.spec("audio.backchannels").constraints == (
        InputsAgree(ports=("ipus", "turns"), property="clock_id"),
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in fx.names(
            contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab")), "audio.backchannels"
        )
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
