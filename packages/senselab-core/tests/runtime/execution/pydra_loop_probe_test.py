"""The loop requirements L1-L5 on the vendored pydra's `workflow.loop`, run through `GraphRunner` by an external driver.

A round's carried input is a plain value, so its checksum is the content's. A probe pydra satisfies passes; one it
lacks is a strict xfail naming its gap.
"""

from pathlib import Path
from typing import Any

import pytest
from pydra_probe_fixture import Driven, drive
from senselab_core.runtime.execution.runner import SenselabStore
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.absent import Absent
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

TARGET = 3
"""The carried value at which `Step` reports done, reached from 0 in that many rounds."""
ROUND = {"x": int, "done": bool}
"""A round's outputs: the carried value and `until`."""


def _step(x: int, cap: int) -> tuple[int, bool]:
    nxt = min(x + 1, cap)
    return nxt, nxt >= TARGET


def _stall(x: int, cap: int) -> tuple[int, bool]:
    return min(x + 1, cap), False


def _unknown(x: int, cap: int) -> tuple[int, bool | Absent]:
    return x + 1, Absent("no-speech") if x + 1 >= cap else False


Step = python.define(_step, version="1", outputs=ROUND, name="Step")
Stall = python.define(_stall, version="1", outputs=ROUND, name="Stall")
Unknown = python.define(_unknown, version="1", outputs=ROUND, name="Unknown")


def _looped(body: Any, **loop: Any) -> Any:  # noqa: ANN401 - pydra task classes and loop options
    """A workflow of one loop node `lp` over `body`, carrying `x`."""
    looped = workflow.loop(body, until="done", carry={"x": "x"}, **loop)

    def construct(x0: int, cap: int) -> Any:  # noqa: ANN401 - lazy outputs
        lp = workflow.add(looped(x=x0, cap=cap), name="lp")
        return lp.x, lp.rounds, lp.stopped

    return workflow.define(construct, version="1", outputs=["x", "rounds", "stopped"], name="Looped")


def _rounds(driven: Driven) -> list[str]:
    return [j.name for j, _ in driven.ran]


def _records(tmp_path: Path) -> SenselabStore:
    return SenselabStore(tmp_path / "records")


def test_loop_stops_on_until(tmp_path: Path) -> None:
    """L1: the loop stops at the first round whose `until` is true."""
    driven = drive(_looped(Step)(x0=0, cap=10), _records(tmp_path))
    [closed] = driven.loops
    assert (closed.stopped, closed.rounds) == ("until", TARGET)
    assert _rounds(driven) == ["r0", "r1", "r2"]


def test_loop_stops_on_absent_until(tmp_path: Path) -> None:
    """L1: the loop stops at the first round whose `until` is `Absent`."""
    driven = drive(_looped(Unknown)(x0=0, cap=2), _records(tmp_path))
    [closed] = driven.loops
    assert (closed.stopped, closed.rounds) == ("absent", 2)


def test_loop_max_rounds_reports_max_rounds(tmp_path: Path) -> None:
    """L2: `max_rounds` stops a loop that is never done and names the reason."""
    driven = drive(_looped(Stall, max_rounds=2)(x0=0, cap=10), _records(tmp_path))
    [closed] = driven.loops
    assert (closed.stopped, closed.rounds) == ("max-rounds", 2)


def test_loop_cycle_stop_reports_cycle(tmp_path: Path) -> None:
    """L3: a round whose carried input repeats an earlier round's stops the loop as a cycle.

    From 0 under a cap of 2, rounds r0-r2 read 0, 1 and 2, and r3 reads 2 again.
    """
    driven = drive(_looped(Stall)(x0=0, cap=2), _records(tmp_path))
    [closed] = driven.loops
    assert (closed.stopped, closed.rounds) == ("cycle", 4)
    [r2] = [j for j, _ in driven.ran if j.name == "r2"]
    r3 = [j for j, _ in driven.ran if j.name == "r3"] + [s.job for s in driven.settled if s.job.name == "r3"]
    assert [j.checksum for j in r3] == [r2.checksum]


def test_loop_round_checksums_distinct_when_carry_changes(tmp_path: Path) -> None:
    """L4: rounds whose carried inputs differ have distinct checksums."""
    driven = drive(_looped(Step)(x0=0, cap=10), _records(tmp_path))
    checksums = [j.checksum for j, _ in driven.ran]
    assert len(checksums) == TARGET and len(set(checksums)) == TARGET


def test_resume_replays_loop_rounds_from_store(tmp_path: Path) -> None:
    """L5: a run abandoned after two rounds resumes from the store, serving those rounds and running only the rest."""
    root = tmp_path / "store"
    root.mkdir(mode=0o700)
    first = drive(_looped(Step)(x0=0, cap=10), PortableStore(root, trust="private"), lookup=True, stop_after=2)
    assert _rounds(first) == ["r0", "r1"] and not first.loops
    resumed = drive(_looped(Step)(x0=0, cap=10), PortableStore(root, trust="private"), lookup=True)
    assert [(s.job.name, s.how) for s in resumed.settled] == [("r0", "stored"), ("r1", "stored")]
    assert _rounds(resumed) == ["r2"]
    [closed] = resumed.loops
    assert (closed.stopped, closed.rounds) == ("until", TARGET)
