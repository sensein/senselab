"""What the results of a run keep of the values read from its store: small ones, and the last one of any size."""

import functools
import threading
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.results import KEPT_BYTES, Output, ResultSet, read_results
from senselab_core.runtime.execution.run import Run

import senselab as sl

pytestmark = pytest.mark.logic

COUNT = 5
"""The records of the run."""


@pytest.fixture
def run(tmp_path: Path) -> Run:
    """A run that gave a sound for each record."""
    (tmp_path / "in").mkdir()
    for n in range(COUNT):
        noise = numpy.random.default_rng(n).normal(0, 0.1, (400, 2))
        soundfile.write(tmp_path / "in" / f"{n}.wav", noise, 16_000, subtype="PCM_16")
    with sl.use(store=tmp_path / "store"):
        made = sl.signal.Channels(op="mean").map(sl.Dataset.files(tmp_path / "in")).run
    assert isinstance(made, Run)
    return made


Alive = Callable[[], int]


def _results(run: Run, size: int) -> tuple[ResultSet, list[EntryAddress], Alive]:
    """Return the results of `run` with an array of `size` bytes as each value, the reads, and how many arrays live."""
    reads: list[EntryAddress] = []
    given: list[weakref.ref[numpy.ndarray]] = []

    def read(entry: EntryAddress, _: str) -> Mapping[str, object]:
        array = numpy.zeros((1, size // 4), dtype=numpy.float32)
        form: Any = wire_form(Audio.from_array(array, 16_000))
        form["groups"]["audio"]["data"] = array  # as a file gives it: one the value cannot share
        reads.append(entry)
        given.append(weakref.ref(form["groups"]["audio"]["data"]))
        return {"channels": form}

    return read_results(run.plan, run.events(), read), reads, lambda: sum(ref() is not None for ref in given)


def test_a_loop_over_large_values_holds_one_at_a_time(run: Run) -> None:
    """The value before is let go once the loop moves on, also in `failures` and `left_out`."""
    results, reads, alive = _results(run, KEPT_BYTES + 1)
    for _record, given in results:
        assert isinstance(given, Output)
        del given
        assert alive() == 1
    assert (results.failures, results.left_out, alive()) == ([], [], 1)
    assert sum(isinstance(given, Output) for _, given in results) == COUNT
    assert len(set(reads)) == COUNT < len(reads)


def test_a_loop_over_an_output_holds_one_value_at_a_time(run: Run) -> None:
    """The decoded sound takes the place of the form it was read from, and is let go when the next one is read."""
    results, reads, forms = _results(run, KEPT_BYTES + 1)
    seen: list[weakref.ref[Any]] = []
    for _name, sound in results.outputs("channels").items():
        assert isinstance(sound, Audio)
        seen.append(weakref.ref(sound))
        del sound
        assert (sum(ref() is not None for ref in seen), forms()) == (1, 0)
    assert len(seen) == len(reads) == COUNT


def test_the_value_read_last_is_not_read_again(run: Run) -> None:
    """The same record asked for several times is one read, whatever its size."""
    results, reads, _ = _results(run, KEPT_BYTES + 1)
    first, second = results[0][1], results[0][1]
    assert isinstance(first, Output) and isinstance(second, Output)
    assert first.outputs["channels"] is second.outputs["channels"] and len(reads) == 1


def test_small_values_are_read_once(run: Run) -> None:
    """All of them together are within what is kept."""
    results, reads, alive = _results(run, 100)
    assert len(list(results)) == len(list(results)) == COUNT
    assert results.failures == [] and len(results.outputs("channels")) == COUNT
    assert len(reads) == COUNT == alive()


def test_what_is_kept_has_a_limit_for_all_values_together(run: Run) -> None:
    """Values that are each within the limit do not add up past it, but for the one read last."""
    results, _, alive = _results(run, KEPT_BYTES // 2 - 1000)
    for _record, _given in results:
        del _given
    assert alive() == 3  # noqa: PLR2004 - two within the limit, and the last


def _large() -> Output:
    return Output({"v": numpy.zeros(KEPT_BYTES + 1, dtype=numpy.uint8)})


def test_two_threads_that_read_one_value_count_it_once() -> None:
    """Both are inside the read at the same time; later loops hold one value and end."""
    both, reads = threading.Barrier(2, timeout=60), []

    def read() -> Output:
        reads.append(1)
        if len(reads) <= 2:  # noqa: PLR2004 - the two threads' reads
            both.wait()
        return _large()

    results = ResultSet([(Record(id="a"), read), (Record(id="b"), _large)])
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda _: results[0][1], range(2))
    one_value = first is second
    del first, second
    for _ in range(2):
        assert [record.id for record, _given in results] == ["a", "b"]
    assert one_value


def test_a_value_that_is_still_held_elsewhere_is_given_again() -> None:
    """It is the same object after it was let go here, so an item equals itself and is in memory once."""
    results = ResultSet([(Record(id=n), functools.partial(_large)) for n in "ab"])
    item = results[0]
    assert isinstance(results[1][1], Output)
    assert results[0][1] is item[1] and results[0] == item
