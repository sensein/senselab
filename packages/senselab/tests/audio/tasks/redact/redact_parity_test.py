"""`audio.redact` against 1.x `plan_redactions` and `apply_redactions` on LibriSpeech utterances."""

import sys
from pathlib import Path
from typing import Any

import numpy
import pytest
import redact_fixture as fx
from senselab.signal.tasks import series
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.golden import check_reference, reference_python, run_golden

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "redact_golden_1x.py"
UTTERANCES = 3
"""How many utterances each parity run compares."""
PADDING_MS = 100
BLEEP_HZ = 1000.0
ONE_X_PYTHON = "REDACT_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULE_1X = "senselab.audio.tasks.redaction"
"""The 1.x module a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""
RATE = 16_000.0
NS = 1_000_000_000


def _floats(hex_text: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hex_text), dtype="<f8").astype(numpy.float32)


def _redact(item: dict[str, Any], **params: Any) -> tuple[numpy.ndarray, Intervals]:  # noqa: ANN401
    """Return what `audio.redact` makes of a golden item: one word per 1.x extent, a span over each word."""
    audio = fx.audio_of(_floats(item["samples"])[None, :], RATE)
    names = [f"w{i}" for i in range(len(item["extents"]))]
    times = [(round(start * NS), round(end * NS)) for _, start, end in item["extents"]]
    transcript = fx.timed_words(audio, [(n, 0.0, 0.0) for n in names], exact_ns=times)
    text = " ".join(names)
    spans = [fx.over(text, n, category) for n, (category, _, _) in zip(names, item["extents"], strict=True)]
    out, masked = fx.redact(audio, transcript, spans, pad_s=PADDING_MS / 1000, **params)
    return fx.samples(out)[0], masked


def compare_plan(item: dict[str, Any], masked: Intervals) -> int:
    """Check `masked` against the 1.x plan of `item` and return how many rows it has.

    A row has the plan's category and, outward to whole samples, its boundaries: no more than one sample step from them.

    Raises:
        AssertionError: another number of rows, a category, or a boundary a sample step from the plan's.
    """
    plan = item["plan"]
    assert masked.label.tolist() == [category for category, _, _ in plan], item["id"]
    step = series.step_ns(RATE)
    duration = len(_floats(item["samples"])) * step
    for (_, start, end), first, last in zip(plan, masked.start_ns.tolist(), masked.end_ns.tolist(), strict=True):
        wanted_start, wanted_end = max(0.0, start * NS), min(float(duration), end * NS)
        assert 0 <= wanted_start - first < step, (item["id"], start, first)
        assert 0 <= last - wanted_end < step, (item["id"], end, last)
    return len(plan)


def _golden(tmp_path: Path) -> dict[str, Any]:
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    return run_golden(
        python, GENERATOR, archive, UTTERANCES, tmp_path / "redact.json", str(PADDING_MS), str(BLEEP_HZ), device="cpu"
    )


@pytest.mark.usecase
def test_member_plan_redactions_parity(tmp_path: Path, record_property: Any) -> None:  # noqa: ANN401
    """The masked intervals are 1.x's padded, merged extents, with its categories, to the sample."""
    golden = _golden(tmp_path)
    rows = []
    for item in golden["items"]:
        _, masked = _redact(item, fill="silence")
        rows.append(compare_plan(item, masked))
    record_property("rows", rows)
    assert min(rows) >= 1 and any(len(i["plan"]) < len(i["extents"]) for i in golden["items"])


@pytest.mark.usecase
def test_member_apply_redactions_parity(tmp_path: Path, record_property: Any) -> None:  # noqa: ANN401
    """The silenced audio is 1.x's, bit for bit; the bleeped audio is 1.x's within the run config's `samples` bound."""
    golden = _golden(tmp_path)
    bound = RunConfigFile.load().thresholds.by_name["samples"]
    worst = 0.0
    for item in golden["items"]:
        original = _floats(item["samples"])
        silent, masked = _redact(item, fill="silence")
        assert numpy.array_equal(silent, _floats(item["silence"])), item["id"]
        beeped, _ = _redact(item, fill="bleep", bleep_hz=BLEEP_HZ)
        want = _floats(item["bleep"])
        difference = float(numpy.abs(beeped - want).max())
        assert difference <= bound.atol, (item["id"], difference)
        worst = max(worst, difference)
        assert not numpy.array_equal(silent, original) and len(masked.start_ns)
    record_property("max_bleep_difference", worst)


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no `senselab.audio.tasks.redaction`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULE_1X)


def _item(plan: list[tuple[str, float, float]], samples: numpy.ndarray) -> dict[str, Any]:
    return {"id": "u", "plan": plan, "samples": samples.astype("<f8").tobytes().hex()}


def _masked(rows: list[tuple[int, int, str]]) -> Intervals:
    return Intervals(
        start_ns=[a for a, _, _ in rows],
        end_ns=[b for _, b, _ in rows],
        label=numpy.array([c for _, _, c in rows], dtype=str),
        clock_id="c",
        time_step_ns=series.step_ns(RATE),
    )


@pytest.mark.logic
def test_the_plan_is_compared_in_count_category_and_both_boundaries() -> None:
    """Rows equal outward to a sample pass; another count, a category or a boundary a sample off fail."""
    samples = numpy.zeros(32_000, dtype=numpy.float32)
    item = _item([("A", 0.1, 0.2), ("B", 0.5, 0.6)], samples)
    step = series.step_ns(RATE)
    good = [(100_000_000 - step // 2, 200_000_000 + step // 2, "A"), (500_000_000 - 1, 600_000_000 + 1, "B")]
    assert compare_plan(item, _masked(good)) == 2
    for bad in (
        good[:1],
        [(good[0][0], good[0][1], "Z"), good[1]],
        [(good[0][0] - step, good[0][1], "A"), good[1]],
        [good[0], (good[1][0], good[1][1] + step, "B")],
        [(100_000_001, good[0][1], "A"), good[1]],
    ):
        with pytest.raises(AssertionError):
            compare_plan(item, _masked(bad))
