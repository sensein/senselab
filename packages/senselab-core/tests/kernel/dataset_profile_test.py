"""`DatasetProfile` (`dataset-profile@1.0`): its sections, what each refuses, and the slices a task may declare."""

from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.dataset_profile import SECTIONS, DatasetProfile, SeriesLayout
from senselab_core.kernel.declare import TaskParams, TaskSpec

pytestmark = pytest.mark.logic

CHANNEL = {"name": "x", "type": "accel", "units": "g"}
WHOLE: dict[str, Any] = {
    "format": "dataset-profile@1.0",
    "name": "toy-cohort",
    "entities": {"participant": {"source": "sub", "level": 0}, "visit": {"source": "ses", "level": 1}},
    "sidecar": {"age": "participant.age_years"},
    "views": {
        "audio": {"suffix": "audio", "kind": "Audio"},
        "motion": {
            "suffix": "motion",
            "kind": "RegularSeries",
            "layout": {"time_column": None, "columns": {"ax": CHANNEL}, "rate": 50.0, "clock_id": "device"},
        },
    },
    "fitted": {"onset": 0.25, "peak": None, "peaks": {"speech": {"band_hz": 300.0, "refractory_s": None}}},
    "artifacts": {"peaks": {"uri": "profiles/peaks.json", "sha256": "ab" * 32}},
}


def test_a_whole_profile_reads_and_slices_its_sections() -> None:
    """Every section is read, and `sections()` gives exactly the sections a slice may name, as JSON."""
    profile = DatasetProfile.model_validate(WHOLE)
    assert profile.fitted["peak"] is None and profile.entities["visit"].level == 1
    assert set(profile.sections()) == set(SECTIONS) == {"entities", "sidecar", "views", "fitted", "artifacts"}
    assert profile.sections()["fitted"] == WHOLE["fitted"]
    assert profile.fitted["peaks"]["speech"]["refractory_s"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"lexicons": {"words": ["a"]}},
        {"cohort": {"age": [18, 90]}},
        {"fitted": {"onset": "0.25"}},
        {"fitted": {"onset": float("nan")}},
        {"fitted": {"on set": 0.25}},
        {"fitted": {"peaks": {"speech": "300"}}},
        {"fitted": {"peaks": {"speech": True}}},
        {"fitted": {"peaks": {"sp eech": 1.0}}},
        {"entities": {"participant": {"source": "sub", "level": -1}}},
        {"artifacts": {"peaks": {"uri": "p.json", "sha256": "xyz"}}},
        {"format": "dataset-profile@2.0"},
    ],
    ids=[
        "lexicons",
        "cohort",
        "text-value",
        "nan",
        "key-not-a-slice-part",
        "nested-text",
        "nested-bool",
        "nested-key",
        "negative-level",
        "digest",
        "major",
    ],
)
def test_a_bad_profile_is_refused(change: dict[str, Any]) -> None:
    """A section 1.0 does not hold, a fitted value that is not a finite number or None, and a bad key are refused."""
    with pytest.raises(ValidationError):
        DatasetProfile.model_validate({**WHOLE, **change})


def test_a_layout_states_its_time() -> None:
    """A series layout has a time column, a rate, or both; with neither, its samples have no time."""
    assert SeriesLayout(time_column="t", time_unit="s", columns={"ax": CHANNEL}, clock_id="device").rate is None
    with pytest.raises(ValidationError, match="time_column or rate"):
        SeriesLayout(columns={"ax": CHANNEL}, clock_id="device")


class PeakParams(TaskParams):
    """A param naming a fitted peak profile."""

    profile: str = "speech"


def _reads(*slices: str) -> TaskSpec:
    return TaskSpec(
        name="toy.reads", version="1", kind="transform", inputs={}, outputs={}, params=PeakParams, profile_slices=slices
    )


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("dataset.lexicons.words", "dataset profile section"),
        ("dataset.name", "dataset profile section"),
        ("dataset.format", "dataset profile section"),
        ("dataset.artifacts.peaks.uri", "artifact"),
        ("dataset.artifacts", "artifact"),
        ("dataset.fitted.peaks.{band}", "param"),
    ],
)
def test_a_task_declares_only_a_profile_section(name: str, why: str) -> None:
    """A `dataset.` slice names a section, an artifact slice one whole artifact, and a placeholder one of its params."""
    with pytest.raises(ValidationError, match=why):
        _reads(name)


def test_a_slice_placeholder_is_filled_from_the_params() -> None:
    """`{param}` takes the node's value of the param; a value that is not one key of a path is refused."""
    spec = _reads("dataset.fitted.peaks.{profile}", "run.aggregator")
    assert spec.resolved_slices({"profile": "cough"}) == ("dataset.fitted.peaks.cough", "run.aggregator")
    for bad in ("a b", "a.b", 3):
        with pytest.raises(ValueError, match="profile"):
            spec.resolved_slices({"profile": bad})


def test_a_time_column_states_its_unit() -> None:
    """A time column carries its unit, a unit needs a time column, and only the known units are accepted."""
    timed = {"time_column": "t", "columns": {"ax": CHANNEL}, "clock_id": "device"}
    for unit in ("s", "ms", "us", "ns"):
        assert SeriesLayout(**timed, time_unit=unit).time_unit == unit
    with pytest.raises(ValidationError, match="time_unit"):
        SeriesLayout(**timed)
    with pytest.raises(ValidationError, match="time_unit"):
        SeriesLayout(columns={"ax": CHANNEL}, rate=50.0, clock_id="device", time_unit="s")
    with pytest.raises(ValidationError):
        SeriesLayout(**timed, time_unit="min")
