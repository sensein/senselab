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
    "fitted": {"onset": 0.25, "peak": None},
    "artifacts": {"peaks": {"uri": "profiles/peaks.json", "sha256": "ab" * 32}},
}


def test_a_whole_profile_reads_and_slices_its_sections() -> None:
    """Every section is read, and `sections()` gives exactly the sections a slice may name, as JSON."""
    profile = DatasetProfile.model_validate(WHOLE)
    assert profile.fitted["peak"] is None and profile.entities["visit"].level == 1
    assert set(profile.sections()) == set(SECTIONS) == {"entities", "sidecar", "views", "fitted", "artifacts"}
    assert profile.sections()["fitted"] == {"onset": 0.25, "peak": None}


@pytest.mark.parametrize(
    "change",
    [
        {"lexicons": {"words": ["a"]}},
        {"cohort": {"age": [18, 90]}},
        {"fitted": {"onset": "0.25"}},
        {"fitted": {"onset": float("nan")}},
        {"fitted": {"on set": 0.25}},
        {"entities": {"participant": {"source": "sub", "level": -1}}},
        {"artifacts": {"peaks": {"uri": "p.json", "sha256": "xyz"}}},
        {"format": "dataset-profile@2.0"},
    ],
    ids=["lexicons", "cohort", "text-value", "nan", "key-not-a-slice-part", "negative-level", "digest", "major"],
)
def test_a_bad_profile_is_refused(change: dict[str, Any]) -> None:
    """A section 1.0 does not hold, a fitted value that is not a finite number or None, and a bad key are refused."""
    with pytest.raises(ValidationError):
        DatasetProfile.model_validate({**WHOLE, **change})


def test_a_layout_states_its_time() -> None:
    """A series layout has a time column, a rate, or both; with neither, its samples have no time."""
    assert SeriesLayout(time_column="t", columns={"ax": CHANNEL}, clock_id="device").rate is None
    with pytest.raises(ValidationError, match="time_column or rate"):
        SeriesLayout(columns={"ax": CHANNEL}, clock_id="device")


@pytest.mark.parametrize("name", ["dataset.lexicons.words", "dataset.name", "dataset.format"])
def test_a_task_declares_only_a_profile_section(name: str) -> None:
    """A `dataset.` slice names one of the sections; the name, the format and any other key are refused."""
    with pytest.raises(ValidationError, match="dataset profile section"):
        TaskSpec(
            name="toy.reads",
            version="1",
            kind="transform",
            inputs={},
            outputs={},
            params=TaskParams,
            profile_slices=(name,),
        )
