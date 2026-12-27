"""`audio.voice_features` licenses: praat is GPL and opensmile non-commercial, both visible in the plan."""

import itertools
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.describe import describe
from senselab.reference._catalog import task_entry
from senselab.reference._site import task_page
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.licenses import (
    LicensePolicy,
    LicenseRefused,
    derive_flags,
)
from senselab_core.runtime.profiles import ExecutionProfile

import senselab as sl

RESEARCH = "LicenseRef-audEERING-Research"
TASK = "audio.voice_features"


def _backend(name: str) -> dict[str, Any]:
    (found,) = [b for b in describe(TASK)["backends"] if b["name"] == name]
    backend: dict[str, Any] = found
    return backend


def _dataset(tmp_path: Path) -> Any:  # noqa: ANN401 - a layout dataset
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    return sl.Dataset.layout(tmp_path / "bids")


def _opensmile_profile() -> ExecutionProfile:
    return ExecutionProfile.load().model_copy(update={"stack_preferences": {TASK: ("opensmile",)}})


@pytest.mark.logic
def test_the_research_license_is_a_non_commercial_id_that_asks_attribution() -> None:
    """`LicenseRef-audEERING-Research` is in the SPDX table with commercial use refused."""
    flags = derive_flags(RESEARCH)
    assert (flags.commercial_use, flags.copyleft, flags.attribution) == ("no", "none", True)


@pytest.mark.logic
def test_the_opensmile_backend_license_is_non_commercial_and_praats_is_strong_copyleft() -> None:
    """The env licenses derived from the locks: opensmile forbids commercial use, praat's parselmouth is GPL."""
    opensmile, praat = _backend("opensmile")["license"], _backend("praat")["license"]
    assert opensmile["commercial_use"] == "no" and RESEARCH in opensmile["expression"]
    assert praat["commercial_use"] == "yes" and praat["copyleft"] == "strong"
    assert RESEARCH not in praat["expression"] and "GPL-3.0-or-later" in praat["expression"]


def _rows(page: str, column: str) -> dict[str, dict[str, str]]:
    """Return the rows of the page's one table that has `column`, each by its header, by their first cell."""
    lines = page.splitlines()
    (at,) = [i for i, line in enumerate(lines) if f"| {column} |" in line]
    header, *rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in itertools.takewhile(lambda line: line.startswith("|"), lines[at:])
    ]
    return {row[0].strip("`"): dict(zip(header, row, strict=True)) for row in rows[1:]}


@pytest.mark.logic
def test_the_task_reference_shows_each_backends_commercial_use_and_copyleft() -> None:
    """Anyone choosing a backend sees from the reference page that opensmile is not for commercial use."""
    page = task_page(task_entry(TASK))
    use, detail = _rows(page, "Code: commercial use"), _rows(page, "Copyleft")
    assert (use["opensmile"]["Code: commercial use"], use["praat"]["Code: commercial use"]) == ("no", "yes")
    assert RESEARCH in str(detail["opensmile"]) and detail["praat"]["Copyleft"] == "strong"


@pytest.mark.logic
def test_praat_is_the_default_backend() -> None:
    """With no stack preference the first declared backend serves the task, and it is `praat`."""
    assert [b["name"] for b in describe(TASK)["backends"]][0] == "praat"


@pytest.mark.logic
def test_a_policy_refusing_the_research_license_refuses_opensmile_before_it_runs_and_not_praat(tmp_path: Path) -> None:
    """A run that cannot use non-commercial software plans praat and is refused opensmile before anything runs."""
    refusing = RunConfig(licenses=LicensePolicy(refuse=frozenset({RESEARCH})))
    dataset = _dataset(tmp_path)
    assert sl.plan(sl.audio.VoiceFeatures(), dataset, config=refusing) is not None
    with pytest.warns(UserWarning, match=RESEARCH):
        planned = sl.plan(sl.audio.VoiceFeatures(), dataset, execution=_opensmile_profile(), config=refusing)
    with pytest.raises(LicenseRefused, match=RESEARCH):
        planned.refuse_unlicensed()


@pytest.mark.logic
def test_choosing_opensmile_records_the_non_commercial_license_in_the_plan(tmp_path: Path) -> None:
    """The plan's license set of the node holds the backend's env record with commercial use `no`."""
    accepting = RunConfig(licenses=LicensePolicy(accept=frozenset({"opensmile"})))
    placed = sl.plan(sl.audio.VoiceFeatures(), _dataset(tmp_path), execution=_opensmile_profile(), config=accepting)
    (node_set,) = placed.placement.licenses.values()
    env = {k: v for k, v in node_set.records.items() if k.startswith("env of backend")}
    (record,) = env.values()
    assert record is not None and record.commercial_use == "no" and RESEARCH in record.expression
