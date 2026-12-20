"""Tests for failure records: a failed step's code-only record under ``<released_metrics_root>/failures``.

Every site is synthetic, under ``tmp_path``. Message text (``subject-X42``, the canary) and absolute paths stand
for what a record must never carry.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from senselab.utils.reproduce import cache, cli, restricted, run, sandbox
from senselab.utils.reproduce.run import StepOutcome
from senselab.utils.reproduce.spec import StepSpec
from tests.utils.reproduce.run_test import World

needs_userns = pytest.mark.skipif(not sandbox.userns_available(), reason="unprivileged user namespaces are unavailable")
KEY = "c0ffee" + "0" * 58
CANARY = "CANARY-7f3a"


@pytest.fixture
def world(tmp_path: Path) -> World:
    """A fresh synthetic site with a release root and the fixture scan hook."""
    return World(tmp_path)


def _record(world: World, key: str = KEY) -> dict[str, Any]:
    path = restricted.failure_path(world.profile(), key)
    assert path is not None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _failed_result(world: World, summary: dict[str, Any]) -> Path:
    out = world.tmp / "results" / KEY
    (out / "logs").mkdir(parents=True)
    (out / cache.SUMMARY).write_text(json.dumps(summary))
    return out


def _step(world: World, **change: Any) -> StepSpec:  # noqa: ANN401
    return StepSpec.model_validate(world.step("prep", "prep", "{root:data}/in/a.txt", **change))


def test_failure_path_is_under_the_release_root_and_needs_a_key(world: World) -> None:
    """``<released_metrics_root>/failures/<key>.json``; None for a malformed key or no release root."""
    profile = world.profile()
    assert profile.released_metrics_root is not None
    assert restricted.failure_path(profile, KEY) == profile.released_metrics_root / "failures" / f"{KEY}.json"
    assert restricted.failure_path(profile, "../x") is None
    world.restricted_fields = False
    assert restricted.failure_path(world.profile(), KEY) is None


def test_write_failure_scans_and_falls_back_to_codes_only(world: World) -> None:
    """A clean record is written whole; a record the hook refuses, or a missing hook, leaves only its codes."""
    profile = world.profile()
    stage = world.tmp / "stage"
    stage.mkdir()
    record = {"codes": ["E_STEP_FAILED"], "exc_class": "ImportError", "frame": "step.py:3"}
    assert restricted.write_failure(profile, KEY, record, stage) is True
    assert _record(world) == record
    path = restricted.failure_path(profile, KEY)
    assert path is not None and oct(path.stat().st_mode & 0o777) == oct(restricted.RELEASE_MODE)
    assert restricted.write_failure(profile, KEY, {**record, "frame": CANARY}, stage) is False
    assert _record(world) == {"codes": ["E_STEP_FAILED"], "scan_failed": True}
    world.hook.unlink()
    assert restricted.write_failure(profile, KEY, record, stage) is False
    assert _record(world) == {"codes": ["E_STEP_FAILED"], "scan_failed": True}
    assert list(stage.iterdir()) == []
    restricted.clear_failure(profile, KEY)
    assert not path.exists()


def test_failure_record_is_code_only(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fields are re-checked against their shapes: no message text and no absolute path reaches the record."""
    monkeypatch.setenv("SLURM_JOB_ID", "31204161")
    summary = {
        "exit": 1,
        "attempt": 2,
        "exc_class": "ImportError: subject-X42 missing",
        "frame": f"{world.tmp}/subject-X42/step.py:3",
        "frame_external": "pandas/io/parquet.py:61",
    }
    out = _failed_result(world, summary)
    outcome = StepOutcome("prep", KEY, "executed", 1, ("E_STEP_FAILED", "subject-X42 at /data"), out)
    record = run.failure_record(_step(world), world.config(), outcome, None, 12.34, summary)
    assert record == {
        "step": "prep",
        "shard": None,
        "key": KEY,
        "restricted": False,
        "attempt": 2,
        "exit": 1,
        "codes": ["E_STEP_FAILED"],
        "exc_class": None,
        "frame": None,
        "frame_external": "pandas/io/parquet.py:61",
        "slurm_job_id": "31204161",
        "node": None,
        "elapsed_s": 12.3,
        "finished": record["finished"],
    }
    text = json.dumps(record)
    assert "X42" not in text and str(world.tmp) not in text and '"/' not in text
    config = world.config()
    policy = config.profile.policy.model_copy(update={"confidential_provenance": False})
    open_config = dataclasses.replace(config, profile=config.profile.model_copy(update={"policy": policy}))
    assert run.failure_record(_step(world), open_config, outcome, None, 1.0, summary)["node"] is not None
    assert (
        run.failure_record(_step(world), world.config(), outcome, None, 1.0, {"exc_class": "OSError\n"})["exc_class"]
        is None
    )


def test_a_refused_step_records_codes_but_no_earlier_summary(world: World) -> None:
    """A step that wrote no summary this run never takes exc/frame from the one on disk, even with ``out`` set."""
    out = _failed_result(world, {"exit": 1, "attempt": 1, "exc_class": "OSError", "frame": "step.py:1"})
    outcome = StepOutcome("prep", KEY, "failed", run.EXIT_DRIVER, ("E_ENV_CHANGED",), out)
    record = run.failure_record(_step(world), world.config(), outcome, 3, 0.0, None)
    assert record["exc_class"] is None and record["frame"] is None and record["attempt"] is None
    assert record["codes"] == ["E_ENV_CHANGED"] and record["shard"] == 3


def test_file_failure_writes_then_a_success_clears(world: World) -> None:
    """A failed outcome is filed under the release root; an ok outcome for the same key removes it."""
    summary = {"exit": 1, "attempt": 1, "exc_class": "OSError", "frame": "step.py:4"}
    out = _failed_result(world, summary)
    step = _step(world)
    failed = StepOutcome("prep", KEY, "executed", 1, ("E_STEP_FAILED",), out)
    run._file_failure(step, world.config(), failed, None, 0.0, summary)
    record = _record(world)
    assert record["exc_class"] == "OSError" and record["frame"] == "step.py:4" and record["restricted"] is False
    run._file_failure(step, world.config(), StepOutcome("prep", KEY, "skipped", 0, (), out), None, 0.0, None)
    path = restricted.failure_path(world.profile(), KEY)
    assert path is not None and not path.exists()
    world.restricted_fields = False
    run._file_failure(step, world.config(), failed, None, 0.0, summary)
    assert not path.exists()


def test_a_failed_write_leaves_no_stale_record(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the write fails the earlier record goes; an error in filing never escapes `_file_failure`."""
    profile = world.profile()
    stage = world.tmp / "stage"
    stage.mkdir()
    assert restricted.write_failure(profile, KEY, {"codes": ["E_STEP_FAILED"]}, stage) is True

    def broken(path: Path, data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(restricted, "_write", broken)
    assert restricted.write_failure(profile, KEY, {"codes": ["E_DRIVER"]}, stage) is False
    path = restricted.failure_path(profile, KEY)
    assert path is not None and not path.exists()

    def boom(*args: Any) -> None:  # noqa: ANN401
        raise KeyError("x")

    monkeypatch.setattr(restricted, "write_failure", boom)
    failed = StepOutcome("prep", KEY, "failed", run.EXIT_DRIVER, ("E_DRIVER",), None)
    run._file_failure(_step(world), world.config(), failed, None, 0.0, None)


def test_status_with_a_profile_prints_the_record(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    """``status --profile`` adds exc_class, frame and frame_external to a failed step's line; ``?`` off shape."""
    profile_path = world.tmp / "profile.yaml"
    profile_path.write_text(yaml.safe_dump(world.profile().model_dump(mode="json")))
    day = world.tmp / "runs" / "2026-12-01" / "demo"
    day.mkdir(parents=True)
    other = "d" * 64
    rows = [
        {"step": "prep", "key": KEY, "status": "executed", "exit": 1, "codes": ["E_STEP_FAILED"]},
        {"step": "score", "key": other, "status": "failed", "exit": 1, "codes": ["E_DRIVER"]},
    ]
    (day / run.RUN_JSON).write_text(json.dumps({"steps": rows}))
    root = world.profile().released_metrics_root
    assert root is not None
    (root / "failures").mkdir(parents=True)
    (root / "failures" / f"{KEY}.json").write_text(
        json.dumps({"exc_class": "ImportError", "frame": "step.py:3", "frame_external": "pandas/io/parquet.py:61"})
    )
    (root / "failures" / f"{other}.json").write_text(json.dumps({"exc_class": "x: subject-X42", "frame": None}))
    third = "e" * 64
    rows.append({"step": "fuse", "key": third, "status": "executed", "exit": 2, "codes": ["E_STEP_FAILED"]})
    (day / run.RUN_JSON).write_text(json.dumps({"steps": rows}))
    (root / "failures" / f"{third}.json").write_text(json.dumps({"codes": ["E_STEP_FAILED"], "scan_failed": True}))
    assert cli.main(["status", str(day), "--profile", str(profile_path)]) == cli.EXIT_FAILED
    assert capsys.readouterr().out.splitlines() == [
        f"prep\t{KEY[:8]}\texecuted\t1\tE_STEP_FAILED\tImportError\tstep.py:3\tpandas/io/parquet.py:61",
        f"score\t{other[:8]}\tfailed\t1\tE_DRIVER\t?\t-\t-",
        f"fuse\t{third[:8]}\texecuted\t2\tE_STEP_FAILED\tscan_failed\t-\t-",
    ]
    assert cli.main(["status", str(day)]) == cli.EXIT_FAILED
    assert capsys.readouterr().out.splitlines()[0] == f"prep\t{KEY[:8]}\texecuted\t1\tE_STEP_FAILED"


FAIL = "import json, sys; open(sys.argv[1] + '/missing/x', 'w')"


@needs_userns
def test_a_failed_step_files_its_record(world: World) -> None:
    """End to end: a step that raises leaves a record naming its exception class, codes and attempt."""
    from tests.utils.reproduce.run_test import _py

    manifest = world.manifest(_py(world, FAIL))
    world.prefetch(manifest)
    outcome = world.run(manifest)["prep"]
    assert outcome.exit != 0 and outcome.key is not None
    record = _record(world, outcome.key)
    assert record["exc_class"] == "FileNotFoundError" and record["codes"] == ["E_STEP_FAILED"]
    assert record["step"] == "prep" and record["attempt"] == 1 and record["restricted"] is False
    assert str(world.tmp) not in json.dumps(record)
