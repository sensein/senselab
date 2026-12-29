"""What a fault record keeps of the class and the code of a fault, however the fault reached the run."""

import json
import logging

import pytest
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.executor import FaultRecord, QueueHeld, Raised
from senselab_core.runtime.execution.workers import loaded
from senselab_core.runtime.worker_client import WorkerFatal
from senselab_worker.faults import error_record

pytestmark = pytest.mark.logic


def _json_error() -> json.JSONDecodeError:
    try:
        json.loads("{")
    except json.JSONDecodeError as exc:
        return exc
    raise AssertionError


def _through_pool(exc: BaseException, phase: str = "call") -> FaultRecord:
    return FaultRecord.from_pool(warm.classify(exc, phase).to_json(), "TaskError")


def _load_failure(cause: Exception) -> Exception:
    def start() -> None:
        raise cause

    try:
        loaded(start)
    except Exception as exc:  # noqa: BLE001 - what the load raised
        return exc
    raise AssertionError


@pytest.mark.parametrize("how", ["exception", "item", "gap", "load", "fatal", "table"])
def test_the_class_and_the_code_of_a_fault_reach_the_record(how: str) -> None:
    """An item's, an input's, a load's and a worker's fault each keep them, and the message is as it was."""
    error = _json_error()
    record = FaultRecord.from_exception(error)
    found = {
        "exception": lambda: record,
        "item": lambda: _through_pool(warm.ItemFailed(record)),
        "gap": lambda: _through_pool(warm.InputGap(record)),
        "load": lambda: _through_pool(_load_failure(error), "load"),
        "fatal": lambda: _through_pool(_load_failure(WorkerFatal(error_record(error))), "load"),
        "table": lambda: _through_pool(error),
    }[how]()
    assert found.raised is not None and found.raised.error == "python/json.decoder.JSONDecodeError"
    assert found.raised.at[0].startswith("python/json.decoder:raw_decode:")
    assert "[raised" not in found.message and record.message in found.message
    assert FaultRecord.model_validate(found.model_dump(mode="json")) == found


def test_a_fault_of_the_pool_or_of_senselab_is_named_by_its_kind() -> None:
    """Neither has an exception; a kind the pool does not list is not named, and nor is one read in a message."""
    assert FaultRecord.gap_of("UpstreamMissing", "m").raised == Raised(error="senselab/UpstreamMissing")
    lost = {"kind": "content", "type": "JobCrashedWorker", "message": "m"}
    assert FaultRecord.from_pool(lost, "TaskError").raised == Raised(error="senselab/JobCrashedWorker")
    assert FaultRecord.from_pool({**lost, "type": "zelda_marrow"}, "TaskError").raised is None
    said = "x\n[raised numpy/numpy.zelda at numpy/numpy:marrow:3]"
    found = _through_pool(warm.ItemFailed(FaultRecord.of({"type": "E", "message": said, "fault": "content"})))
    assert found.raised is None and found.message == said
    for text in ({"kind": "content", "message": said}, {"kind": "resource", "message": said}):  # no record of the pool
        assert FaultRecord.from_pool(text, "TaskError").raised is None
    assert QueueHeld("cpu", 1, f"worker class 'cpu' is broken: {said}").cause.raised is None


def test_a_held_run_keeps_them_from_the_reason_of_the_pool() -> None:
    """The pool gives its reason as one text, which ends with the latest fault."""
    message = warm.classify(warm.ItemFailed(FaultRecord.from_exception(_json_error())), "call").message
    held = QueueHeld("cpu", 1, f"held after 6 faults; the latest, at call: JSONDecodeError: {message}")
    assert held.cause.raised is not None and held.cause.raised.at[0].startswith("python/json.decoder:raw_decode:")
    assert QueueHeld("cpu", 1, "; the latest, at call: zelda_marrow: gone").cause.raised is None


def test_a_record_without_them_is_written_as_before() -> None:
    """The key is left out, so a reader of the earlier form reads the record."""
    record = FaultRecord(fault="content", type="X", message="m", gap=False, charged=True)
    assert "raised" not in record.model_dump(mode="json")


def test_the_log_does_not_repeat_a_message_whose_path_was_left_out(caplog: pytest.LogCaptureFixture) -> None:
    """The record has `<path>` for it, and the log says only that it was changed."""
    caplog.set_level(logging.DEBUG)
    record = FaultRecord.gap_of("UpstreamMissing", "cannot read /data/zelda_marrow.wav")
    assert record.message == "cannot read <path>" and caplog.records and "zelda" not in caplog.text
