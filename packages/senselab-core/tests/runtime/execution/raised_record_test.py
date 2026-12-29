"""What a fault record keeps of the class and the code of a fault, however the fault reached the run."""

import json
import logging

import pytest
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.executor import FaultRecord, QueueHeld, Raised
from senselab_core.runtime.execution.workers import START_CHARS, loaded
from senselab_core.runtime.worker_client import WorkerFatal, WorkerLost
from senselab_worker.faults import error_record

pytestmark = pytest.mark.logic

HUB_TOKEN = "hf_" + "aB3" * 11 + "x"
"""A made-up token in the form of the Hub's."""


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


def _lost(output: str) -> WorkerLost:
    lost = WorkerLost("the worker exited before its hello", returncode=1)
    lost.add_note(f"worker exit code 1; stderr, last 1 lines:\n{output}")
    return lost


@pytest.mark.parametrize("fill", ["x", "/data/zelda/marrow/a ", "é", "\n"])
def test_the_last_line_of_a_worker_that_did_not_start_is_kept(fill: str) -> None:
    """However long its output is, and through the pool and a held run; no part of a cut path is shown."""
    fault = warm.classify(_load_failure(_lost(f"{fill * 3 * START_CHARS}\nImportError: no libzelda.so")), "load")
    record = FaultRecord.from_pool(fault.to_json(), "TaskError")
    held = QueueHeld("cpu", 1, f"held; the latest, at load: {fault.type}: {fault.message}", own=False)
    for message in (record.message, held.cause.message):
        assert message.startswith("WorkerLost: the worker exited") and message.endswith("ImportError: no libzelda.so")
        assert len(message) <= START_CHARS and "marrow" not in message
    assert record.raised is not None and held.cause.raised == record.raised


def test_what_a_worker_printed_while_it_ran_an_item_is_not_in_the_record_of_the_pool() -> None:
    """It can hold words of a recording, and only a worker that has seen no item gives its output to every run."""
    assert "zelda" not in _through_pool(_lost("heard: zelda marrow")).message


@pytest.mark.parametrize(
    ("output", "shown"),
    [
        ("HF_TOKEN=planted-secret HOME=/data/zelda x", "HF_TOKEN=<secret> HOME=<path> x"),
        ("{'AWS_SECRET_ACCESS_KEY': 'plan ted', 'LANG': 'C'}", "{'AWS_SECRET_ACCESS_KEY': <secret>, 'LANG': 'C'}"),
        ("Authorization: Bearer planted-value", "Authorization: Bearer <secret>"),
        ("proxy http://zelda:planted@proxy.test:80 refused", "proxy http://<secret>@proxy.test:80 refused"),
        ("cannot open file:///data/zelda/a.so", "cannot open <path>"),
        ("LD_LIBRARY_PATH:/data/zelda/lib gone", "LD_LIBRARY_PATH:<path> gone"),
        ("403 for url: https://cdn.test/x?Signature=planted", "403 for url: https://cdn.test/x"),
        ("https://zelda:planted@cdn.test/x?Signature=planted 1", "https://<secret>@cdn.test/x 1"),
        (f"token={HUB_TOKEN} is not valid", "token=<secret> is not valid"),
        (f"Bearer {HUB_TOKEN}", "Bearer <secret>"),
        (f"https://hub.test/{HUB_TOKEN}", "https://hub.test/<secret>"),
        ("No module named 'hf_transfer'", "No module named 'hf_transfer'"),
        ("KeyError: 'pad_token' at https://a.test/b 1", "KeyError: 'pad_token' at https://a.test/b 1"),
    ],
)
def test_secrets_and_paths_in_an_output_are_labels(output: str, shown: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a dump of the environment and elsewhere; a switch named for a token hides nothing."""
    monkeypatch.setenv("HF_TOKEN", "planted-value")
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    record = _through_pool(_load_failure(_lost(output)), "load")
    assert record.message.endswith(f"\n{shown}")
    fault = warm.classify(_load_failure(_lost(output)), "load")
    latest = QueueHeld("cpu", 1, f"held; the latest, at load: {fault.type}: {fault.message}")
    assert latest.cause.message.endswith(f"\n{shown}") and "planted" not in str(latest) + latest.reason
    held = QueueHeld("cpu", 1, f"worker class 'cpu' is broken: {output}")
    assert str(held).endswith(shown) and held.reason.endswith(shown)


def test_a_record_without_them_is_written_as_before() -> None:
    """The key is left out, so a reader of the earlier form reads the record."""
    record = FaultRecord(fault="content", type="X", message="m", gap=False, charged=True)
    assert "raised" not in record.model_dump(mode="json")


def test_the_log_does_not_repeat_a_message_whose_path_was_left_out(caplog: pytest.LogCaptureFixture) -> None:
    """The record has `<path>` for it, and the log says only that it was changed."""
    caplog.set_level(logging.DEBUG)
    record = FaultRecord.gap_of("UpstreamMissing", "cannot read /data/zelda_marrow.wav")
    assert record.message == "cannot read <path>" and caplog.records and "zelda" not in caplog.text
