"""A file that is no video gives an `Absent` output of cause `unreadable`, from each task that reads a video's frames.

What does not show that the file is no video, such as a file that changed or a read that failed, stays a failure.
"""

import os
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from senselab.item_faults import UNREADABLE
from senselab.multimodal.frames import PyAvFrames
from senselab.multimodal.tasks.demux import pyav as demux
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.video_io import open_video
from senselab_core.testing.contracts import contract_items, probe_request, stub_worker
from senselab_worker import container, fake_av
from senselab_worker.faults import ContentFault

import senselab as sl

NAMED = (sl.multimodal, sl.signal, sl.video)
"""The namespaces whose tasks take a video; naming them declares the tasks."""
STAMP_ALONE = {"multimodal.demux", "video.standardize"}
"""The tasks whose stub backends read a file's stamp and not its frames."""


def _readers() -> list[Any]:
    """Return each backend that reads a video's frames, with its task."""
    assert all(NAMED)
    return [
        pytest.param(task, backend, id=f"{task.name}/{backend.name}")
        for task in REGISTRY.tasks()
        for backend in REGISTRY.backends(task.name)
        if "Video" in backend.inputs_for(task).values() and task.name not in STAMP_ALONE
    ]


def _text(directory: Path) -> dict[str, Any]:
    path = directory / "notes.mp4"
    path.write_bytes(b"these are words and no video " * 50)
    return wire_form(open_video(path))


@pytest.mark.contract
@pytest.mark.parametrize(("task", "backend"), _readers())
def test_every_output_is_absent_for_a_file_that_is_no_video(
    tmp_path: Path, task: TaskSpec, backend: BackendSpec
) -> None:
    """The other item of the batch is computed as ever."""
    [readable, other, *_] = contract_items(task, backend=backend)
    [port] = [name for name, kind in backend.inputs_for(task).items() if kind == "Video"]
    broken = {**other, "inputs": {**other["inputs"], port: _text(tmp_path)}}
    with stub_worker(backend, tmp_path) as worker:
        given, found = worker.run([readable, broken], probe_request(task, backend))
    assert "error" not in found, found["error"]
    values = {name: from_wire_form(value) for name, value in found["outputs"].items()}
    assert values == dict.fromkeys(task.outputs, Absent(cause_class="content", cause="unreadable"))
    assert any(not isinstance(from_wire_form(v), Absent) for v in given["outputs"].values() if not isinstance(v, list))


def _demuxed(video: dict[str, Any]) -> dict[str, Any]:
    [result] = demux.handle(demux.load({}), [{"id": "a", "inputs": {"video": video}}], {"stream": None})
    return result


@pytest.mark.logic
def test_the_audio_of_a_file_that_is_no_video_is_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`multimodal.demux` reads the container alone."""
    fake_av.install(monkeypatch, None)
    assert _demuxed(_text(tmp_path)) == {"outputs": {"audio": UNREADABLE}}


def _opening(monkeypatch: pytest.MonkeyPatch, open_: Callable[[BinaryIO], Any]) -> None:
    """Make `av.open` be `open_`."""
    error = types.SimpleNamespace(FFmpegError=fake_av.Error, InvalidDataError=fake_av.InvalidDataError)
    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=open_, error=error))


@pytest.mark.logic
def test_a_file_that_changes_during_the_read_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the decoder says of bytes that are not the stamped ones is not about the file that was given."""
    video = _text(tmp_path)
    path = Path(video["source"])

    def changed(source: BinaryIO) -> None:
        with path.open("r+b") as held:
            held.write(b"other")
        os.utime(path, ns=(video["stamp"]["mtime_ns"],) * 2)
        source.read()
        raise fake_av.InvalidDataError("Invalid data found when processing input")

    _opening(monkeypatch, changed)
    error = _demuxed(video)["error"]
    assert isinstance(error, ContentFault) and not isinstance(error, container.NotAContainer)
    assert "changed" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    "refusal", [OSError(5, "Input/output error"), fake_av.Error("Input/output error")], ids=["the file", "FFmpeg"]
)
def test_a_read_that_fails_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: Exception) -> None:
    """A disk or a mount may give the bytes the next time."""
    fake_av.install(monkeypatch, None, refusal)
    assert "Input/output error" in str(_demuxed(_text(tmp_path))["error"])


@pytest.mark.logic
def test_data_that_does_not_decode_after_the_open_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The container opened, so the file is a video, of which some frames may be readable."""

    class Damaged(fake_av.Container):
        def decode(self, stream: fake_av.Stream) -> Any:  # noqa: ANN401 - never yields
            raise fake_av.InvalidDataError("Invalid data found when processing input")

    fake_av.install(monkeypatch, Damaged([fake_av.Stream(0, "video", width=2, height=2)], []))
    with pytest.raises(fake_av.InvalidDataError):
        PyAvFrames().timeline(_text(tmp_path))
