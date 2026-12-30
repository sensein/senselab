"""`whisper-child-adult` with its pinned weights, in the host environment.

The weights of `vtc` are refused until a person accepts their terms, so no test here loads them.
"""

from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.information import EXAMPLE_DATASET
from senselab.audio.tasks.speaker_roles import windows
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.testing.workers import RealWorkers, run_alone
from senselab_worker.fake import FAULT_KEY

pytestmark = pytest.mark.model

TASK, BACKEND = "audio.speaker_roles", "whisper-child-adult"
RATE = windows.EXPECTED_RATE
ORIGINAL = {
    "child": [(1, 4)],
    "adult": [
        *[(18, 144), (222, 273), (335, 500), (501, 774), (851, 892), (908, 943), (976, 1000), (1001, 1037)],
        *[(1097, 1214), (1304, 1360), (1411, 1500), (1501, 1598), (1611, 1666), (1672, 1771), (1807, 1860)],
        *[(1924, 1951), (1979, 2000)],
    ],
}
"""The frames `[first, stop)` of 20 ms in which the original code, at commit d36220eb of its repository, hears a child
and an adult in the first 40 s of `audio/conversation_two_speakers.flac`."""


def _item(name: str, samples: numpy.ndarray, rate: int = RATE) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples.astype(numpy.float32), rate))}}


def _tone(seconds: float, gain: float = 0.1) -> numpy.ndarray:
    return numpy.clip(gain * numpy.sin(numpy.arange(round(seconds * RATE)) / 7), -1, 1)


def _roles(result: dict[str, Any]) -> list[tuple[str, int, int]]:
    read = from_wire_form(result["outputs"]["roles"])
    assert isinstance(read, Intervals)
    return [(str(n), int(a), int(b)) for n, a, b in zip(read.label, read.start_ns, read.end_ns, strict=True)]


@pytest.mark.env
def test_the_roles_are_those_of_the_original(real_worker: RealWorkers) -> None:
    """Every frame but the first and last of a window agrees; there the original smooths each window on its own."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - only the tests with weights need the network

    dataset, revision = EXAMPLE_DATASET
    path = hf_hub_download(dataset, "audio/conversation_two_speakers.flac", revision=revision, repo_type="dataset")
    samples, rate = soundfile.read(path, dtype="float32", stop=40 * RATE)
    assert rate == RATE
    [result] = real_worker(TASK, BACKEND).run([_item("a", samples)], {"backend_params": {"window_step_s": 10.0}})
    frames = numpy.arange(40 * RATE // windows.FRAME_SAMPLES)
    inside = ~numpy.isin(frames % windows.WINDOW_FRAMES, (0, windows.WINDOW_FRAMES - 1))
    for role, spans in ORIGINAL.items():
        found = [(a // windows.STEP_NS, b // windows.STEP_NS) for n, a, b in _roles(result) if n == role]
        ours, theirs = (numpy.any([(frames >= a) & (frames < b) for a, b in s], axis=0) for s in (found, spans))
        assert frames[(ours != theirs) & inside].tolist() == [], role


@pytest.mark.env
def test_a_fault_leaves_the_other_items_as_they_are(real_worker: RealWorkers) -> None:
    """A content fault is its own item's."""
    items = [_item(name, _tone(2.0 + 10 * k)) for k, name in enumerate("abc")]
    worker = real_worker(TASK, BACKEND)
    clean = worker.run(items, {"backend_params": {}})
    faulted = worker.run(items, {"backend_params": {}, FAULT_KEY: {"fail_items": ["b"]}})
    assert "error" in faulted[1]
    assert [_roles(faulted[k]) for k in (0, 2)] == [_roles(clean[k]) for k in (0, 2)]


@pytest.mark.limits
def test_edge_inputs(real_worker: RealWorkers) -> None:
    """One frame, silence, clipping, and a long recording give spans inside the audio or a typed fault."""
    cases = {"frame": _tone(0.02), "silence": _tone(2, 0), "clipping": _tone(2, 40), "long": _tone(70.01)}
    items = {name: _item(name, x) for name, x in cases.items()}
    for name, out in run_alone(real_worker(TASK, BACKEND), items, {"backend_params": {}}).items():
        ends = [b for _, _, b in _roles({"outputs": out})]
        assert max(ends, default=0) <= cases[name].size * 1_000_000_000 // RATE, name
