"""`hide_host_gpus`: the stub `nvidia-smi` answers each query the runtime's parsers read, as one busy card."""

import os
from pathlib import Path

import pytest
from senselab_core.runtime.hardware import MIB, device_free_memory, probe_hardware
from senselab_core.testing.gpus import BUSY_GPU, IDLE_GPU, hide_host_gpus

pytestmark = pytest.mark.logic


class _Node:
    """A test item carrying `markers`, as `request.node` answers `get_closest_marker`."""

    def __init__(self, *markers: str) -> None:
        self.markers = markers

    def get_closest_marker(self, name: str) -> object | None:
        return name if name in self.markers else None


def test_stub_rows_parse_as_the_busy_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hardware probe and the free-memory probe each parse the stub's row as `BUSY_GPU`."""
    hide_host_gpus(monkeypatch, tmp_path / "bin", _Node("logic"))
    info = probe_hardware()
    assert info.gpu_probe_error is None
    [gpu] = info.gpus
    assert (gpu.index, gpu.uuid, gpu.name, gpu.memory_bytes, gpu.compute_capability) == (
        int(BUSY_GPU["index"]),
        BUSY_GPU["uuid"],
        BUSY_GPU["name"],
        int(BUSY_GPU["memory.total"]) * MIB,
        BUSY_GPU["compute_cap"],
    )
    [memory] = device_free_memory([BUSY_GPU["index"]]) or ()
    assert (memory.free_bytes, memory.total_bytes) == (
        int(BUSY_GPU["memory.free"]) * MIB,
        int(BUSY_GPU["memory.total"]) * MIB,
    )


def test_gpu_marked_test_keeps_the_host_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test marked `gpu` keeps the host's devices; any other test sees only the busy card."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    hide_host_gpus(monkeypatch, tmp_path / "gpu", _Node("gpu", "limits"))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert not (tmp_path / "gpu").exists()
    hide_host_gpus(monkeypatch, tmp_path / "logic", _Node("logic"))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert (tmp_path / "logic" / "nvidia-smi").is_file()


def test_an_idle_card_is_visible_and_all_of_it_is_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With `IDLE_GPU` and `"0"` the free-memory probe reads the one card of the stub as wholly free."""
    hide_host_gpus(monkeypatch, tmp_path / "bin", _Node("logic"), IDLE_GPU, "0")
    [memory] = device_free_memory() or ()
    assert memory.free_bytes == memory.total_bytes == int(IDLE_GPU["memory.total"]) * MIB
