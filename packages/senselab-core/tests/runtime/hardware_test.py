"""Unit tests for ``senselab_core.runtime.hardware``.

The probes take an injected runner; no test shells out to ``nvidia-smi``.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest
from senselab_core.runtime.hardware import (
    DeviceMemory,
    DeviceResolutionError,
    GpuInfo,
    HardwareInfo,
    device_free_memory,
    device_memory_bytes,
    device_set,
    memory_bytes,
    numerics_class,
    probe_hardware,
    process_tree,
    read_start_time,
    visible_devices,
)

# ── probe_hardware ───────────────────────────────────────────────────

TWO_GPUS = (
    "0, GPU-aaaa-1111, NVIDIA H100 80GB HBM3, 81559, 550.54.15, 9.0\n"
    "1, GPU-bbbb-2222, NVIDIA A100-SXM4-40GB, 40960, 550.54.15, 8.0\n"
)


def _smi(output: str) -> Callable[[list[str]], str]:
    return lambda cmd: output


def _raising(exc: Exception) -> Callable[[list[str]], str]:
    def run(cmd: list[str]) -> str:
        raise exc

    return run


def _info(*gpus: GpuInfo, chip: str | None = None) -> HardwareInfo:
    return HardwareInfo(8, 1, gpus, chip is not None, "x", chip=chip)


H100 = GpuInfo("NVIDIA H100", 1, "550", "9.0", "GPU-aaaa-1111", 0)
A100 = GpuInfo("NVIDIA A100", 1, "550", "8.0", "GPU-bbbb-2222", 1)


@pytest.mark.logic
def test_parses_two_gpus_from_nvidia_smi_csv() -> None:
    """Two CSV lines give two GpuInfo with memory in bytes, uuid, index and compute capability."""
    info = probe_hardware(run=_smi(TWO_GPUS))
    assert info.gpus == (
        GpuInfo("NVIDIA H100 80GB HBM3", 81559 * 1024 * 1024, "550.54.15", "9.0", "GPU-aaaa-1111", 0),
        GpuInfo("NVIDIA A100-SXM4-40GB", 40960 * 1024 * 1024, "550.54.15", "8.0", "GPU-bbbb-2222", 1),
    )
    assert info.gpu_probe_error is None
    assert info.cpu_count >= 1


@pytest.mark.logic
def test_driver_rejecting_compute_cap_falls_back_and_records_it() -> None:
    """A non-zero exit on the compute_cap query retries without it; the note says so."""
    queries: list[str] = []

    def run(cmd: list[str]) -> str:
        if cmd[0] != "nvidia-smi":
            raise FileNotFoundError
        queries.append(cmd[1])
        if "compute_cap" in cmd[1]:
            raise subprocess.CalledProcessError(2, cmd)
        return "0, GPU-aaaa-1111, NVIDIA H100, 81559, 550.54.15\n"

    info = probe_hardware(run=run)
    assert len(queries) == 2 and info.gpus[0].compute_capability is None
    assert info.gpu_probe_error is not None and "compute_cap" in info.gpu_probe_error
    assert numerics_class(info, "cuda", "fp32", environ={})["gpu_architecture"] == "NVIDIA H100"


@pytest.mark.logic
def test_no_nvidia_smi_means_no_gpus() -> None:
    """A missing binary is an absent GPU, not an error."""
    info = probe_hardware(run=_raising(FileNotFoundError("nvidia-smi")))
    assert info.gpus == () and info.gpu_probe_error is None


@pytest.mark.logic
def test_nonzero_exit_means_no_gpus_with_error() -> None:
    """A failing nvidia-smi (both queries) gives no GPUs and says so in gpu_probe_error."""
    info = probe_hardware(run=_raising(subprocess.CalledProcessError(9, "nvidia-smi")))
    assert info.gpus == () and info.gpu_probe_error == "nvidia-smi exited 9"


@pytest.mark.logic
def test_timeout_means_no_gpus_with_error() -> None:
    """A timed-out nvidia-smi gives no GPUs and a typed error."""
    info = probe_hardware(run=_raising(subprocess.TimeoutExpired("nvidia-smi", 30)))
    assert info.gpus == () and info.gpu_probe_error == "nvidia-smi timed out"


@pytest.mark.logic
def test_permission_error_is_an_error_not_an_absence() -> None:
    """A present but unexecutable nvidia-smi is reported."""
    info = probe_hardware(run=_raising(PermissionError("denied")))
    assert info.gpus == () and info.gpu_probe_error is not None and "denied" in info.gpu_probe_error


@pytest.mark.logic
def test_unparseable_output_means_no_gpus_with_error() -> None:
    """Garbage output gives no GPUs and the typed gpu_probe_error field names the line."""
    info = probe_hardware(run=_smi("NVIDIA-SMI has failed\n"))
    assert info.gpus == ()
    assert info.gpu_probe_error is not None and "NVIDIA-SMI has failed" in info.gpu_probe_error


@pytest.mark.logic
def test_failed_memory_probe_sets_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing sysconf name yields memory 0 plus probe_error, not a silent 0."""

    def boom(name: str) -> int:
        raise ValueError(name)

    monkeypatch.setattr("os.sysconf", boom)
    info = probe_hardware(run=_raising(FileNotFoundError()))
    assert info.memory_bytes == 0 and info.probe_error is not None and "memory" in info.probe_error


@pytest.mark.logic
def test_apple_silicon_detected_from_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """Darwin on arm64 is Apple silicon with its chip from sysctl; the other combinations are not."""

    def run(cmd: list[str]) -> str:
        if cmd[0] == "sysctl":
            return "Apple M2 Max\n"
        raise FileNotFoundError

    for system, machine, expected in (
        ("Darwin", "arm64", True),
        ("Darwin", "x86_64", False),
        ("Linux", "arm64", False),
    ):
        monkeypatch.setattr("platform.system", lambda s=system: s)
        monkeypatch.setattr("platform.machine", lambda m=machine: m)
        info = probe_hardware(run=run)
        assert info.apple_silicon is expected
        assert info.chip == ("Apple M2 Max" if expected else None)
        assert info.platform == f"{system.lower()}-{machine}"


@pytest.mark.logic
def test_failed_chip_probe_sets_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing sysctl on Apple silicon leaves chip None and records probe_error."""
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    info = probe_hardware(run=_raising(FileNotFoundError()))
    assert info.chip is None and info.probe_error is not None and "chip" in info.probe_error


@pytest.mark.logic
def test_probe_imports_no_torch() -> None:
    """Importing the module and probing leaves torch out of sys.modules."""
    code = (
        "import sys\n"
        "from senselab_core.runtime.hardware import probe_hardware\n"
        "probe_hardware(run=lambda c: '')\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ── numerics_class ───────────────────────────────────────────────────


@pytest.mark.logic
def test_numerics_class_reports_architecture_without_cuda_visible_devices() -> None:
    """With the variable unset, cuda:N is the N-th GPU and the architecture is sm_<cc>."""
    info = _info(H100, A100)
    assert numerics_class(info, "cuda:0", "bf16", environ={}) == {
        "device_kind": "cuda",
        "precision": "bf16",
        "gpu_architecture": "sm_90",
    }
    assert numerics_class(info, "cuda:1", "fp16", environ={})["gpu_architecture"] == "sm_80"
    assert numerics_class(info, "cpu", "fp32") == {"device_kind": "cpu", "precision": "fp32"}


@pytest.mark.logic
def test_numerics_class_cuda_visible_devices_index_list() -> None:
    """cuda:0 under CUDA_VISIBLE_DEVICES=1 is physical GPU 1."""
    info = _info(H100, A100)
    assert numerics_class(info, "cuda:0", "fp32", environ={"CUDA_VISIBLE_DEVICES": "1"})["gpu_architecture"] == "sm_80"
    assert numerics_class(info, "cuda", "fp32", environ={"CUDA_VISIBLE_DEVICES": "1,0"})["gpu_architecture"] == "sm_80"
    assert (
        numerics_class(info, "cuda:1", "fp32", environ={"CUDA_VISIBLE_DEVICES": "1,0"})["gpu_architecture"] == "sm_90"
    )


@pytest.mark.logic
def test_numerics_class_cuda_visible_devices_uuid_list() -> None:
    """A GPU-<uuid> entry resolves to the matching GPU."""
    info = _info(H100, A100)
    env = {"CUDA_VISIBLE_DEVICES": "GPU-bbbb-2222"}
    assert numerics_class(info, "cuda:0", "fp32", environ=env)["gpu_architecture"] == "sm_80"


@pytest.mark.logic
def test_visible_devices_follow_cuda_visible_devices() -> None:
    """Each visible GPU is named by its uuid, in the order and subset `CUDA_VISIBLE_DEVICES` gives."""
    big, small = (
        GpuInfo(g.name, m, g.driver, g.compute_capability, g.uuid, g.index) for g, m in ((H100, 80), (A100, 40))
    )
    info = _info(big, small)
    assert visible_devices(info, {}) == ("GPU-aaaa-1111", "GPU-bbbb-2222")
    assert visible_devices(info, {"CUDA_VISIBLE_DEVICES": "1"}) == ("GPU-bbbb-2222",)
    assert visible_devices(info, {"CUDA_VISIBLE_DEVICES": ""}) == ()
    assert visible_devices(_info(GpuInfo("g", 1, None, index=3)), {}) == ("3",)
    with pytest.raises(DeviceResolutionError):
        visible_devices(info, {"CUDA_VISIBLE_DEVICES": "7"})


@pytest.mark.logic
def test_free_device_memory_of_the_named_or_visible_devices() -> None:
    """Free and total memory per device, of those named or else those visible; empty without nvidia-smi."""
    smi = _smi("0, GPU-aaaa-1111, 7900, 81559\n1, GPU-bbbb-2222, 40000, 40960\n")
    both = device_free_memory(None, {}, run=smi)
    assert both == (
        DeviceMemory("GPU-aaaa-1111", 7900 * 2**20, 81559 * 2**20),
        DeviceMemory("GPU-bbbb-2222", 40000 * 2**20, 40960 * 2**20),
    )
    assert device_free_memory(None, {"CUDA_VISIBLE_DEVICES": "1"}, run=smi) == both[1:]
    assert device_free_memory(["GPU-aaaa"], {"CUDA_VISIBLE_DEVICES": "1"}, run=smi) == both[:1]
    assert device_free_memory(None, {}, run=_raising(FileNotFoundError())) == ()
    assert device_free_memory(None, {}, run=_raising(subprocess.TimeoutExpired("nvidia-smi", 1))) is None
    assert device_free_memory(None, {}, run=_smi("0, GPU-a, N/A, 81559\n")) is None
    with pytest.raises(DeviceResolutionError):
        device_free_memory(["7"], {}, run=smi)


@pytest.mark.logic
def test_a_device_set_is_named_by_its_entries() -> None:
    """Given devices or `CUDA_VISIBLE_DEVICES` joined by `-`; `all` when unset, `none` when empty."""
    assert device_set(["0", "1"]) == "0-1" and device_set([]) == "none"
    assert device_set(environ={"CUDA_VISIBLE_DEVICES": "GPU-a, GPU-b"}) == "GPU-a-GPU-b"
    assert device_set(environ={}) == "all" and device_set(environ={"CUDA_VISIBLE_DEVICES": ""}) == "none"


@pytest.mark.logic
def test_numerics_class_out_of_range_and_unmappable_raise() -> None:
    """Out-of-range N, MIG ids, unknown indices and no GPUs raise instead of using GPU 0."""
    info = _info(H100, A100)
    for device, env in (
        ("cuda:2", {}),
        ("cuda:1", {"CUDA_VISIBLE_DEVICES": "1"}),
        ("cuda:0", {"CUDA_VISIBLE_DEVICES": "MIG-abc"}),
        ("cuda:0", {"CUDA_VISIBLE_DEVICES": "7"}),
        ("cuda:0", {"CUDA_VISIBLE_DEVICES": ""}),
        ("cuda:x", {}),
    ):
        with pytest.raises(DeviceResolutionError):
            numerics_class(info, device, "fp32", environ=env)
    with pytest.raises(DeviceResolutionError):
        numerics_class(_info(), "cuda", "fp32", environ={})


@pytest.mark.logic
def test_numerics_class_mps_reports_chip() -> None:
    """On mps the architecture is the chip; unknown chip omits it."""
    assert numerics_class(_info(chip="Apple M2 Max"), "mps", "fp16")["gpu_architecture"] == "Apple M2 Max"
    assert "gpu_architecture" not in numerics_class(_info(), "mps", "fp16")


@pytest.mark.logic
def test_device_memory_counts_only_the_given_processes() -> None:
    """Device memory sums the compute apps of the given pids within the given timeout; a foreign pid never counts."""
    seen: list[float] = []

    def listing(cmd: list[str], timeout_s: float) -> str:
        seen.append(timeout_s)
        return "100, 1024\n200, 2048\n300, 4096\n"

    assert device_memory_bytes({100, 200}, timeout_s=7.0, run=listing) == 3072 * 2**20 and seen == [7.0]
    assert device_memory_bytes({999}, timeout_s=7.0, run=listing) == 0

    def absent(cmd: list[str], timeout_s: float) -> str:
        raise FileNotFoundError("nvidia-smi")

    assert device_memory_bytes({100}, timeout_s=7.0, run=absent) is None


@pytest.mark.logic
def test_process_tree_holds_this_process() -> None:
    """The tree of this process holds it (and, where `/proc` is read, a child it started)."""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        tree = process_tree()
        assert os.getpid() in tree and (child.pid in tree or not os.path.isdir("/proc/self"))
    finally:
        child.kill()
        child.wait()


@pytest.mark.logic
def test_memory_without_a_readable_cgroup_has_no_current_figure(tmp_path: Path) -> None:
    """With no cgroup v2 to read, the current memory is None and only the high-water is given."""
    current, peak = memory_bytes(tmp_path / "absent-cgroup")
    assert current is None and peak > 0


@pytest.mark.logic
def test_the_start_time_ps_gives_is_the_same_in_every_time_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two processes with other `TZ` settings read one start time for one process, where `ps` gives it."""
    monkeypatch.setattr(sys, "platform", "darwin")
    read = set()
    for zone in ("UTC0", "EST5", "JST-9"):
        monkeypatch.setenv("TZ", zone)
        read.add(read_start_time(os.getpid(), 5.0))
    assert len(read) == 1 and None not in read
