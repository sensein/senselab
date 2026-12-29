"""Host hardware probe.

``probe_hardware`` reports CPU count, memory, GPUs and platform without importing ``torch``;
``numerics_class`` reduces that to the portable facts an execution context records.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import platform
import re
import resource
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Collection, Final, Iterator, Mapping, NamedTuple, Optional, Sequence

from senselab_worker.digest import identity_digest

from senselab_core.runtime.storage import publish

logger = logging.getLogger("senselab")

MIB: Final = 1024 * 1024  # invariant: bytes in a mebibyte
_KIB: Final = 1024  # invariant: bytes in a kibibyte, the unit of Linux ru_maxrss
_NVIDIA_SMI_FIELDS = "index,uuid,name,memory.total,driver_version"
_NVIDIA_SMI_FORMAT = "--format=csv,noheader,nounits"
_NVIDIA_SMI_GPU_QUERY = ["nvidia-smi", f"--query-gpu={_NVIDIA_SMI_FIELDS},compute_cap", _NVIDIA_SMI_FORMAT]
_NVIDIA_SMI_GPU_QUERY_NO_CAP = ["nvidia-smi", f"--query-gpu={_NVIDIA_SMI_FIELDS}", _NVIDIA_SMI_FORMAT]
_CHIP_QUERY = ["sysctl", "-n", "machdep.cpu.brand_string"]
_CPU_VENDOR_QUERY = ["sysctl", "-n", "machdep.cpu.vendor"]
_LSCPU_QUERY = ["env", "LC_ALL=C", "lscpu"]
_APPS_FIELDS = ("pid", "used_memory")
_FREE_FIELDS = ("index", "uuid", "memory.free", "memory.total")
_NVIDIA_SMI_FREE_QUERY = ["nvidia-smi", f"--query-gpu={','.join(_FREE_FIELDS)}", _NVIDIA_SMI_FORMAT]
_PLACED_FIELDS = ("pid", "gpu_uuid")
_NVIDIA_SMI_PLACED_QUERY = ["nvidia-smi", f"--query-compute-apps={','.join(_PLACED_FIELDS)}", _NVIDIA_SMI_FORMAT]
_NVIDIA_SMI_APPS_QUERY = ["nvidia-smi", f"--query-compute-apps={','.join(_APPS_FIELDS)}", _NVIDIA_SMI_FORMAT]
_NAMELESS = "-"
"""What `lscpu` prints for a CPU it has no name for."""
UNKNOWN = "unknown"
"""What a record says of a processor whose vendor or model the host does not tell."""
_STAT_PPID = 1
"""The field index of the parent pid in `/proc/<pid>/stat` after the parenthesised command name."""
_STAT_STARTED = 19
"""The field index of the start time in `/proc/<pid>/stat` after the parenthesised command name (field 22)."""
_PRIVATE: Final = 0o600  # invariant: readable by its owner only
_SECRET_BYTES: Final = 16  # invariant: a 128-bit random value


class DeviceResolutionError(ValueError):
    """A ``cuda:N`` device that cannot be mapped to a GPU on this host."""


@dataclass(frozen=True)
class GpuInfo:
    """One GPU as ``nvidia-smi`` reports it; ``memory_bytes`` is total device memory.

    ``compute_capability`` is ``"<major>.<minor>"`` when the driver reports it; ``index`` and ``uuid`` are
    the identifiers ``CUDA_VISIBLE_DEVICES`` can name.
    """

    name: str
    memory_bytes: int
    driver: Optional[str]
    compute_capability: Optional[str] = None
    uuid: Optional[str] = None
    index: Optional[int] = None


class CpuInfo(NamedTuple):
    """What a host tells of its CPU: vendor, model and, on ARM, the part number of its core; None where it does not."""

    vendor: Optional[str] = None
    model: Optional[str] = None
    part: Optional[str] = None


@dataclass(frozen=True)
class HardwareInfo:
    """Host hardware facts, gathered without importing ``torch``.

    ``gpu_probe_error`` is None when the GPU probe found nothing wrong, including when ``nvidia-smi`` is
    absent. It carries a message when ``nvidia-smi`` could not run, exited non-zero, timed out or printed
    a line that could not be parsed (``gpus`` is then empty), or when the driver rejected ``compute_cap``
    (``gpus`` is then present without capabilities). ``probe_error`` carries a failed memory or chip
    probe; ``memory_bytes`` is 0 and ``chip`` None in that case. ``chip`` is the Apple silicon brand
    string, e.g. ``"Apple M2 Max"``; ``cpu`` the CPU's names.
    ``cpu_count`` is the CPUs the probing process may run on (``process_cpus``), not the node's. ``visible`` is the
    GPUs ``CUDA_VISIBLE_DEVICES`` left the probing process, in its order (`with_visible`), the first being the card
    ``cuda:0`` is; None, as in a host that is described and not probed, is every GPU of ``gpus`` in its order.
    ``visible_error`` is why that variable named no card, else None.
    """

    cpu_count: int
    memory_bytes: int
    gpus: tuple[GpuInfo, ...]
    apple_silicon: bool
    platform: str
    gpu_probe_error: Optional[str] = None
    chip: Optional[str] = None
    probe_error: Optional[str] = None
    cpu: CpuInfo = CpuInfo()
    visible: Optional[tuple[GpuInfo, ...]] = None
    visible_error: Optional[str] = None


def _run(cmd: list[str], timeout_s: Optional[float] = None) -> str:
    """Run ``cmd`` and return its stdout; raise on a missing binary, a timeout or a non-zero exit.

    The wait is bounded by ``timeout_s`` seconds, the packaged profile's ``sizing.device_query_s`` when None.
    """
    if timeout_s is None:
        from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - profiles import this module

        timeout_s = ExecutionProfile.packaged().sizing.device_query_s
    return _bounded(cmd, timeout_s)


def _parse_gpus(output: str, *, with_capability: bool) -> tuple[GpuInfo, ...]:
    """Parse the ``nvidia-smi`` CSV lines; raise ``ValueError`` on any malformed line."""
    width = 6 if with_capability else 5
    gpus = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != width or not fields[0].isdigit() or not fields[2] or not fields[3].isdigit():
            raise ValueError(f"unparseable nvidia-smi line: {line!r}")
        capability = fields[5] if with_capability and re.fullmatch(r"\d+\.\d+", fields[5]) else None
        gpus.append(
            GpuInfo(
                name=fields[2],
                memory_bytes=int(fields[3]) * MIB,
                driver=fields[4] or None,
                compute_capability=capability,
                uuid=fields[1] or None,
                index=int(fields[0]),
            )
        )
    return tuple(gpus)


def _probe_gpus(run: Callable[[list[str]], str]) -> tuple[tuple[GpuInfo, ...], Optional[str]]:
    note: Optional[str] = None
    query, with_capability = _NVIDIA_SMI_GPU_QUERY, True
    try:
        try:
            output = run(query)
        except subprocess.CalledProcessError:
            query, with_capability = _NVIDIA_SMI_GPU_QUERY_NO_CAP, False
            output = run(query)
            note = "nvidia-smi rejected compute_cap; compute capability unknown"
            logger.debug(note)
    except FileNotFoundError:
        return (), None
    except PermissionError as exc:
        message = f"nvidia-smi could not be executed: {exc}"
    except subprocess.CalledProcessError as exc:
        message = f"nvidia-smi exited {exc.returncode}"
    except subprocess.TimeoutExpired:
        message = "nvidia-smi timed out"
    else:
        try:
            return _parse_gpus(output, with_capability=with_capability), note
        except ValueError as exc:
            message = str(exc)
    logger.warning("GPU probe found no GPUs: %s", message)
    return (), message


def _physical_memory_bytes() -> tuple[int, Optional[str]]:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES")), None
    except (ValueError, OSError, AttributeError) as exc:
        message = f"physical memory unavailable: {exc}"
        logger.warning(message)
        return 0, message


def _probe_chip(run: Callable[[list[str]], str]) -> tuple[Optional[str], Optional[str]]:
    try:
        chip = run(_CHIP_QUERY).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        message = f"Apple chip unavailable: {exc}"
        logger.warning(message)
        return None, message
    return chip or None, None if chip else "Apple chip unavailable: empty sysctl output"


def _read_cpuinfo() -> str:
    try:
        return Path("/proc/cpuinfo").read_text()
    except OSError:
        return ""


def _field(text: str, name: str) -> Optional[str]:
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == name and value.strip() not in ("", _NAMELESS):
            return value.strip()
    return None


def _probe_cpu(run: Callable[[list[str]], str], system: str, cpuinfo: Callable[[], str] = _read_cpuinfo) -> CpuInfo:
    """Return the CPU's names: `sysctl` on Darwin; on Linux `/proc/cpuinfo`, then `lscpu` in the C locale."""
    if system == "Darwin":
        model = _answer(run, _CHIP_QUERY).strip() or None
        apple = model is not None and model.startswith("Apple ")
        return CpuInfo("Apple" if apple else _answer(run, _CPU_VENDOR_QUERY).strip() or None, model)
    text = cpuinfo()
    vendor, model = _field(text, "vendor_id"), _field(text, "model name")
    if model is None:
        told = _answer(run, _LSCPU_QUERY)
        vendor, model = vendor or _field(told, "Vendor ID"), _field(told, "Model name")
    return CpuInfo(vendor or _field(text, "CPU implementer"), model, _field(text, "CPU part"))


def _answer(run: Callable[[list[str]], str], command: list[str]) -> str:
    """Return what `command` prints, or nothing when it cannot run."""
    try:
        return run(command)
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_record(cpu: CpuInfo) -> dict[str, str]:
    """Return the `vendor` and `model` an execution context records of `cpu`, each `unknown` when the host hides it.

    An ARM core whose model has no name is recorded by its part number.
    """
    model = cpu.model or (f"part {cpu.part}" if cpu.part else UNKNOWN)
    return {"vendor": cpu.vendor or UNKNOWN, "model": " ".join(model.split())}


def process_cpus(
    affinity: Optional[Callable[[int], Collection[int]]] = getattr(os, "sched_getaffinity", None),
    count: Callable[[], Optional[int]] = os.cpu_count,
) -> int:
    """Return the CPUs this process may run on: its ``affinity`` where the platform has one, else ``count``."""
    if affinity is not None:
        return len(affinity(0))
    return count() or 1


def probe_hardware(
    *,
    timeout_s: Optional[float] = None,
    run: Optional[Callable[[list[str]], str]] = None,
    cpuinfo: Callable[[], str] = _read_cpuinfo,
    cpus: Callable[[], int] = process_cpus,
) -> HardwareInfo:
    """Probe CPU, memory, GPUs, Apple chip and platform; never imports ``torch``.

    ``run`` executes a command (the ``nvidia-smi`` query, ``sysctl`` on Apple silicon) and returns
    stdout, by default bounded by ``timeout_s`` seconds (the packaged profile's ``sizing.device_query_s`` when
    None), raising on a missing binary, a timeout or a non-zero exit; ``cpuinfo`` reads ``/proc/cpuinfo``;
    ``cpus`` counts the process's CPUs; tests inject all three.
    """
    if run is None:
        run = functools.partial(_run, timeout_s=timeout_s)
    system = platform.system()
    machine = platform.machine()
    gpus, gpu_error = _probe_gpus(run)
    memory, memory_error = _physical_memory_bytes()
    apple_silicon = system == "Darwin" and machine == "arm64"
    chip, chip_error = _probe_chip(run) if apple_silicon else (None, None)
    errors = [e for e in (memory_error, chip_error) if e]
    return HardwareInfo(
        cpu_count=cpus(),
        memory_bytes=memory,
        gpus=gpus,
        apple_silicon=apple_silicon,
        platform=f"{system.lower()}-{machine}",
        gpu_probe_error=gpu_error,
        chip=chip,
        probe_error="; ".join(errors) or None,
        cpu=CpuInfo("Apple", chip) if chip else _probe_cpu(run, system, cpuinfo),
    )


def visible_gpus(info: HardwareInfo, environ: Optional[Mapping[str, str]] = None) -> list[GpuInfo]:
    """The GPUs torch would enumerate: all of them, or those ``CUDA_VISIBLE_DEVICES`` names, in its order.

    Raises:
        DeviceResolutionError: an entry of ``CUDA_VISIBLE_DEVICES`` names no GPU, or several.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return list(info.gpus)
    visible = []
    for entry in (e.strip() for e in raw.split(",") if e.strip()):
        if entry.isdigit():
            matches = [g for g in info.gpus if g.index == int(entry)]
        elif entry.upper().startswith("GPU-"):
            matches = [g for g in info.gpus if g.uuid and g.uuid.upper().startswith(entry.upper())]
        else:
            raise DeviceResolutionError(f"CUDA_VISIBLE_DEVICES entry {entry!r} is neither an index nor a GPU uuid")
        if len(matches) != 1:
            raise DeviceResolutionError(f"CUDA_VISIBLE_DEVICES entry {entry!r} matches {len(matches)} GPUs")
        visible.append(matches[0])
    return visible


def with_visible(info: HardwareInfo, environ: Optional[Mapping[str, str]] = None) -> HardwareInfo:
    """Return `info` with the GPUs ``CUDA_VISIBLE_DEVICES`` leaves in `environ` (default: this process's) filled in.

    An entry that names no card leaves none, and `visible_error` says which.
    """
    try:
        return replace(info, visible=tuple(visible_gpus(info, environ)), visible_error=None)
    except DeviceResolutionError as err:
        return replace(info, visible=(), visible_error=str(err))


def visible_devices(info: HardwareInfo, environ: Optional[Mapping[str, str]] = None) -> tuple[str, ...]:
    """Return the ``CUDA_VISIBLE_DEVICES`` entry naming each GPU this process sees: its uuid, else its index.

    Raises:
        DeviceResolutionError: an entry of ``CUDA_VISIBLE_DEVICES`` names no GPU, or several.
    """
    return tuple(g.uuid or str(g.index) for g in visible_gpus(info, environ) if g.uuid or g.index is not None)


def device_set(devices: Optional[Sequence[str]] = None, environ: Optional[Mapping[str, str]] = None) -> str:
    """Name devices: `devices`, else ``CUDA_VISIBLE_DEVICES``'s entries, joined by `-`; `all` unset, `none` empty."""
    if devices is None:
        raw = (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES")
        devices = ["all"] if raw is None else [e.strip() for e in raw.split(",") if e.strip()]
    return "-".join(devices) or "none"


@dataclass(frozen=True)
class DeviceMemory:
    """One GPU's free and total memory now, in bytes, named by its ``CUDA_VISIBLE_DEVICES`` entry."""

    device: str
    free_bytes: int
    total_bytes: int


def device_free_memory(
    devices: Optional[Sequence[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    *,
    run: Callable[[list[str]], str] = _run,
) -> Optional[tuple[DeviceMemory, ...]]:
    """Return the free and total memory of `devices` (``CUDA_VISIBLE_DEVICES`` entries; None: those this process sees).

    Read from ``nvidia-smi --query-gpu``; empty without ``nvidia-smi``; None, logged, where it fails or its output
    cannot be parsed.

    Raises:
        DeviceResolutionError: a device names no GPU, or several.
    """
    try:
        output = run(_NVIDIA_SMI_FREE_QUERY)
    except FileNotFoundError:
        return ()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("device memory unreadable: %s", exc)
        return None
    rows = [[f.strip() for f in line.split(",")] for line in output.splitlines() if line.strip()]
    if any(len(r) != len(_FREE_FIELDS) or not (r[0].isdigit() and r[2].isdigit() and r[3].isdigit()) for r in rows):
        logger.warning("device memory unreadable: %r", output)
        return None
    gpus = [
        GpuInfo(name="", memory_bytes=int(r[3]) * MIB, driver=None, uuid=r[1] or None, index=int(r[0])) for r in rows
    ]
    free = {int(r[0]): int(r[2]) * MIB for r in rows}
    environ = os.environ if environ is None else environ
    named = environ if devices is None else {"CUDA_VISIBLE_DEVICES": ",".join(devices)}
    info = HardwareInfo(cpu_count=1, memory_bytes=0, gpus=tuple(gpus), apple_silicon=False, platform="")
    return tuple(
        DeviceMemory(g.uuid or str(g.index), free[g.index], g.memory_bytes)
        for g in visible_gpus(info, named)
        if g.index is not None
    )


def numerics_class(
    info: HardwareInfo, device: str, precision: str, *, environ: Optional[Mapping[str, str]] = None
) -> dict[str, str]:
    """Portable numerics facts for an execution context: device kind, precision, architecture.

    ``device`` is a torch-style string (``cpu``, ``cuda``, ``cuda:1``, ``mps``). ``cuda:N`` indexes the
    GPUs visible under ``CUDA_VISIBLE_DEVICES`` (read from ``environ``, default ``os.environ``);
    ``gpu_architecture`` is ``sm_<major><minor>``, or the product name when the compute capability is
    unknown. On ``mps`` it is the Apple chip, omitted when the chip is unknown. The result never feeds a
    logical key.

    Raises:
        DeviceResolutionError: ``cuda:N`` is out of range, malformed, or names a visible-device entry that
            cannot be mapped.
    """
    kind, _, index = device.partition(":")
    facts = {"device_kind": kind, "precision": precision}
    if kind == "cuda":
        if index and not index.isdigit():
            raise DeviceResolutionError(f"unparseable device {device!r}")
        visible = visible_gpus(info, environ)
        position = int(index) if index else 0
        if position >= len(visible):
            raise DeviceResolutionError(f"{device!r} is out of range: {len(visible)} visible GPU(s)")
        gpu = visible[position]
        capability = gpu.compute_capability
        facts["gpu_architecture"] = f"sm_{capability.replace('.', '')}" if capability else gpu.name
    elif kind == "mps" and info.chip:
        facts["gpu_architecture"] = info.chip
    return facts


CGROUP_ROOT = Path("/sys/fs/cgroup")
"""Where cgroup v2 is mounted."""


def cgroup_memory_events(proc_cgroup: Path = Path("/proc/self/cgroup")) -> Optional[Path]:
    """Return the `memory.events` file of this process's cgroup v2, None where there is none."""
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("0::"):
            path = CGROUP_ROOT / line[3:].lstrip("/") / "memory.events"
            return path if path.is_file() else None
    return None


def memory_bytes(proc_cgroup: Path = Path("/proc/self/cgroup")) -> tuple[Optional[int], int]:
    """Return this process's memory now (None where unreadable) and its high-water, in bytes.

    From its cgroup v2 (`memory.current`, `memory.peak`), which counts every process of the cgroup; elsewhere no
    current figure and the largest resident set of this process and of its waited-for children.
    """
    events = cgroup_memory_events(proc_cgroup)
    if events is not None:
        try:
            current = int((events.parent / "memory.current").read_text(encoding="utf-8"))
            peak = int((events.parent / "memory.peak").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            return current, max(current, peak)
    unit = 1 if platform.system() == "Darwin" else _KIB
    return None, unit * max(
        resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )


def proc_stats() -> Iterator[tuple[int, list[bytes]]]:
    """Yield each process's pid and the fields of its `/proc/<pid>/stat` after the command name; none off `/proc`."""
    for entry in os.listdir("/proc") if os.path.isdir("/proc/self") else ():
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                data = f.read()
        except OSError:
            continue
        yield int(entry), data[data.rfind(b")") + 2 :].split()


def process_tree(root: Optional[int] = None) -> set[int]:
    """Return the pid `root` (this process by default) and its descendants from `/proc`; `root` alone elsewhere."""
    root = os.getpid() if root is None else root
    parents: dict[int, list[int]] = {}
    for pid, fields in proc_stats():
        if len(fields) > _STAT_PPID:
            parents.setdefault(int(fields[_STAT_PPID]), []).append(pid)
    found, todo = {root}, [root]
    while todo:
        for child in parents.get(todo.pop(), ()):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def _bounded(cmd: list[str], timeout_s: float) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=True).stdout


def device_memory_bytes(
    pids: Collection[int], *, timeout_s: float, run: Callable[[list[str], float], str] = _bounded
) -> Optional[int]:
    """Return the device memory the processes `pids` hold on their GPUs, None where `nvidia-smi` cannot answer.

    Read from `nvidia-smi --query-compute-apps` within `timeout_s`; other processes' memory is never counted.
    """
    try:
        output = run(_NVIDIA_SMI_APPS_QUERY, timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [[p.strip() for p in line.split(",")] for line in output.splitlines()]
    return sum(
        int(r[1]) * MIB
        for r in rows
        if len(r) == len(_APPS_FIELDS) and r[0].isdigit() and r[1].isdigit() and int(r[0]) in pids
    )


def device_parties(
    uuids: Collection[str],
    workers: Mapping[int, Collection[int]],
    own: Collection[int],
    *,
    timeout_s: float,
    run: Callable[[list[str], float], str] = _bounded,
) -> Optional[int]:
    """Return the parties with compute processes on the GPUs `uuids`, the most on any one; None where unread.

    A party is a pool worker: the pids of `workers` (a worker's pid and its process tree, by worker) and of `own` (the
    caller's) each count once however many processes they hold; a pid of neither is a party of its own. The caller
    counts once though it may hold no process on the GPU yet. Read from `nvidia-smi --query-compute-apps` within
    `timeout_s`.
    """
    try:
        output = run(_NVIDIA_SMI_PLACED_QUERY, timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [[p.strip() for p in line.split(",")] for line in output.splitlines()]
    placed = [(int(r[0]), r[1]) for r in rows if len(r) == len(_PLACED_FIELDS) and r[0].isdigit()]
    mine = set(own)

    def party(pid: int) -> object:
        if pid in mine:
            return "self"
        return next((w for w, pids in workers.items() if pid in pids), ("pid", pid))

    return max((len({party(p) for p, u in placed if u == uuid} | {"self"}) for uuid in uuids), default=1)


def process_started(pid: int) -> Optional[str]:
    """Return when `pid` started as `/proc/<pid>/stat` says it (field 22, clock ticks since boot); None off `/proc`."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return None
    fields = data[data.rfind(b")") + 2 :].split()
    return fields[_STAT_STARTED].decode() if len(fields) > _STAT_STARTED else None


def _boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def host_secret(
    run: Callable[[list[str]], str] = _run,
    boot_id: Callable[[], str] = _boot_id,
) -> str:
    """Return a value random per host and per boot that only processes on this host can read; never its name.

    Linux's boot id (`boot_id`), else macOS's boot session uuid (`run`), else a random value kept in a file only this
    user reads, in the host's temporary directory. The file is written complete under a temporary name and linked
    into place (`publish`), so no reader sees it empty and none is ever replaced; a stale empty file is passed over
    for the next name, `<name>.<n>`, which every process tries in the same order.
    """
    with contextlib.suppress(OSError):
        if found := boot_id():
            return found
    if platform.system() == "Darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if found := run(["sysctl", "-n", "kern.bootsessionuuid"]).strip():
                return found
    base = Path(tempfile.gettempdir()) / f"senselab-host-{os.getuid()}"
    path, generation = base, 0
    while True:
        if not path.exists():
            publish(path, secrets.token_hex(_SECRET_BYTES).encode(), mode=_PRIVATE)
        with contextlib.suppress(FileNotFoundError):
            if found := path.read_text().strip():
                return found
        generation += 1
        path = base.with_name(f"{base.name}.{generation}")


@functools.cache
def host_token() -> str:
    """Return the token of this host: a digest of a random per-host value (`host_secret`), never of its name.

    It says only whether two processes share a host. Anyone with a shell on the host can compute it, so it links a
    record to a host for them and tells every other reader nothing.
    """
    return identity_digest("host@1", host_secret())


def read_start_time(pid: int, probe_s: float) -> str | None:
    """Return the start time of process `pid`, or None when no process has that pid.

    On Linux it is field 22 of `/proc/<pid>/stat`; elsewhere it is `ps -o lstart=`, which may take `probe_s` seconds
    and exits 1 with no output for a pid no process has, in one locale and time zone for every caller. The
    supervisor's keeper runs this function's source.

    Raises:
        LookupError: the start time cannot be read (`/proc` unreadable, `ps` missing, failing or too slow).
    """
    if sys.platform == "linux":
        if not os.access("/proc/self/stat", os.R_OK):
            raise LookupError("/proc is not readable")
        try:
            with open(f"/proc/{pid}/stat", "rb") as f:
                data = f.read()
        except (FileNotFoundError, ProcessLookupError):
            return None
        except OSError as err:
            raise LookupError(f"/proc/{pid}/stat: {err}") from err
        return data[data.rfind(b")") + 2 :].split()[19].decode()
    try:
        argv = ["ps", "-o", "lstart=", "-p", str(pid)]
        same = {**os.environ, "LC_ALL": "C", "TZ": "UTC0"}
        out = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=probe_s, env=same)
    except (OSError, subprocess.SubprocessError) as err:
        raise LookupError(f"ps: {err}") from err
    found = " ".join(out.stdout.split())
    if out.returncode == 1 and not found and not out.stderr.strip():
        return None
    if out.returncode != 0 or not found:
        raise LookupError(f"ps exited {out.returncode} with {found!r}")
    return found
