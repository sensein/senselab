"""Locked envs: `ensure_env` builds an `Env.isolated` or `Env.server` env from its lock and describes `Env.host`.

An isolated env is a uv venv on a uv-managed interpreter (`--python-preference only-managed`, the lock's named
version, `t` for free-threaded), installed from its lock: a lock with `torch:` pins installs them from the PyTorch
wheel index the target device selects (`pick_torch_index`), then the lock body with `--no-deps`. Under `root`, env
`<name>` lives in `<name>[-<tag>]-<uuid>/`, and the record beside it, `<name>[-<tag>]-<uuid>.json`
(`env-record@1.0`), publishes that build; both are written under a lease on `<name>[-<tag>]` (`locks.lease`), renewed
while the build runs. A host uses the newest build of its lock whose interpreter runs there, and builds only when there
is none, so hosts that share a root and differ in their interpreters each keep their own build. A builder whose
lease cannot be proven right before publishing (`DirectoryLease.prove`) does not publish its record. A build is
never moved or removed here, so a broken lease costs a duplicate build, never a mixed env, and a superseded build
stays until an explicit clean-up. The worker runtime, and the worker modules a backend declares, are copied into
every env as an overlay that leaves its wheel set unchanged.
"""

import errno
import functools
import importlib.metadata
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import senselab_worker
from packaging.requirements import InvalidRequirement, Requirement
from pydantic import ValidationError
from senselab_worker.digest import file_digest, identity_digest

from senselab_core.kernel.declare import Env
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.runtime import locks
from senselab_core.runtime.clock import Clock, SystemClock
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.execution_settings import JobLease
from senselab_core.runtime.network import Network, require_online
from senselab_core.runtime.profiles import Envs
from senselab_core.runtime.storage import write_atomically

logger = logging.getLogger("senselab")

PYTORCH_INDEX_BASE = "https://download.pytorch.org/whl"
CPU_INDEX = f"{PYTORCH_INDEX_BASE}/cpu"
CUDA_INDEXES: dict[str, tuple[int, int]] = {
    "cu130": (13, 0),
    "cu128": (12, 8),
    "cu126": (12, 6),
    "cu124": (12, 4),
    "cu121": (12, 1),
}
"""The PyTorch CUDA wheel indexes, newest first."""
DEFAULT_MAX_CUDA = CUDA_INDEXES["cu128"]
"""The CUDA ceiling of a lock that names no `torch-index:`."""
PYTHON_PREFERENCE = "only-managed"
ENV_RECORD_FORMAT = "env-record@1.0"
WHEEL_SET_TAG = "wheel-set@1"
_ENV_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_PYTHON_VERSION = re.compile(r"^\d+\.\d+t?$")
_NO_WHEEL = re.compile(
    r"(?:no matching distribution(?: found)?(?: for)?|could not find a (?:version|distribution)"
    r"(?: that satisfies)?(?: the requirement)?)\s+`([^`]+)`",
    re.IGNORECASE,
)
_NO_INTERPRETER = re.compile(r"no interpreter found|no download found", re.IGNORECASE)
OVERLAY_DIGEST_TAG = "env-overlay@1"
"""The `identity_digest` tag of an env's overlay: the worker runtime identity and each worker module's digest."""
LOCK_DIGEST_TAG = "env-lock@1"
"""The `identity_digest` tag of a lock's inputs, recorded in its `# identity-digest:` header line."""
LOCK_INPUTS_FORMAT = "env-lock-inputs@2.0"
ENV_GROUPING_FORMAT = "env-grouping@1"
TORCH_PACKAGES = frozenset({"torch", "torchaudio", "torchvision"})
_TORCH_VARIANTS = ("nvidia-", "triton", "pytorch-triton", "cuda-")
_LOCK_LINE = re.compile(r"^([A-Za-z0-9._-]+)(\[[^\]]*\])?\s*(==|@)\s*([^\s;#\\]+)")
_VIA = re.compile(r"#\s*via\s+(.*)$")
_LINUX_X86_64 = ("linux", "x86_64")
_MACOS_ARM64 = ("macosx", "arm64")


class EnvLockError(ValueError):
    """A lock file without the header fields an env is built from."""


class HostLockLacksBackend(EnvLockError):
    """The senselab lock does not cover a backend declared `Env.host()`; the message names the requirements."""


class ManagedPythonMissing(RuntimeError):
    """No uv-managed interpreter of the version an env needs; the message names `uv python install <version>`.

    Attributes:
        version: The interpreter version, `t` included for free-threaded.
    """

    def __init__(self, version: str, detail: str) -> None:
        """Record `version`; `detail` says what was tried."""
        super().__init__(f"{detail}; install one with `uv python install {version}`")
        self.version = version


class EnvRootNotWritable(RuntimeError):
    """An env must be built and its root cannot be written."""


class CudaCompatibilityError(RuntimeError):
    """The selected PyTorch index serves no wheel for the lock's torch pins."""

    def __init__(self, device: str, index: "TorchIndex", packages: list[str]) -> None:
        """Name the target device, the index tried and the packages it lacks."""
        super().__init__(
            f"no wheel for {packages} on torch build {index.tag} at {without_userinfo(index.url)} "
            f"(target device {device}, index from the {index.source}); set the execution profile's "
            f"envs.torch_index to another index, e.g. {CPU_INDEX}"
        )


@dataclass(frozen=True)
class TorchIndex:
    """The PyTorch wheel index torch is installed from: its URL, its build tag (`torch_build(url)`) and source."""

    url: str
    tag: str
    source: Literal["device", "profile"]


@dataclass(frozen=True)
class EnvLock:
    """A lock file's header: the interpreter version, the torch pins and the newest CUDA index they are served on."""

    path: Path
    python: str
    torch_pins: tuple[str, ...]
    max_cuda: tuple[int, int]

    @classmethod
    def read(cls, path: Path) -> "EnvLock":
        """Parse the `# key: value` header of the lock at `path`.

        Raises:
            EnvLockError: `python:` or `torch:` is missing, or a value is not one the builder knows.
        """
        header: dict[str, str] = {}
        for line in Path(path).read_text("utf-8").splitlines():
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].partition(":")
            if sep:
                header.setdefault(key.strip(), value.strip())
        missing = [k for k in ("python", "torch") if k not in header]
        if missing:
            raise EnvLockError(f"lock {path} has no {missing} header line")
        if not _PYTHON_VERSION.fullmatch(header["python"]):
            raise EnvLockError(f"lock {path} names python {header['python']!r}, not <major>.<minor>[t]")
        ceiling = header.get("torch-index", "none")
        if ceiling not in (*CUDA_INDEXES, "cpu", "none"):
            raise EnvLockError(f"lock {path} names torch-index {ceiling!r}; known: {[*CUDA_INDEXES, 'cpu']}")
        torch = header["torch"]
        return cls(
            path=Path(path),
            python=header["python"],
            torch_pins=tuple(torch.split()) if torch != "none" else (),
            max_cuda=CUDA_INDEXES.get(ceiling, (0, 0) if ceiling == "cpu" else DEFAULT_MAX_CUDA),
        )


_BUILD_TAG = re.compile(r"cu\d+|cpu|rocm[\d.]+|xpu")


def without_userinfo(url: str) -> str:
    """Return `url` without its `user:password@`: the form a record or a message may name."""
    parts = urlsplit(url)
    return parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()


def torch_build(index_url: str) -> str:
    """Return the torch build tag an index URL serves, from its last path segment, else `other`.

    A URL is a location and may carry userinfo or an internal host; no record another user reads holds one.
    """
    tag = urlsplit(index_url).path.rstrip("/").rsplit("/", 1)[-1]
    return tag if _BUILD_TAG.fullmatch(tag) else "other"


@dataclass(frozen=True)
class EnvHandle:
    """A ready env: its interpreter and the identities an execution context records.

    `lock_sha` is the lock file's sha256, `wheel_set` the digest of the installed distributions, `torch_index` the
    URL torch came from without its userinfo (None for a torch-free env), `python_version` the interpreter's
    (`t` for free-threaded), `lock` the lock file it was built from (None for a host env) and `group` the name of
    the env group it is built for (None for a host env).
    """

    python: str
    python_version: str
    lock_sha: str
    wheel_set: str
    torch_index: str | None
    lock: Path | None = None
    group: str | None = None

    def context_fields(self) -> dict[str, Any]:
        """Return the `ExecutionContext` fields this env decides: `env_lock`, `wheel_set` and `driver`.

        The driver names the env's group (`env_group`) and, for a torch env, its build (`torch_build`).
        """
        driver = {"torch_build": torch_build(self.torch_index)} if self.torch_index else {}
        if self.group:
            driver["env_group"] = self.group
        return {"env_lock": self.lock_sha, "wheel_set": self.wheel_set, "driver": driver}


class EnvRecord(Formatted):
    """One build of an env under a root, at `<root>/<directory>.json`."""

    format: FormatTag = ENV_RECORD_FORMAT
    directory: str
    lock_sha: str
    torch_index: str | None
    python_version: str
    wheel_set: str


@dataclass(frozen=True)
class Uv:
    """The `uv` command line every build runs through."""

    command: tuple[str, ...]

    @classmethod
    def find(cls) -> "Uv":
        """Return `uv` from `PATH`, else `~/.local/bin/uv` or `~/.cargo/bin/uv`.

        Raises:
            FileNotFoundError: none of them is an executable.
        """
        home = Path.home()
        for candidate in (shutil.which("uv"), home / ".local" / "bin" / "uv", home / ".cargo" / "bin" / "uv"):
            if candidate and os.access(candidate, os.X_OK):
                return cls((str(candidate),))
        raise FileNotFoundError("uv not found on PATH, in ~/.local/bin or in ~/.cargo/bin")

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run `uv <args>`, capturing its output; the caller reads `returncode`."""
        return subprocess.run([*self.command, *args], capture_output=True, text=True, check=False)


PIXI_LOCK_SUFFIX = ".pixi.lock"
"""The suffix of the lock of a pixi env; its manifest sits beside it as `<name>.pixi.toml`."""
PIXI_PREFIX = Path(".pixi") / "envs" / "default"
CONDA_SET_TAG = "conda-set@1"
"""The `identity_digest` tag of the conda packages a pixi env holds."""


@dataclass(frozen=True)
class Pixi:
    """The `pixi` command line a pixi env's build runs through."""

    command: tuple[str, ...]

    @classmethod
    def find(cls) -> "Pixi":
        """Return `pixi` from `PATH`, else the one in the `bin` of the `.pixi` directory of the home directory.

        Raises:
            FileNotFoundError: neither is an executable.
        """
        for candidate in (shutil.which("pixi"), Path.home() / ".pixi" / "bin" / "pixi"):
            if candidate and os.access(candidate, os.X_OK):
                return cls((str(candidate),))
        raise FileNotFoundError("pixi not found on PATH or in the bin of the home directory's .pixi")

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run `pixi <args>`, capturing its output; the caller reads `returncode`."""
        return subprocess.run([*self.command, *args], capture_output=True, text=True, check=False)


def is_pixi_lock(lock: Path) -> bool:
    """Return whether `lock` is the lock of a pixi env."""
    return Path(lock).name.endswith(PIXI_LOCK_SUFFIX)


def pick_torch_index(
    device: str, *, override: str | None = None, max_cuda: tuple[int, int] | None = None
) -> TorchIndex:
    """Return `override` when set, else the index the worker's `device` needs, never the build host's.

    A `cuda` device gets the newest CUDA index at or below `max_cuda` (default `DEFAULT_MAX_CUDA`), the CPU index when
    none is; any other device gets the CPU index, whose macOS wheels carry MPS.
    """
    if override:
        return TorchIndex(override, torch_build(override), "profile")
    if device == "cuda":
        ceiling = max_cuda or DEFAULT_MAX_CUDA
        for tag, version in CUDA_INDEXES.items():
            if version <= ceiling:
                url = f"{PYTORCH_INDEX_BASE}/{tag}"
                return TorchIndex(url, torch_build(url), "device")
    return TorchIndex(CPU_INDEX, torch_build(CPU_INDEX), "device")


def ensure_env(  # noqa: PLR0913 - the env, its lock, root and profile settings, and two injectable boundaries
    env: Env,
    lock: Path | None,
    root: Path,
    *,
    settings: Envs,
    lease: JobLease,
    device: str,
    requirements: Sequence[str] = (),
    workers: Mapping[str, Path] | None = None,
    uv: Uv | None = None,
    pixi: Pixi | None = None,
    network: Network = "online",
    clock: Clock = SystemClock(),  # noqa: B008 - stateless
) -> EnvHandle:
    """Return the env `env` built from `lock` for `device` and overlaid with `workers` under `root`, built once.

    A lock named `<name>.pixi.lock` is a pixi env: it and its manifest `<name>.pixi.toml` beside it are copied into the
    build's directory and `pixi install --locked` makes the prefix, which holds its own interpreter and no torch.

    The torch build is the one `device` needs (`pick_torch_index`), whichever host builds it, so a worker on another
    node runs an env built for its own device. A published env is never changed: an env of another lock, torch
    index, worker runtime or worker module source is a separate build, named by its overlay digest, as is one for a
    host on which no build's interpreter runs, and the builds before it stay for the workers running in them.

    For `Env.host()`, `lock` is the senselab lock, or None when none ships with the install, in which case the installed
    distributions are checked against `requirements`; the env is this interpreter's, which must be uv-managed.

    Args:
        env: The env a backend declares.
        lock: The lock file the env is installed from.
        root: The directory the profile's `env_roots` gives for `env.kind`; unused for a host env.
        settings: The profile's `envs`: `torch_index` replaces the device's index when set.
        device: The device the env's workers run on (`cuda`, `mps`, `cpu`); it selects the torch build.
        lease: The profile's `lease`: the build's lease is taken under it at the delay measured on `root`, and a
            waiter gives up after `stale_after_s + wait_s`.
        requirements: The backend's requirements; required for a host env, which is refused unless `lock` covers each.
        workers: The backend's worker modules, dotted name to source file; each is copied into the env's
            site-packages as that module, beside the worker runtime, when the env is built.
        uv: The `uv` command; `Uv.find()` when None.
        timeout_s: Seconds one request to a PyTorch index may take; the packaged profile's `timeouts.fetch_s` when None.
        pixi: The `pixi` command of a pixi env; `Pixi.find()` when None.
        network: The profile's `network`; an `offline` profile uses a built env and builds none.
        clock: How the build lease reads time and waits.

    Raises:
        ManagedPythonMissing: no uv-managed interpreter of the needed version, or the host's is not uv-managed.
        CudaCompatibilityError: the routed index has no wheel for the lock's torch pins.
        EnvLockError: the lock's header lacks what a build needs, or a host env got no `requirements`.
        HostLockLacksBackend: a host env whose `lock` does not pin every one of `requirements`.
        RuntimeError: another `uv` step failed; the message carries uv's stderr.
        LeaseTimeout: as `locks.lease`.
        Offline: the env is not built and `network` is `offline`.
        EnvRootNotWritable: the env is not built for this host and `root` cannot be written.
    """
    if env.kind != "host" and lock is not None and is_pixi_lock(lock):
        return _ensure_pixi(env, lock, Path(root), lease, workers or {}, pixi or Pixi.find(), network, clock)
    uv = uv or Uv.find()
    if env.kind == "host":
        if not requirements:
            raise EnvLockError("an Env.host() backend must pass its requirements, so the senselab lock can be checked")
        if lock is None:
            lacking = installed_gaps(requirements)
            if lacking:
                raise HostLockLacksBackend(f"the installed packages do not satisfy {lacking}")
            return _host_env(None, uv, requirements)
        lacking = host_lock_gaps(lock, requirements)
        if lacking:
            raise HostLockLacksBackend(f"{lock} does not cover {lacking}; declare the backend Env.isolated instead")
        return _host_env(lock, uv, requirements)
    if lock is None:
        raise EnvLockError(f"a {env.kind} env is built from its lock, none was given")
    parsed = EnvLock.read(lock)
    stem, index = _stem(env, parsed, settings, workers, device)
    root = Path(root)
    return _ensure_built(
        env,
        parsed.path,
        root,
        stem,
        without_userinfo(index.url) if index else None,
        lambda lock_sha: _build(root, stem, parsed, lock_sha, index, uv, device, workers or {}),
        lease,
        network,
        clock,
    )


def _ensure_pixi(  # noqa: PLR0913 - the env, its lock and root, the lease, the overlay and the two boundaries
    env: Env,
    lock: Path,
    root: Path,
    lease: JobLease,
    workers: Mapping[str, Path],
    pixi: Pixi,
    network: Network,
    clock: Clock,
) -> EnvHandle:
    """Return the pixi env `env` built from `lock` and the manifest beside it, overlaid with `workers`, built once."""
    manifest = lock.with_name(lock.name.removesuffix(".lock") + ".toml")
    if not manifest.is_file():
        raise EnvLockError(f"the pixi lock {lock} has no manifest {manifest.name} beside it")
    stem = f"{env.name}-{overlay_digest(workers)[:16]}"
    return _ensure_built(
        env,
        lock,
        root,
        stem,
        None,
        lambda sha: _build_pixi(root, stem, lock, manifest, sha, pixi, workers),
        lease,
        network,
        clock,
    )


def _ensure_built(  # noqa: PLR0913 - the env, its lock and root and name, the build and the lease it runs under
    env: Env,
    lock: Path,
    root: Path,
    stem: str,
    torch_url: str | None,
    build: Callable[[str], "EnvRecord"],
    lease: JobLease,
    network: Network,
    clock: Clock,
) -> EnvHandle:
    """Return the handle of the build of `stem` this host can use, else of `build(lock_sha)`."""
    lock_sha = lock_file_sha(lock)
    wanted = (lock_sha, torch_url)
    current, _ = _find(root, stem, wanted)
    if current is not None:
        return _handle(root, current, lock, env.name)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with locks.lease(
            root / stem,
            settings=locks.settings_on(lease, root),
            mode=lease.mode,
            max_wait=lease.stale_after_s + lease.wait_s,
            clock=clock,
        ) as held:
            current, unfit = _find(root, stem, wanted)
            if current is None:
                require_online(network, f"building env {stem}")
                if unfit:
                    logger.warning("env %s is built again: %s", stem, "; ".join(unfit))
                current = build(lock_sha)
                if not held.prove():
                    logger.warning("env %s: its build lease was lost; the build is used here and not published", stem)
                else:
                    write_atomically(root / f"{current.directory}.json", current.model_dump_json().encode())
    except OSError as err:
        if err.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        _, unfit = _find(root, stem, wanted)
        raise EnvRootNotWritable(
            f"env {stem} must be built and {root} cannot be written ({err.strerror}): "
            f"{'; '.join(unfit) or 'it holds no build of it'}. Build it from a host that can write there, or set the "
            "execution profile's `env_roots` to a directory of your own"
        ) from err
    return _handle(root, current, lock, env.name)


def _stem(
    env: Env, parsed: EnvLock, settings: Envs, workers: Mapping[str, Path] | None, device: str
) -> tuple[str, TorchIndex | None]:
    """Return the build name of `env` from `parsed` for `device`, and its torch index."""
    index = None
    if parsed.torch_pins:
        index = pick_torch_index(device, override=settings.torch_index, max_cuda=parsed.max_cuda)
    overlay = overlay_digest(workers or {})
    stem = f"{env.name}-{index.tag}-{overlay[:16]}" if index else f"{env.name}-{overlay[:16]}"
    return stem, index


def current_env(  # noqa: PLR0913 - the env, its lock, root, profile settings, device and overlay
    env: Env,
    lock: Path,
    root: Path,
    *,
    settings: Envs,
    device: str,
    workers: Mapping[str, Path] | None = None,
) -> EnvHandle | None:
    """Return the handle `ensure_env` would return for `env` built from `lock` for `device`, or None if not built.

    Nothing is built, locked or created.

    Raises:
        EnvLockError: the lock's header lacks what a build needs.
    """
    if is_pixi_lock(lock):
        path, stem, torch_url = lock, f"{env.name}-{overlay_digest(workers or {})[:16]}", None
    else:
        parsed = EnvLock.read(lock)
        stem, index = _stem(env, parsed, settings, workers, device)
        path, torch_url = parsed.path, without_userinfo(index.url) if index else None
    current, _ = _find(Path(root), stem, (lock_file_sha(path), torch_url))
    return None if current is None else _handle(Path(root), current, path, env.name)


def env_built(  # noqa: PLR0913 - as `current_env`
    env: Env,
    lock: Path,
    root: Path,
    *,
    settings: Envs,
    device: str,
    workers: Mapping[str, Path] | None = None,
) -> bool:
    """Return whether `ensure_env` would find `env` built from `lock` for `device`, building and creating nothing.

    Raises:
        EnvLockError: the lock's header lacks what a build needs.
    """
    return current_env(env, lock, root, settings=settings, device=device, workers=workers) is not None


def _handle(root: Path, record: EnvRecord, lock: Path, group: str | None) -> EnvHandle:
    return EnvHandle(
        python=str(_python(root / record.directory)),
        python_version=record.python_version,
        lock_sha=record.lock_sha,
        wheel_set=record.wheel_set,
        torch_index=record.torch_index,
        lock=lock,
        group=group,
    )


def _find(root: Path, stem: str, wanted: tuple[str, str | None]) -> tuple[EnvRecord | None, list[str]]:
    """Return the newest build of `stem` for the lock and torch index `wanted` that runs here, and why others do not.

    The builds of another lock are not among the others.
    """
    named = re.compile(rf"{re.escape(stem)}-[0-9a-f]{{32}}\.json")
    try:
        paths = [path for path in root.iterdir() if named.fullmatch(path.name)]
    except FileNotFoundError:
        return None, []
    unfit = []
    for path in sorted(paths, key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True):
        try:
            record = EnvRecord.model_validate_json(path.read_bytes())
        except (OSError, ValidationError) as err:
            unfit.append(f"the record {path.name} is unreadable ({err})")
            continue
        if (record.lock_sha, record.torch_index) != wanted:
            continue
        if record.directory != path.stem:
            unfit.append(f"the record {path.name} names {record.directory!r}, not its own build")
        elif (reason := _not_running(_python(root / record.directory))) is not None:
            unfit.append(f"the interpreter of the build {record.directory} does not run on this host ({reason})")
        else:
            return record, unfit
    return None, unfit


@functools.cache
def _not_running(python: Path) -> str | None:
    """Return why `python` does not run on this host, None when it does; tried once per process."""
    try:
        done = subprocess.run([str(python), "-I", "-c", ""], capture_output=True, text=True, check=False)
    except OSError as err:
        return f"{python}: {err.strerror}"
    return f"{python}: exit {done.returncode}, {done.stderr.strip()}" if done.returncode else None


def lock_file_sha(lock: Path) -> str:
    """Return the lock sha of an env built or checked from the lock file `lock`: its `file@1` digest.

    Raises:
        OSError: the file cannot be read.
    """
    return file_digest("file@1", lock)


def _host_env(lock: Path | None, uv: Uv, requirements: Sequence[str]) -> EnvHandle:
    suffix = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    managed = _check(uv("python", "dir"), "find the uv-managed interpreters").stdout.strip()
    if not managed or not Path(sys.base_prefix).resolve().is_relative_to(Path(managed).resolve()):
        raise ManagedPythonMissing(
            f"{sys.version_info.major}.{sys.version_info.minor}{suffix}",
            f"the host interpreter {sys.executable} is not uv-managed",
        )
    return EnvHandle(
        python=sys.executable,
        python_version=platform.python_version() + suffix,
        lock_sha=lock_file_sha(lock) if lock else _requirements_digest(requirements),
        wheel_set=_wheel_set(Path(sysconfig.get_paths()["purelib"])),
        torch_index=None,
    )


def _build(  # noqa: PLR0913 - one build's inputs
    root: Path,
    stem: str,
    lock: EnvLock,
    lock_sha: str,
    index: TorchIndex | None,
    uv: Uv,
    device: str,
    workers: Mapping[str, Path],
) -> EnvRecord:
    directory = root / f"{stem}-{uuid.uuid4().hex}"
    logger.info("building env %s on Python %s (torch index %s)", stem, lock.python, index.tag if index else "none")
    try:
        created = uv("venv", "--python", lock.python, "--python-preference", PYTHON_PREFERENCE, str(directory))
        if created.returncode and _NO_INTERPRETER.search(created.stderr):
            raise ManagedPythonMissing(
                lock.python,
                f"uv has no managed Python {lock.python} "
                f"(--python-preference {PYTHON_PREFERENCE}): {created.stderr.strip()}",
            )
        _check(created, f"create a venv on Python {lock.python}")
        python = str(_python(directory))
        if index is not None:
            torch = uv("pip", "install", "--index-url", index.url, "--python", python, *lock.torch_pins)
            missing = _NO_WHEEL.findall(torch.stderr)
            if torch.returncode and missing:
                raise CudaCompatibilityError(device, index, list(dict.fromkeys(missing)))
            _check(torch, "install torch")
        body = ("pip", "install", "--python", python, "--no-deps", "--no-sources", "--requirement", str(lock.path))
        _check(uv(*body), "install the lock")
        _overlay(_site(directory), workers)
        _group_readable(directory)
        version = re.search(r"^version(?:_info)?\s*=\s*(\S+)", (directory / "pyvenv.cfg").read_text(), re.MULTILINE)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return EnvRecord(
        directory=directory.name,
        lock_sha=lock_sha,
        torch_index=without_userinfo(index.url) if index else None,
        python_version=(version[1] if version else lock.python.rstrip("t"))
        + ("t" if lock.python.endswith("t") else ""),
        wheel_set=_wheel_set(_site(directory)),
    )


def _build_pixi(  # noqa: PLR0913 - one build's inputs
    root: Path, stem: str, lock: Path, manifest: Path, lock_sha: str, pixi: Pixi, workers: Mapping[str, Path]
) -> EnvRecord:
    directory = root / f"{stem}-{uuid.uuid4().hex}"
    logger.info("building pixi env %s", stem)
    try:
        directory.mkdir(parents=True)
        shutil.copyfile(manifest, directory / "pixi.toml")
        shutil.copyfile(lock, directory / "pixi.lock")
        _check(pixi("install", "--locked", "--manifest-path", str(directory / "pixi.toml")), "install", "pixi")
        _overlay(_site(directory), workers)
        _group_readable(directory)
        prefix = directory / PIXI_PREFIX
        interpreter = next(iter(sorted((prefix / "conda-meta").glob("python-[0-9]*.json"))), None)
        version = interpreter.name.split("-")[1] if interpreter else "unknown"
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return EnvRecord(
        directory=directory.name,
        lock_sha=lock_sha,
        torch_index=None,
        python_version=version,
        wheel_set=_conda_set(prefix),
    )


def _conda_set(prefix: Path) -> str:
    """Return `identity_digest("conda-set@1", [...])` over the `conda-meta/*.json` names in `prefix`."""
    names = sorted(p.name.removesuffix(".json") for p in (prefix / "conda-meta").glob("*.json"))
    return identity_digest(CONDA_SET_TAG, names)


def _check(result: subprocess.CompletedProcess[str], what: str, tool: str = "uv") -> subprocess.CompletedProcess[str]:
    if result.returncode:
        raise RuntimeError(f"{tool} could not {what} (exit {result.returncode}): {result.stderr.strip()}")
    return result


def _prefix(directory: Path) -> Path:
    """Return the prefix of a build: the pixi prefix it holds, else the venv it is."""
    pixi = directory / PIXI_PREFIX
    return pixi if pixi.is_dir() else directory


def _python(directory: Path) -> Path:
    return _prefix(directory) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _site(directory: Path) -> Path:
    directory = _prefix(directory)
    found = (
        [directory / "Lib" / "site-packages"]
        if sys.platform == "win32"
        else sorted({p.resolve(): p for p in directory.glob("lib/python*/site-packages")}.values())
    )
    if len(found) != 1:
        raise RuntimeError(f"env {directory.name} has {len(found)} site-packages directories, not one")
    return found[0]


def _wheel_set(site: Path) -> str:
    """Return `identity_digest("wheel-set@1", [[name, version], ...])` over the `*.dist-info` names in `site`."""
    installed = sorted(p.name.removesuffix(".dist-info").rpartition("-")[::2] for p in site.glob("*.dist-info"))
    return identity_digest(WHEEL_SET_TAG, [list(pair) for pair in installed])


def overlay_digest(workers: Mapping[str, Path]) -> str:
    """Return the digest of the worker runtime and of each of `workers`, as an env's build is named by it."""
    modules = [[module, file_digest("file@1", source)] for module, source in sorted(workers.items())]
    return identity_digest(OVERLAY_DIGEST_TAG, [senselab_worker.runtime_identity(), modules])


def _overlay(site: Path, workers: Mapping[str, Path]) -> None:
    """Copy this worker runtime and the backend's worker modules into a new env's site-packages."""
    shutil.copytree(
        Path(senselab_worker.__file__).parent, site / "senselab_worker", ignore=shutil.ignore_patterns("__pycache__")
    )
    for module, source in workers.items():
        *packages, name = module.split(".")
        target = site.joinpath(*packages, f"{name}.py")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def _group_readable(directory: Path) -> None:
    """Give the group read on every file and traverse on every directory, execute where the owner has it."""
    for here, _, files in os.walk(directory):
        for path, is_dir in ((Path(here), True), *((Path(here) / f, False) for f in files)):
            try:
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode):
                    continue
                exec_bit = stat.S_IXGRP if is_dir or mode & stat.S_IXUSR else 0
                path.chmod(mode | stat.S_IRGRP | exec_bit)
            except OSError as err:
                if err.errno not in (errno.EPERM, errno.EACCES):
                    raise


@dataclass(frozen=True)
class LockInputs:
    """Everything a lock is compiled from; `lock_digest` covers every field but `name`.

    `exclude_newer` is the RFC 3339 cutoff for uploads, `quarantined` the constraints applied to the resolution,
    `base` the requirements resolved into every lock beside `requirements`, `excluded` the distributions left out of
    the body, `max_cuda` the CUDA index ceiling (None: `DEFAULT_MAX_CUDA`).
    """

    name: str
    requirements: tuple[str, ...]
    python: str
    exclude_newer: str
    max_cuda: tuple[int, int] | None = None
    excluded: tuple[str, ...] = ()
    quarantined: tuple[str, ...] = ()
    base: tuple[str, ...] = ()


def read_lock_inputs(path: Path) -> dict[str, LockInputs]:
    """Read the `env-lock-inputs@2.0` file at `path`: its `quarantine` and `base_requirements`, and each env's inputs.

    Raises:
        EnvLockError: the format is not `LOCK_INPUTS_FORMAT`, or an env lacks `python`, `requirements` or
            `exclude_newer`.
    """
    raw = load_yaml(Path(path), "env lock inputs")
    if raw.get("format") != LOCK_INPUTS_FORMAT:
        raise EnvLockError(f"{path}: format is {raw.get('format')!r}, not {LOCK_INPUTS_FORMAT!r}")
    quarantined = tuple(raw["quarantine"])
    base = tuple(raw["base_requirements"])
    out = {}
    for name, spec in raw["envs"].items():
        missing = [k for k in ("python", "requirements", "exclude_newer") if k not in spec]
        if missing:
            raise EnvLockError(f"{path}: env {name!r} lacks {missing}")
        cuda = spec.get("max_cuda")
        out[name] = LockInputs(
            name=name,
            requirements=tuple(spec["requirements"]),
            python=str(spec["python"]),
            exclude_newer=str(spec["exclude_newer"]),
            max_cuda=(cuda[0], cuda[1]) if cuda else None,
            excluded=tuple(spec.get("excluded", ())),
            quarantined=quarantined,
            base=base,
        )
    return out


def _group_entry(entry: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Return a grouping entry's name and members, refusing other keys, a bad name and an empty group."""
    if set(entry) != {"name", "envs"}:
        raise EnvLockError(f"env grouping: a group has keys {sorted(entry)}, not ['envs', 'name']")
    name, members = str(entry["name"]), tuple(str(m) for m in entry["envs"])
    if bad := [n for n in (name, *members) if not _ENV_NAME.fullmatch(n)]:
        raise EnvLockError(f"env grouping: name {bad[0]!r} is not lower-case letters, digits and hyphens")
    if not members:
        raise EnvLockError(f"env grouping: group {name!r} has no envs")
    return name, members


@dataclass(frozen=True)
class EnvGrouping:
    """Which envs share one env: `groups` maps a group's name, which names its lock, to its member envs.

    An env in no group is its own group. Read the packaged file with `parse`; `resolve` turns a backend's declared
    env into its group's.
    """

    groups: Mapping[str, tuple[str, ...]]

    @classmethod
    def parse(cls, text: str) -> "EnvGrouping":
        """Read an `env-grouping@1` document: `groups`, a list of `{name, envs}`.

        Raises:
            EnvLockError: the format is another, a name is not lower-case letters, digits and hyphens, a group is
                empty or repeated, an env is in two groups, or a group's name is another group's member.
        """
        raw = load_yaml(text, "env grouping")
        if raw.get("format") != ENV_GROUPING_FORMAT or set(raw) != {"format", "groups"}:
            raise EnvLockError(f"env grouping: format is {raw.get('format')!r}, not {ENV_GROUPING_FORMAT!r}")
        groups: dict[str, tuple[str, ...]] = {}
        owner: dict[str, str] = {}
        for entry in raw["groups"]:
            name, members = _group_entry(entry)
            if name in groups:
                raise EnvLockError(f"env grouping: group {name!r} is listed twice")
            for member in members:
                if member in owner:
                    raise EnvLockError(f"env grouping: env {member!r} is in more than one group")
                owner[member] = name
            groups[name] = members
        for name in groups:
            if owner.get(name, name) != name:
                raise EnvLockError(f"env grouping: group {name!r} shadows the env of that name in {owner[name]!r}")
        return cls(groups)

    def group_of(self, name: str) -> str:
        """Return the group env `name` belongs to: its own name when it is in none."""
        return next((g for g, members in self.groups.items() if name in members), name)

    def resolve(self, env: Env) -> Env:
        """Return `env` as its group's env of the same kind; a host env is unchanged."""
        if env.name is None:
            return env
        return env.model_copy(update={"name": self.group_of(env.name)})


def union_inputs(name: str, members: Sequence[LockInputs]) -> LockInputs:
    """Return the inputs of the env `name` that holds every requirement of `members`.

    The upload cutoff is the latest of the members'.

    Raises:
        EnvLockError: the members differ in Python or CUDA ceiling, so no one env serves them.
    """
    if len({e.python for e in members}) > 1:
        raise EnvLockError(f"python differs: {sorted({e.python for e in members})}")
    if len({e.max_cuda for e in members}) > 1:
        raise EnvLockError(f"max_cuda differs: {sorted({str(e.max_cuda) for e in members})}")
    if len({frozenset(_normalize(x) for x in e.excluded) for e in members}) > 1:
        raise EnvLockError(
            "excluded differs: a distribution left out of one member's lock may be another's requirement"
        )
    return replace(
        members[0],
        name=name,
        requirements=tuple(dict.fromkeys(r for e in members for r in e.requirements)),
        exclude_newer=max(e.exclude_newer for e in members),
    )


def grouped_inputs(inputs: Mapping[str, LockInputs], grouping: EnvGrouping) -> dict[str, LockInputs]:
    """Return the lock inputs of each group of `grouping` over `inputs`, and of each env in no group, by group name.

    Raises:
        EnvLockError: a group names an env `inputs` lacks, is named like an env it does not hold, or its members
            cannot share one env (`union_inputs`).
    """
    grouped = {m for members in grouping.groups.values() for m in members}
    if missing := sorted(grouped - set(inputs)):
        raise EnvLockError(f"env grouping names {missing}, which have no lock inputs")
    if clash := sorted(g for g, members in grouping.groups.items() if g in inputs and g not in members):
        raise EnvLockError(f"groups {clash} are named like envs they do not hold, and would replace those envs' locks")
    out = {name: i for name, i in inputs.items() if name not in grouped}
    for group, members in grouping.groups.items():
        try:
            out[group] = union_inputs(group, [inputs[m] for m in members])
        except EnvLockError as error:
            raise EnvLockError(f"group {group!r}: {error}") from error
    return out


def lock_digest(inputs: LockInputs) -> str:
    """Return the digest of `inputs`, tagged `LOCK_DIGEST_TAG`; the env's name is not part of it."""
    return identity_digest(
        LOCK_DIGEST_TAG,
        {
            "requirements": list(inputs.requirements),
            "base": list(inputs.base),
            "quarantined": list(inputs.quarantined),
            "python": inputs.python,
            "exclude_newer": inputs.exclude_newer,
            "max_cuda": list(inputs.max_cuda) if inputs.max_cuda else None,
            "exclude": sorted(_normalize(n) for n in inputs.excluded),
        },
    )


def lock_identity_digest(path: Path) -> tuple[str, str]:
    """Return `(tag, digest)` from the `# identity-digest:` header of the lock at `path`.

    Raises:
        EnvLockError: the lock has no such line, or it is not `<tag> <64 hex>`.
    """
    for line in Path(path).read_text("utf-8").splitlines():
        if not line.startswith("#"):
            break
        if line.startswith("# identity-digest:"):
            found = re.fullmatch(r"\s*(\S+) ([0-9a-f]{64})\s*", line.partition(":")[2])
            if found:
                return found[1], found[2]
            break
    raise EnvLockError(f"lock {path} has no `# identity-digest: <tag> <sha256>` header line")


def host_lock_gaps(lock: Path, requirements: Sequence[str]) -> list[str]:
    """Return the `requirements` the `uv.lock` at `lock` does not cover.

    A requirement whose marker is false on this host is skipped. Any other is covered when its distribution is a
    locked package at a version its specifier admits (pre-releases included) and, for each extra it names, the
    package's locked optional dependencies for that extra are locked too. A requirement naming a URL is never covered.

    Raises:
        EnvLockError: a requirement is not a valid requirement string.
    """
    packages: dict[str, dict[str, Any]] = {
        _normalize(str(p["name"])): p for p in tomllib.loads(Path(lock).read_text("utf-8")).get("package", [])
    }
    gaps = []
    for text in requirements:
        try:
            req = Requirement(text)
        except InvalidRequirement as err:
            raise EnvLockError(f"invalid requirement {text!r}: {err}") from err
        if req.marker is not None and not req.marker.evaluate():
            continue
        package = packages.get(_normalize(req.name))
        covered = (
            package is not None and req.url is None and req.specifier.contains(package["version"], prereleases=True)
        )
        if covered and package is not None:
            extras = package.get("optional-dependencies", {})
            covered = all(
                extra in extras and all(_normalize(d["name"]) in packages for d in extras[extra])
                for extra in req.extras
            )
        if not covered:
            gaps.append(text)
    return gaps


def _requirements_digest(requirements: Sequence[str]) -> str:
    """Return the `wheel-set@1` digest of each requirement's installed `[name, version]`, for a lockless host env."""
    pairs = sorted(
        [_normalize(Requirement(t).name), importlib.metadata.version(Requirement(t).name)]
        for t in requirements
        if not (Requirement(t).marker and not Requirement(t).marker.evaluate())  # type: ignore[union-attr]
    )
    return identity_digest(WHEEL_SET_TAG, pairs)


def installed_gaps(requirements: Sequence[str]) -> list[str]:
    """Return the `requirements` the installed distributions do not satisfy.

    A requirement whose marker is false on this host is skipped; any other needs its distribution installed at a version
    its specifier admits (pre-releases included). A requirement naming a URL is never satisfied.

    Raises:
        EnvLockError: a requirement is not a valid requirement string.
    """
    gaps = []
    for text in requirements:
        try:
            req = Requirement(text)
        except InvalidRequirement as err:
            raise EnvLockError(f"invalid requirement {text!r}: {err}") from err
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            version = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            gaps.append(text)
            continue
        if req.url is not None or not req.specifier.contains(version, prereleases=True):
            gaps.append(text)
    return gaps


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _torch_family(name: str) -> bool:
    return name in TORCH_PACKAGES or name.startswith(_TORCH_VARIANTS)


def _pip_compile(uv: Uv, in_file: Path, python: str, flags: Sequence[str]) -> str:
    args = [
        "pip", "compile", str(in_file), "--universal", "--python-version", python,
        "--python-preference", PYTHON_PREFERENCE, "--no-header", "--quiet", "--color", "never", "--no-sources",
        *flags,
    ]  # fmt: skip
    return _check(uv(*args), f"compile {in_file.name}").stdout


def _resolved(annotated: str) -> dict[str, tuple[str, set[str]]]:
    out: dict[str, tuple[str, set[str]]] = {}
    for line in annotated.splitlines():
        match = _LOCK_LINE.match(line)
        if not match:
            continue
        name = _normalize(match[1])
        via = _VIA.search(line)
        parents = {_normalize(p.strip()) for p in via[1].split(",")} if via else set()
        out[name] = (out[name][0], out[name][1] | parents) if name in out else (match[4], parents)
    return out


def lock_pins(text: str) -> dict[str, str]:
    """Return the ``normalised name -> version`` pins of lock text; markers, hashes and comments are not read."""
    return {_normalize(m[1]): m[4] for line in text.splitlines() if (m := _LOCK_LINE.match(line))}


def _torch_only(packages: dict[str, tuple[str, set[str]]]) -> list[str]:
    """Names left out of a lock body: torch, torchaudio, torchvision, what only they pull in, and triton under torch."""
    family = {n for n in packages if n in TORCH_PACKAGES}
    grew = True
    while grew:
        grew = False
        for name, (_, parents) in packages.items():
            if name not in family and parents and parents <= family:
                family.add(name)
                grew = True
    triton = {
        n
        for n, (_, parents) in packages.items()
        if n.startswith(("triton", "pytorch-triton")) and parents & TORCH_PACKAGES
    }
    return sorted({n for n in family if _torch_family(n)} | triton)


def _top_cuda_tag(max_cuda: tuple[int, int] | None) -> str:
    ceiling = max_cuda or DEFAULT_MAX_CUDA
    return next((tag for tag, version in CUDA_INDEXES.items() if version <= ceiling), "cpu")


def _wheel_on_index(  # noqa: PLR0913 - the pinned package, its target and the request bound
    package: str, version: str, tag: str, python: str, platform_parts: tuple[str, ...], timeout_s: float
) -> bool:
    url = f"{PYTORCH_INDEX_BASE}/{tag}/{package}/"
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310 - fixed https URL
        wheels = re.findall(r">([^<>]+\.whl)<", response.read().decode())
    cp = "cp" + python.replace(".", "")
    prefixes = (f"{package}-{version}-", f"{package}-{version}%2B", f"{package}-{version}+")
    return any(w.startswith(prefixes) and f"-{cp}-" in w and all(p in w for p in platform_parts) for w in wheels)


def compile_lock(  # noqa: PLR0913 - the inputs, then keyword-only checks, bounds and seams
    inputs: LockInputs,
    *,
    check_torch_index: bool = True,
    max_steps: int = 12,
    uv: Uv | None = None,
    timeout_s: float | None = None,
) -> str:
    """Return a lock's full text: `uv pip compile --universal --generate-hashes` under a header.

    Needs network. When the resolution pins `torch`, the versions of it, `torchaudio` and `torchvision` must be served
    by the top CUDA index and the CPU index on Linux x86_64 and by the CPU index on macOS arm64; otherwise `torch` is
    bounded below the rejected version and the resolution repeated, up to `max_steps` times. `torch`, `torchaudio`,
    `torchvision`, the CUDA packages only they pull in and `inputs.excluded` are left out of the body; the builder
    installs the header's pins from the PyTorch index. uv runs with `--python-preference only-managed`.

    Args:
        inputs: What the lock is compiled from.
        check_torch_index: Whether to check the PyTorch indexes (needs network).
        max_steps: How many times `torch` may be bounded down.
        uv: The `uv` command; `Uv.find()` when None.
        timeout_s: Seconds one request to a PyTorch index may take; the packaged profile's `timeouts.fetch_s` when None.

    Raises:
        EnvLockError: no torch within the requirements is served on every index.
        RuntimeError: `uv pip compile` failed; the message carries uv's stderr.
    """
    uv = uv or Uv.find()
    if timeout_s is None:
        from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - profiles import this module

        timeout_s = ExecutionProfile.packaged().timeouts.fetch_s
    python, name = inputs.python, inputs.name
    tag = _top_cuda_tag(inputs.max_cuda)
    targets = [(tag, _LINUX_X86_64), ("cpu", _LINUX_X86_64), ("cpu", _MACOS_ARM64)]
    with tempfile.TemporaryDirectory(prefix=f"env-lock-{name}-") as tmp:
        work = Path(tmp)
        in_file, constraints = work / "requirements.in", work / "constraints.txt"
        in_file.write_text("\n".join([*inputs.requirements, *inputs.base]) + "\n")
        extra: list[str] = []
        notes: list[str] = []
        flags = ["--constraint", str(constraints), "--exclude-newer", inputs.exclude_newer]
        for _ in range(max_steps):
            constraints.write_text("\n".join([*inputs.quarantined, *extra]) + "\n")
            packages = _resolved(_pip_compile(uv, in_file, python, [*flags, "--annotation-style", "line"]))
            pins = tuple(f"{p}=={packages[p][0]}" for p in sorted(TORCH_PACKAGES) if p in packages)
            if not pins or not check_torch_index:
                break
            missing = [
                f"{pin} on {t}/{plat}"
                for pin in pins
                for t, plat in targets
                if not _wheel_on_index(pin.partition("==")[0], pin.partition("==")[2], t, python, plat, timeout_s)
            ]
            if not missing:
                break
            if "torch" not in packages:
                raise EnvLockError(f"{name!r}: torchaudio without torch is not served: {missing}")
            notes.append(f"torch {packages['torch'][0]} skipped: not served as " + "; ".join(missing))
            extra.append(f"torch<{packages['torch'][0]}")
        else:
            raise EnvLockError(f"{name!r}: no torch within the requirements is served on every index: {notes}")
        no_emit = [*(_torch_only(packages) if pins else ()), *sorted(_normalize(n) for n in inputs.excluded)]
        skip = [a for n in no_emit for a in ("--no-emit-package", n)]
        body = _pip_compile(uv, in_file, python, [*flags, "--generate-hashes", *skip])
    header = [
        f"# senselab env lock: {name}",
        f"# identity-digest: {LOCK_DIGEST_TAG} {lock_digest(inputs)}",
        f"# python: {python}",
        f"# torch: {' '.join(pins) if pins else 'none'}",
        f"# torch-index: {tag if pins else 'none'}",
        f"# exclude-newer: {inputs.exclude_newer}",
        f"# uv: {_check(uv('--version'), 'report its version').stdout.strip()}",
        *([f"# exclude: {' '.join(sorted(_normalize(n) for n in inputs.excluded))}"] if inputs.excluded else []),
        *(f"# note: {note}" for note in notes),
    ]
    return "\n".join(header) + "\n" + body


__all__ = [
    "CPU_INDEX",
    "CUDA_INDEXES",
    "DEFAULT_MAX_CUDA",
    "ENV_GROUPING_FORMAT",
    "ENV_RECORD_FORMAT",
    "LOCK_DIGEST_TAG",
    "LOCK_INPUTS_FORMAT",
    "PYTHON_PREFERENCE",
    "CudaCompatibilityError",
    "EnvGrouping",
    "EnvHandle",
    "EnvLock",
    "EnvLockError",
    "EnvRecord",
    "HostLockLacksBackend",
    "LockInputs",
    "ManagedPythonMissing",
    "TorchIndex",
    "Uv",
    "compile_lock",
    "current_env",
    "ensure_env",
    "host_lock_gaps",
    "grouped_inputs",
    "installed_gaps",
    "lock_digest",
    "lock_identity_digest",
    "pick_torch_index",
    "read_lock_inputs",
    "torch_build",
    "union_inputs",
    "without_userinfo",
]
