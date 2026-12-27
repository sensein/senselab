"""The builds of locked envs under a root: their records, which one a host uses, and why the others do not serve."""

import contextlib
import errno
import functools
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from pydantic import ValidationError

from senselab_core.kernel.formats import FormatTag, Formatted

logger = logging.getLogger("senselab")

ENV_RECORD_FORMAT = "env-record@1.0"
PIXI_PREFIX = Path(".pixi") / "envs" / "default"
UNFIT = frozenset(
    {errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.ENOEXEC, getattr(errno, "EBADARCH", errno.ENOEXEC)}
)
"""The errors that say an interpreter does not run on this host: it is missing, not executable or of a wrong format."""


class EnvDoesNotRun(RuntimeError):
    """The interpreter of an env that was just built does not run on this host; the build is not published."""


class EnvRootNotWritable(RuntimeError):
    """An env must be built and its root cannot be written."""


class EnvRecord(Formatted):
    """One build of an env under a root, at `<root>/<directory>.json`."""

    format: FormatTag = ENV_RECORD_FORMAT
    directory: str
    lock_sha: str
    torch_index: str | None
    python_version: str
    wheel_set: str


def find_build(
    root: Path, stem: str, wanted: tuple[str, str | None], try_s: float | None
) -> tuple[EnvRecord | None, list[str]]:
    """Return the newest build of `stem` for the lock and torch index `wanted` to use, and why newer ones do not serve.

    A build serves when its directory is there and, unless `try_s` is None, its interpreter runs here. When it
    is None and several could serve, a warning names them. The builds of another lock are not named.
    """
    try:
        paths = _newest_first(root, re.compile(rf"{re.escape(stem)}-[0-9a-f]{{32}}\.json"))
    except FileNotFoundError:
        return None, []
    except OSError as err:
        return None, [f"{root} cannot be read ({err.strerror})"]
    unfit: list[str] = []
    serving: list[EnvRecord] = []
    for path in paths:
        try:
            record = EnvRecord.model_validate_json(path.read_bytes())
        except (OSError, ValidationError) as err:
            unfit.append(f"the record {path.name} is unreadable ({err})")
            continue
        if (record.lock_sha, record.torch_index) != wanted:
            continue
        if (why := _unfit(root, path, record, try_s)) is not None:
            unfit.append(why)
            continue
        serving.append(record)
        if try_s is not None:
            break
    if len(serving) > 1:
        _say_untried(root, stem, tuple(record.directory for record in serving))
    return (serving[0] if serving else None), unfit


def _unfit(root: Path, path: Path, record: EnvRecord, try_s: float | None) -> str | None:
    """Return why the build that `record` at `path` publishes does not serve, None when it does."""
    directory = root / record.directory
    if record.directory != path.stem:
        return f"the record {path.name} names {record.directory!r}, not its own build"
    if not directory.is_dir():
        return f"the build {directory} is gone"
    if try_s is not None and (fault := _fault(python_of(directory), try_s)) is not None:
        return f"the interpreter of the build {directory} does not run on this host: {fault.splitlines()[0]}"
    return None


@functools.cache
def _say_untried(root: Path, stem: str, builds: tuple[str, ...]) -> None:
    """Warn, once per process, that the first of `builds` is used untried and may be of another host."""
    logger.warning(
        "env %s has %d builds in %s and none is tried, as its workers run on other hosts: the newest, %s, is used and "
        "not %s. If a local run built it for itself, the workers may lack its interpreter: give local and cluster runs "
        "`env_roots` of their own",
        stem,
        len(builds),
        root,
        builds[0],
        ", ".join(builds[1:]),
    )


def _newest_first(root: Path, named: re.Pattern[str]) -> list[Path]:
    """Return the files of `root` that are `named`, the last written first; one that goes away meanwhile is left out."""
    found = []
    for path in root.iterdir():
        if named.fullmatch(path.name):
            with contextlib.suppress(FileNotFoundError):
                found.append((path.stat().st_mtime_ns, path.name, path))
    return [path for _, _, path in sorted(found, reverse=True)]


def _fault(python: Path, try_s: float) -> str | None:
    """Return why `python` does not run on this host; None when it runs or that is not known."""
    try:
        python.stat()
        _run_once(python, try_s)
    except subprocess.CalledProcessError as err:
        return str(err.stderr).strip() or f"{python} exited with {err.returncode} and no message"
    except OSError as err:
        if err.errno in UNFIT:
            return f"{os.path.realpath(python)}: {err.strerror}"
        logger.warning("%s could not be tried (%s); it is used all the same", python, err.strerror)
    return None


@functools.cache
def _run_once(python: Path, try_s: float) -> None:
    """Run `python`, once per process when it exits well or has not answered within `try_s` seconds.

    A failure is raised, and it is run again next time.
    """
    try:
        subprocess.run(
            [str(python), "-I", "-c", ""], capture_output=True, text=True, errors="replace", check=True, timeout=try_s
        )
    except subprocess.TimeoutExpired:
        logger.warning("%s did not answer within %s s; it is used all the same", python, try_s)


@contextlib.contextmanager
def writing(root: Path, stem: str, unfit: Sequence[str]) -> Iterator[None]:
    """Raise `EnvRootNotWritable` for a write to `root` that this user or its file system does not permit."""
    try:
        yield
    except OSError as err:
        if err.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        raise EnvRootNotWritable(
            f"env {stem} must be built and {root} cannot be written ({err.strerror}): "
            f"{'; '.join(unfit) or 'it holds no build of it'}. Build it from a host that can write there, or set the "
            "execution profile's `env_roots` to a directory of your own"
        ) from err


def check_runs(directory: Path, stem: str, try_s: float | None) -> None:
    """Remove the new build in `directory` and raise `EnvDoesNotRun` when its interpreter does not run here."""
    fault = None if try_s is None else _fault(python_of(directory), try_s)
    if fault is not None:
        shutil.rmtree(directory, ignore_errors=True)
        left = f"; {directory} could not be removed" if directory.exists() else ""
        raise EnvDoesNotRun(f"env {stem} was built, but its interpreter does not run on this host: {fault}{left}")


def prefix_of(directory: Path) -> Path:
    """Return the prefix of a build: the pixi prefix it holds, else the venv it is."""
    pixi = directory / PIXI_PREFIX
    return pixi if pixi.is_dir() else directory


def python_of(directory: Path) -> Path:
    """Return the interpreter of a build."""
    return prefix_of(directory) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


__all__ = [
    "ENV_RECORD_FORMAT",
    "PIXI_PREFIX",
    "EnvDoesNotRun",
    "EnvRecord",
    "EnvRootNotWritable",
    "check_runs",
    "find_build",
    "prefix_of",
    "python_of",
    "writing",
]
