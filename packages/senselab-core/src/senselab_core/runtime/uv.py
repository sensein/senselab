"""The `uv` command line env builds run through, and how it waits for a lock another install holds (`UvPolicy`)."""

import contextlib
import functools
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field

from senselab_core.kernel._base import Frozen
from senselab_core.runtime.storage import load_policy_values

logger = logging.getLogger("senselab")

UV_FORMAT = "uv@1.0"
"""The format tag of `data/uv.yaml`."""
WAIT_TIMER = "senselab-wait"
"""The name of the thread that says that a build waits."""
_LOCK_WAIT = re.compile(r"Waiting to acquire \w+ lock for `([^`]+)` at `([^`]+)`")
_LOCK_TAKEN = re.compile(r"Acquired \w+ lock for `([^`]+)`")
_LOCK_TRACE = re.compile(r"TRACE (?:Checking|Acquired|Released) .*lock ")
_LOCK_TIMEOUT = re.compile(r"Timeout \((\d+)s\) when waiting for lock on `[^`]*` at `([^`]+)`")
_DOWNLOAD = re.compile(r"Failed to download `([^`]+)`")


class UvPolicy(Frozen):
    """How env builds wait for another install.

    Attributes:
        lock_wait_s: Whole seconds uv waits for a lock on its cache where `UV_LOCK_TIMEOUT` gives none.
        say_after_s: Seconds a build waits for another process before the log says so.
    """

    lock_wait_s: Annotated[int, Field(strict=True, gt=0)]
    say_after_s: Annotated[float, Field(ge=0)]

    @classmethod
    @functools.cache
    def load_default(cls) -> "UvPolicy":
        """Return the policy in `data/uv.yaml`.

        Raises:
            ValueError: the file lacks the format or does not validate.
        """
        return cls.model_validate(load_policy_values("senselab_core.runtime", "uv.yaml", UV_FORMAT))


class UvLockTimeout(RuntimeError):
    """uv gave up waiting for a lock that another process holds on its cache; uv's own text is the cause.

    Attributes:
        package: What uv was to download, None when it named nothing.
        lock: The lock, by the last two parts of its path (`_lock_name`).
        waited_s: The seconds uv waited.
    """

    def __init__(self, package: str | None, lock: str, waited_s: int) -> None:
        """Name the package, the lock and the wait, and say what to do."""
        super().__init__(
            f"uv waited {waited_s} s for the lock {lock} of its cache{f' to download {package}' if package else ''}; "
            "another install is probably still running. Run again when it has ended, or set UV_LOCK_TIMEOUT to more "
            "seconds"
        )
        self.package, self.lock, self.waited_s = package, lock, waited_s


def lock_wait_s() -> int:
    """Return the seconds uv waits for a lock: the user's `UV_LOCK_TIMEOUT` when it is a number uv reads."""
    given = os.environ.get("UV_LOCK_TIMEOUT", "")
    return int(given) if given.isdecimal() else UvPolicy.load_default().lock_wait_s


def _lock_name(path: str) -> str:
    """Return the last two parts of a lock's path, which name the package and its wheel, and no home directory."""
    return "/".join(Path(path).parts[-2:])


@contextlib.contextmanager
def said_if_long(message: Callable[[], str]) -> Iterator[None]:
    """Log `message()` once if the block lasts `UvPolicy.say_after_s`, and never after it."""
    timer = threading.Timer(UvPolicy.load_default().say_after_s, lambda: logger.warning("%s", message()))
    timer.name, timer.daemon = WAIT_TIMER, True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()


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
        """Run `uv <args>`, capturing its output; the caller reads `returncode`.

        uv waits `lock_wait_s()` for a lock on its cache, and the log names the locks once it has waited long. That
        is read from uv's trace of its locks, which is left out of `stderr`; with a `RUST_LOG` of the user nothing is.
        """
        env = {"RUST_LOG": "uv_fs=trace", **os.environ, "UV_LOCK_TIMEOUT": str(lock_wait_s())}
        traced = "RUST_LOG" not in os.environ
        waiting: dict[str, str] = {}
        kept: list[str] = []

        def message() -> str:
            locks = ", ".join(sorted(waiting.copy().values()))
            return f"uv is waiting for another install to release its cache locks: {locks}"

        with (
            tempfile.TemporaryFile("w+") as stdout,
            subprocess.Popen([*self.command, *args], stdout=stdout, stderr=subprocess.PIPE, text=True, env=env) as uv,
            contextlib.ExitStack() as wait,
        ):
            assert uv.stderr is not None
            try:
                for line in uv.stderr:
                    if found := _LOCK_WAIT.search(line):
                        first = not waiting
                        waiting[found[1]] = _lock_name(found[2])
                        if first:
                            wait.enter_context(said_if_long(message))
                    elif (found := _LOCK_TAKEN.search(line)) and found[1] in waiting:
                        if len(waiting) == 1:
                            wait.close()
                        del waiting[found[1]]
                    if not (traced and (_LOCK_WAIT.search(line) or _LOCK_TRACE.match(line))):
                        kept.append(line)
                uv.wait()
            except BaseException:
                uv.kill()
                raise
            stdout.seek(0)
            return subprocess.CompletedProcess([*self.command, *args], uv.returncode, stdout.read(), "".join(kept))


def check(result: subprocess.CompletedProcess[str], what: str, tool: str = "uv") -> subprocess.CompletedProcess[str]:
    """Return `result` of `tool`, asked to `what`, when it succeeded.

    Raises:
        UvLockTimeout: uv gave up waiting for a lock.
        RuntimeError: it failed otherwise; the message carries its stderr.
    """
    if result.returncode:
        failed = RuntimeError(f"{tool} could not {what} (exit {result.returncode}): {result.stderr.strip()}")
        if held := _LOCK_TIMEOUT.search(result.stderr):
            package = _DOWNLOAD.search(result.stderr)
            raise UvLockTimeout(package and package[1], _lock_name(held[2]), int(held[1])) from failed
        raise failed
    return result
