"""The host's GPUs hidden from a test: what a fake server or a probe reads is the same on every machine."""

import os
import shlex
import stat
from pathlib import Path
from typing import Protocol

BUSY_GPU = "0, GPU-00000000-0000-0000-0000-000000000000, 1024, 81920"
"""The `nvidia-smi --query-gpu` row of a card another job fills: index, uuid, free and total MiB."""


class EnvSetter(Protocol):
    """What sets a test's environment variables, as pytest's `monkeypatch` does."""

    def setenv(self, name: str, value: str) -> None:
        """Set `name` to `value` for the test."""


def hide_host_gpus(monkeypatch: EnvSetter, bin_dir: Path) -> None:
    """Give this process and its children no GPU, and an `nvidia-smi` under `bin_dir` that lists only a busy card.

    ``CUDA_VISIBLE_DEVICES`` is set empty; the `nvidia-smi` on ``PATH`` answers a ``--query-gpu`` with `BUSY_GPU` and
    any other query with nothing, so a path that still reads the host's devices fails on every machine alike.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    smi = bin_dir / "nvidia-smi"
    smi.write_text(
        '#!/bin/sh\ncase "$*" in *--query-gpu=*) echo ' + shlex.quote(BUSY_GPU) + " ;; esac\n", encoding="utf-8"
    )
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
