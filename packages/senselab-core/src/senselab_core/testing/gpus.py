"""The host's GPUs hidden from a test: what a fake server or a probe reads is the same on every machine."""

import os
import shlex
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

BUSY_GPU: Mapping[str, str] = {
    "index": "0",
    "uuid": "GPU-00000000-0000-0000-0000-000000000000",
    "name": "Busy GPU",
    "memory.total": "81920",
    "memory.free": "1024",
    "driver_version": "0.0",
    "compute_cap": "9.0",
}
"""The `nvidia-smi --query-gpu` fields of a card another job fills; the stub answers any query from these."""

IDLE_GPU: Mapping[str, str] = {**BUSY_GPU, "name": "Idle GPU", "memory.free": BUSY_GPU["memory.total"]}
"""The fields of a card nothing uses: all of its 80 GiB free."""


class EnvSetter(Protocol):
    """What sets a test's environment variables, as pytest's `monkeypatch` does."""

    def setenv(self, name: str, value: str) -> None:
        """Set `name` to `value` for the test."""


class Marked(Protocol):
    """A test item, as pytest's `request.node`."""

    def get_closest_marker(self, name: str) -> object | None:
        """The marker `name` on the item, or None."""


def _stub(fields: Mapping[str, str]) -> str:
    """An `nvidia-smi` script answering `--query-gpu=<a,b,...>` with those fields of `fields`, `[N/A]` for others."""
    cases = "".join(f"    {shlex.quote(k)}) v={shlex.quote(v)} ;;\n" for k, v in fields.items())
    return (
        "#!/bin/sh\n"
        'q=""\n'
        'for a in "$@"; do case "$a" in --query-gpu=*) q="${a#--query-gpu=}" ;; esac; done\n'
        '[ -n "$q" ] || exit 0\n'
        'out=""\n'
        "IFS=,\n"
        "for f in $q; do\n"
        '  case "$f" in\n'
        f"{cases}"
        '    *) v="[N/A]" ;;\n'
        "  esac\n"
        '  out="${out:+$out, }$v"\n'
        "done\n"
        'echo "$out"\n'
    )


def hide_host_gpus(
    monkeypatch: EnvSetter, bin_dir: Path, node: Marked, card: Mapping[str, str] = BUSY_GPU, visible: str = ""
) -> None:
    """Give this process and its children no GPU of the host, and an `nvidia-smi` in `bin_dir` that lists only `card`.

    ``CUDA_VISIBLE_DEVICES`` is set to `visible`, empty by default; the `nvidia-smi` on ``PATH`` answers a
    ``--query-gpu`` with `card`'s fields (`BUSY_GPU`'s by default) and any other query with nothing, so a path that
    still reads the host's devices fails on every machine alike. A test that starts a server on the card gives
    `IDLE_GPU` and ``"0"``. A test `node` marked ``gpu`` keeps the host's devices and nothing is set.
    """
    if node.get_closest_marker("gpu") is not None:
        return
    bin_dir.mkdir(parents=True, exist_ok=True)
    smi = bin_dir / "nvidia-smi"
    smi.write_text(_stub(card), encoding="utf-8")
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
