"""Every Python snippet on the docs pages plans: calls and runs are planned over a temporary tree, never run."""

import re
import shutil
import wave
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy
import pytest
from senselab._api import facade
from senselab._api.call import ConfiguredTask
from senselab.reference import _site, _specs
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.planner import plan as real_plan
from senselab_core.testing.contracts import WIRE_INPUTS, _on_clock, contract_items
from senselab_core.testing.synth_video import write_avi

import senselab

FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
FILE = re.compile(r"""["']([\w./-]*?(?:\.(?:wav|flac|mp4|mkv|avi|csv|txt|json|rttm|md)|path/to/\w+))["']""")
VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", "/video")
HOST = HardwareInfo(
    cpu_count=64,
    memory_bytes=10**12,
    gpus=(GpuInfo(name="a100", memory_bytes=80 * 10**9, driver="570.0", compute_capability="8.0"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
"""A described host with a large GPU, so placement does not depend on the machine running the test."""


@cache
def _snippets() -> dict[str, str]:
    root = _specs.checkout_root()
    assert root is not None
    return {
        f"{page.path}#{n}": code for page in _site.pages(root) for n, code in enumerate(FENCE.findall(page.markdown))
    }


class _Called:
    """A single call's result: a sample value on each output port, on the clock of the call's inputs.

    An output declared `like` an input is that input, so it has its class.
    """

    def __init__(self, task: str, inputs: dict[str, Any], clock: str | None) -> None:
        spec = REGISTRY.spec(task)
        self.outputs: dict[str, Any] = {}
        for port, kind in spec.outputs.items():
            if port in spec.like:
                like = inputs[spec.like[port]]
                is_file = isinstance(like, (str, Path)) and Path(like).suffix in (".wav", ".flac")
                self.outputs[port] = _value(WIRE_INPUTS["Audio"]("a", port)) if is_file else like
                continue
            if kind not in WIRE_INPUTS:
                self.outputs[port] = _Result()
                continue
            wire = WIRE_INPUTS[kind]("a", port)
            if clock is not None and isinstance(wire, dict) and "anchor" not in wire:
                wire = _on_clock(wire, clock)
            self.outputs[port] = _value(wire)

    def __getattr__(self, name: str) -> "_Result":
        return _Result()


def _value(wire: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
    if isinstance(wire, list):
        return [_value(v) for v in wire]
    return from_wire_form(wire) if isinstance(wire, dict) and "format" in wire else wire


class _Result:
    """Stands for any result: attributes, items and calls give another, and it holds nothing to iterate."""

    def __getattr__(self, name: str) -> "_Result":
        return _Result()

    def __getitem__(self, key: object) -> "_Result":
        return _Result()

    def __call__(self, *args: object, **kwargs: object) -> "_Result":
        return _Result()

    def __iter__(self) -> Iterator["_Result"]:
        return iter(())


def _wav(path: Path) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes((8000 * numpy.sin(numpy.arange(16000) / 6)).astype("<i2").tobytes())


def _write(path: Path) -> None:
    """Write a small media or text file of the kind `path` names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(VIDEO_SUFFIXES):
        write_avi(path, frames=4)
    elif path.suffix in (".wav", ".flac", ""):
        _wav(path)
    else:
        path.write_text("{}\n", encoding="utf-8")


def _tree(root: Path, code: str) -> None:
    """Write every file `code` names, a plain folder of recordings and of videos, and a BIDS-like tree."""
    for name in FILE.findall(code):
        _write(root / name)
    for n in (1, 2):
        _write(root / "recordings" / f"clip{n}.wav")
        _write(root / "videos" / f"clip{n}.mp4")
        _write(root / "study" / f"sub-0{n}" / "audio" / f"sub-0{n}_task-read_audio.wav")
        _write(root / "study" / f"sub-0{n}" / "video" / f"sub-0{n}_task-read_video.mp4")


def _values(page: str) -> dict[str, Any]:
    """Return the values a task page's example names without defining them: what an earlier call returned."""
    name = page.removeprefix("tasks/").split(".html")[0]
    specs = [s for s in REGISTRY.tasks() if page.startswith("tasks/") and s.name == name]
    if not specs:
        return {}
    [item] = contract_items(specs[0], ids=("a",))

    return {port: _value(wire) for port, wire in item["inputs"].items()}


@pytest.fixture
def planned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace every run and call with its plan, in an empty directory and cache; return the plans made."""
    plans: list[Any] = []

    def plan_runtime(target: Any, dataset: Any = None, **kwargs: Any) -> Any:  # noqa: ANN401
        if dataset is not None:
            assert any(dataset.records()), "the snippet's dataset has no record"
        plans.append(real_plan(target, dataset, **{**kwargs, "hardware": HOST}))
        return plans[-1]

    def run(target: Any, dataset: Any = None, **kwargs: Any) -> _Result:  # noqa: ANN401
        facade.plan(target, dataset, **kwargs)
        return _Result()

    def call(task: ConfiguredTask, inputs: dict[str, Any]) -> _Called:
        bound = task._call(inputs)  # noqa: SLF001
        facade.plan(bound)
        values = {port: bind_input(port, task.spec.inputs[port], value)[1] for port, value in bound.inputs.items()}
        anchors = [getattr(v, "anchor", None) for v in values.values()]
        clocks = [a.clock_id for a in anchors if a is not None]
        return _Called(task.name, dict(bound.inputs), clocks[0] if clocks else None)

    def download(repo: str, filename: str, **kwargs: object) -> str:
        _write(tmp_path / "dataset" / filename)
        return str(tmp_path / "dataset" / filename)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(facade, "plan_runtime", plan_runtime)
    monkeypatch.setattr(facade, "run", run)
    monkeypatch.setattr(senselab, "run", run)
    monkeypatch.setattr(ConfiguredTask, "_run", call)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return plans


@pytest.mark.contract
@pytest.mark.parametrize("name", sorted(_snippets()))
def test_each_python_snippet_on_a_page_plans(name: str, tmp_path: Path, planned: list[Any]) -> None:
    """A snippet runs as written up to planning: its paths, dataset, calls, params and graph are accepted."""
    code = _snippets()[name]
    _tree(tmp_path, code)
    exec(compile(code, name, "exec"), _values(name.split("#", maxsplit=1)[0]))  # noqa: S102 - the pages' own snippets
    assert planned, "the snippet plans nothing"
    shutil.rmtree(tmp_path / "cache", ignore_errors=True)
