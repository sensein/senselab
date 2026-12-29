"""A run of an events pipeline on a silent video, its video steps done by a canned host worker in a pool."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any, cast

from api_test import _this_interpreter
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry
from senselab_core.kernel.pipeline import Pipeline
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import AVI_FPS, synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

_MODELS = resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8")
OPEN = Catalogue.load(_MODELS.replace("gated: true", "gated: false"))
"""The packaged models with none behind a sign-up: canned steps download no model, so no token is asked for."""


@contextmanager
def canned_steps(built: Pipeline, folder: Path, worker: str, canned: Mapping[str, dict[str, Any]]) -> Iterator[None]:
    """Run the steps of `built` in the block with a store in `folder`.

    `worker` is the module that does the steps `canned`, each with what its backend declares; the others keep theirs.
    """
    registry = Registry()
    for task in {n.task for n in built.graph().nodes if n.kind == "task"}:
        registry.add_task(REGISTRY.spec(task))
        backends = REGISTRY.backends(task)
        if task in canned:
            fixed: dict[str, Any] = {"devices": ("cpu",), "batch_invariant": True, "load_stub": {}, "worker": worker}
            fixed |= {"name": "canned", "version": "1", "stack": "pyav", "env": Env.host(), "task": task}
            backends = [BackendSpec(**{**fixed, **canned[task]})]
        for backend in backends:
            registry.add_backend(backend)
    previous = use_packaged(Packaged(OPEN, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=folder / "store"):
            yield
    finally:
        use_packaged(previous)


@contextmanager
def silent_recording(
    built: Pipeline, ports: tuple[str, ...], folder: Path, worker: str, canned: Mapping[str, dict[str, Any]]
) -> Iterator[tuple[Pipeline, Dataset]]:
    """Give `built` over records, with its outputs `ports`, and a record `a` of a silent video of two seconds.

    Its steps run as in `canned_steps`.
    """
    video = synth_video(folder / "recording.avi", frames=2 * AVI_FPS)
    pipeline = sl.Pipeline("recordings")
    found = pipeline.add(built, video=pipeline.map(pipeline.input("video", "list[Video]")))
    pipeline.output(**{port: getattr(found.out, port) for port in ports})
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])
    with canned_steps(built, folder, worker, canned):
        yield pipeline, records


def run_silent(
    built: Pipeline, ports: tuple[str, ...], folder: Path, worker: str, canned: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Run `built` as `silent_recording` gives it; return its outputs `ports`."""
    with silent_recording(built, ports, folder, worker, canned) as (pipeline, records):
        ran = sl.plan(pipeline, records).run()
        assert ran.wait(60).done
        results = ran.results()
    assert not results.failures, results.failures
    [(_, output)] = results
    assert isinstance(output, Output)
    return {port: from_wire_form(cast(dict[str, Any], output.outputs[port])) for port in ports}
