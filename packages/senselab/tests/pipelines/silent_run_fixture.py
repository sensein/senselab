"""A run of an events pipeline on a silent video, its video steps done by a canned host worker in a pool."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from api_test import _this_interpreter
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry
from senselab_core.kernel.pipeline import Pipeline
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import AVI_FPS, synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl


def run_silent(
    built: Pipeline, ports: tuple[str, ...], folder: Path, worker: str, canned: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Run `built` on a silent video of two seconds in a pool; return its outputs `ports`.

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
    video = synth_video(folder / "recording.avi", frames=2 * AVI_FPS)
    pipeline = sl.Pipeline("recordings")
    found = pipeline.add(built, video=pipeline.map(pipeline.input("video", "list[Video]")))
    pipeline.output(**{port: getattr(found.out, port) for port in ports})
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=folder / "store"):
            ran = sl.plan(pipeline, records).run()
            assert ran.wait(60).done
            results = ran.results()
    finally:
        use_packaged(previous)
    assert not results.failures, results.failures
    [(_, output)] = results
    assert isinstance(output, Output)
    return {port: from_wire_form(cast(dict[str, Any], output.outputs[port])) for port in ports}
