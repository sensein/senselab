"""A job whose output video is a blob in the store: its entry names the blob, and reuse needs the blob there."""

from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import packaged, registry
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import read_events
from senselab_core.runtime.execution.portable import BLOBS, ENCODING, JOB
from senselab_core.runtime.execution.run import start
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE, entry_contexts, served

pytestmark = pytest.mark.contract

TASK = TaskSpec(
    name="video_blob_reuse_test.encode",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"video": "Video"},
    params=TaskParams,
)


def _run(tmp_path: Path) -> tuple[list[str], list[Any], list[Path]]:
    """Run two texts through the video backend; return the event kinds so far, the contexts and the blobs."""
    found = registry(TASK, worker="backends.video_backend_fixture")
    with packaged(found, tmp_path / "cache"), served(tmp_path, POOL_PROFILE) as (session, _pool):
        graph = Graph(
            inputs={"text": "list[json]"},
            nodes=(TaskNode(id="a", task=TASK.name, task_version="1"),),
            edges=(Edge(source="input.text", target="a.text", kind="map"),),
            outputs={"video": "a.video"},
        )
        rows = [Record(id=f"r{i}", inputs={"text": ValueInput(value=t)}) for i, t in enumerate(["a", "b"])]
        placed = plan(graph, RecordSet(rows), config=RunConfig(), execution=POOL_PROFILE)
        values = {bind_input("x", "json", t)[0]: t for t in ["a", "b"]}
        run = start(placed, session, values=values)
        assert run.wait(timeout=180).done
        kinds = sorted(e.kind for e in read_events(run.run_dir) if e.kind in {"finished", "cache_hit", "failed"})
        contexts = entry_contexts(run)
        blobs = sorted((Path(run.store().path) / "sidecars" / "blobs@1").glob("*/*.mp4"))
    return list(map(str, kinds)), contexts, blobs


def test_a_job_whose_blob_is_gone_or_truncated_is_run_again(tmp_path: Path) -> None:
    """Reuse serves an untouched entry, and a blob deleted or cut short makes its job a miss that is recomputed."""
    kinds, contexts, blobs = _run(tmp_path)
    assert kinds == ["finished", "finished"] and len(blobs) == 2
    assert all(c[JOB][ENCODING] == [{"mode": "encode", "encoder": "fx"}] for c in contexts)
    named = sorted(b["blob"] for c in contexts for b in c[JOB][BLOBS])
    assert named == sorted(f"{p.parent.name}/{p.name}" for p in blobs)
    assert _run(tmp_path)[0] == ["cache_hit", "cache_hit", "finished", "finished"]
    blobs[0].unlink()
    blobs[1].chmod(0o644)
    blobs[1].write_bytes(b"cut")
    kinds, _, again = _run(tmp_path)
    assert kinds == ["cache_hit"] * 2 + ["finished"] * 4
    assert [p.read_bytes()[:9] for p in again] == [b"video of "] * 2
