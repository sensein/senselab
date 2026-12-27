"""A video with no audio stream through a pipeline's demux, and the ports its `Absent` audio then reaches."""

from collections.abc import Mapping
from typing import Any

from senselab.multimodal.tasks.demux import pyav as demux_worker
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.graph import Graph, TaskNode
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import wire_form

VIDEO_ONLY = [
    {
        "kind": "video", "index": 0, "codec": "h264", "start_ns": 0, "duration_ns": None,
        "width": 16, "height": 16, "frame_rate": 25.0, "frames": None,
    }
]  # fmt: skip
"""What the container reader finds in a file with a video stream and no audio stream."""


def _never_decoded(*_: object) -> Any:  # noqa: ANN401 - the decoder's result, never given
    raise AssertionError("a video with no audio stream has nothing to decode")


def demuxed_silent(video: Video, params: Mapping[str, Any]) -> dict[str, Any]:
    """Return demux's outputs for `video` read as a file with no audio stream, under the node's `params`."""
    engine = demux_worker.PyAvEngine(lambda _source: VIDEO_ONLY, _never_decoded, lambda _source: [])
    item = {"id": "a", "inputs": {"video": wire_form(video)}}
    [result] = demux_worker.handle(demux_worker.State(engine), [item], {**params, "backend_params": {}})
    assert "outputs" in result, result.get("error")
    outputs: dict[str, Any] = result["outputs"]
    return outputs


def reached(graph: Graph, source: str = "demux.audio") -> dict[str, str]:
    """Return each input port an `Absent` at `source` reaches, with the absence mode its task declares for it.

    The absence goes on through a node whose port propagates it, from every output of that node; a port that accepts
    or fills it is reached and stops it.
    """
    nodes = {n.id: n for n in graph.nodes if isinstance(n, TaskNode)}
    found: dict[str, str] = {}
    frontier = [source]
    while frontier:
        at = frontier.pop()
        for edge in graph.edges:
            node, _, port = edge.target.partition(".")
            if edge.source != at or node not in nodes or edge.target in found:
                continue
            spec = REGISTRY.spec(nodes[node].task)
            found[edge.target] = spec.absent.get(port, "propagate")
            if found[edge.target] == "propagate":
                frontier.extend(f"{node}.{output}" for output in spec.outputs)
    return found
