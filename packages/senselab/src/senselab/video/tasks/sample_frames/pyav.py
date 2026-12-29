"""Worker of backend `pyav` of `video.sample_frames`: one `intervals@3.0` wire form per `video@3.0` item, or its fault.

`load` takes `{"stub": True}` for the stub frame reader or `{}` for PyAV. The video is decoded once, holding one frame
and one reduced frame. Imports are stdlib, numpy, `senselab_worker` and the frame reader; `av` loads when a container
is first read.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.item_faults import per_item
from senselab.multimodal.frame_notes import counted, covered, noted
from senselab.multimodal.frames import PyAvFrames, Regular, StubFrames, Taken, Timeline, load, near_misses
from senselab.signal.tasks.windowing import seconds_ns
from senselab.video.tasks.rows import rows_wire

__all__ = ["WORKER_MODULE", "handle", "load"]
WORKER_MODULE = "senselab.video.tasks.sample_frames.pyav"
BACKEND = "pyav"
INTERVAL = "interval"
SCENE_CUT = "scene_cut"
COLUMNS = (("histogram_distance", "1"),)
ROUNDING_NS = 1000  # invariant: a frame this close before it is due is compared: container ticks round by less
LEVELS = 256  # invariant: the levels of an 8-bit channel
L1_MAX = 2.0  # invariant: the largest L1 distance between two distributions


def histograms(image: numpy.ndarray, bins: int) -> numpy.ndarray:
    """Return the normalised colour histogram of each channel of an RGB `uint8` image, `(3, bins)`."""
    levels = image.reshape(-1, image.shape[-1]) // (LEVELS // bins)
    counts = numpy.stack([numpy.bincount(c, minlength=bins) for c in levels.T])
    return counts / levels.shape[0]


def distance(a: numpy.ndarray, b: numpy.ndarray) -> float:
    """Return half the L1 distance between two images' `histograms`, averaged over channels: 0 same, 1 disjoint."""
    return float((numpy.abs(a - b).sum(axis=1) / L1_MAX).mean())


@dataclass
class Sampler:
    """Chooses frames in one pass: `see` takes each frame in order, `kept` holds `(index, label, distance)` of each.

    `chosen` holds `(index, instant)` of the regular ones and `seen` how many frames were looked at.
    """

    fps: Fraction
    scene_threshold: float
    max_frames: int | None
    compare_ns: int
    gap_ns: int
    size: tuple[int, int]
    bins: int
    kept: list[tuple[int, str, float]] = field(default_factory=list)
    chosen: list[tuple[int, int]] = field(default_factory=list)
    seen: int = 0
    regular: Regular = field(init=False)
    _next_compare: int = 0
    _last_kept: int | None = None
    _previous: numpy.ndarray | None = None

    def __post_init__(self) -> None:
        """Start at instant 0, the video's zero."""
        self.regular = Regular(self.fps)

    @classmethod
    def of(cls, params: Mapping[str, Any]) -> "Sampler":
        """Return the sampler the task's `params` describe."""
        return cls(
            fps=1 / Fraction(str(params["interval_s"])),
            scene_threshold=params["scene_threshold"],
            max_frames=params["max_frames"],
            compare_ns=round(NS_PER_S / Fraction(params["analysis_fps"])),
            gap_ns=seconds_ns(params["min_scene_gap_s"]),
            size=tuple(params["comparison"]["size"]),
            bins=int(params["comparison"]["bins"]),
        )

    def see(self, index: int, t_ns: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401 - a decoded frame
        """Take the frame that reads `t_ns`, by up to `early_ns` before its instant.

        False once the frame after the last wanted one has been seen.
        """
        if self.max_frames is not None and len(self.kept) == self.max_frames:
            return False
        self.seen = index + 1
        found = self._distance(t_ns, frame)
        if (instant := self.regular.takes(t_ns, early_ns)) is not None:
            self.chosen.append((index, instant))
            self._keep(index, t_ns, INTERVAL, found)
        elif self._is_cut(t_ns, found):
            self._keep(index, t_ns, SCENE_CUT, found)
        return True

    def note(self, line: Timeline) -> dict[str, Any]:
        """Return the note of the regular instants without a frame of their own, and of the time looked at."""
        at, early = numpy.array(self.chosen, dtype=numpy.int64), line.early_ns
        whole = self.regular.reached(line.end_ns, early) if self.seen == line.times_ns.size else 0
        near = near_misses(line.times_ns.tolist(), self.chosen, self.fps, early)
        counts, spans = counted(line, Taken(at[:, 0], at[:, 1], whole, *near), self.fps, 0)
        time, where = covered(line, 0, self.seen - 1)
        return validation(BACKEND, counts | time, spans | where)

    def _keep(self, index: int, t_ns: int, label: str, found: float) -> None:
        self.kept.append((index, label, found))
        self._last_kept = t_ns

    def _is_cut(self, t_ns: int, found: float) -> bool:
        far_enough = self._last_kept is None or t_ns - self._last_kept >= self.gap_ns
        return found > self.scene_threshold and far_enough

    def _distance(self, t_ns: int, frame: Any) -> float:  # noqa: ANN401 - a decoded frame
        """Return the distance to the frame compared before, NaN when the frame is not compared."""
        if t_ns + ROUNDING_NS < self._next_compare:
            return float("nan")
        self._next_compare = t_ns + self.compare_ns
        width, height = self.size
        previous, self._previous = (
            self._previous,
            histograms(frame.to_ndarray(format="rgb24", width=width, height=height), self.bins),
        )
        return float("nan") if previous is None else distance(previous, self._previous)


def handle(state: StubFrames | PyAvFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"frames": <intervals@3.0 wire form>}}` per item, or its typed fault.

    Its note is `Sampler.note`.

    `params` holds the task's params; the backend takes no param.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"pyav takes no backend params, got {sorted(params['backend_params'])}")

    notes: dict[str, dict[str, Any]] = {}

    def sample(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        sampler = Sampler.of(params)
        line = state.visit(video, sampler.see)
        notes[item["id"]] = sampler.note(line)
        ends = [*line.times_ns[1:].tolist(), line.end_ns]
        wire = rows_wire(
            [int(line.times_ns[i]) for i, _, _ in sampler.kept],
            [ends[i] for i, _, _ in sampler.kept],
            [label for _, label, _ in sampler.kept],
            video["anchor"]["clock_id"],
            line.step_ns,
            COLUMNS,
            [[found] for _, _, found in sampler.kept],
        )
        return {"frames": wire}

    return noted(items, per_item(items, injected(params), sample, ("frames",)), notes)
