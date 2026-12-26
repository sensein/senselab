"""A job's formation, and so its key, from its own length: its call's fixed formation or its length's bucket."""

import bisect
import functools
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, model_validator
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import Frozen, NonEmptyStr
from senselab_core.kernel.declare import BackendSpec, TaskSpec, list_item
from senselab_core.kernel.signals import IrregularGroup, Recording, RegularGroup, Text
from senselab_core.runtime.execution.executor import AbsentRead
from senselab_core.runtime.keys import BUCKET, fixed_formation, recording_type
from senselab_core.runtime.storage import load_policy_values

if TYPE_CHECKING:
    from senselab_core.runtime.execution.job import Job

BATCHING_FORMAT = "batching@1.0"
"""The format tag of `data/batching.yaml`."""


class BucketGrid(Frozen):
    """Canonical length buckets: bucket `i` holds lengths in `[edges_ns[i-1], edges_ns[i])`, the last one unbounded."""

    id: NonEmptyStr
    edges_ns: tuple[Annotated[int, Field(strict=True, gt=0)], ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _increasing(self) -> "BucketGrid":
        if any(b <= a for a, b in zip(self.edges_ns, self.edges_ns[1:])):
            raise ValueError(f"bucket edges must be strictly increasing, got {self.edges_ns}")
        return self

    @classmethod
    @functools.cache
    def load_default(cls) -> "BucketGrid":
        """Return the grid in `data/batching.yaml`.

        Raises:
            ValueError: the file lacks the format or does not validate.
        """
        return cls.model_validate(load_policy_values("senselab_core.runtime", "batching.yaml", BATCHING_FORMAT))

    @property
    def edges_s(self) -> tuple[float, ...]:
        """The bucket edges in seconds, the unit of an `audio_s` estimate."""
        return tuple(e / NS_PER_S for e in self.edges_ns)

    @property
    def unindexed(self) -> str:
        """The formation `bucket:<id>` naming this grid but no bucket, for a job whose length is unknown."""
        return f"{BUCKET}:{self.id}"

    def formation(self, length_ns: int) -> str:
        """Return the formation `bucket:<id>:<index>` of the bucket holding `length_ns`."""
        return f"{BUCKET}:{self.id}:{bisect.bisect_right(self.edges_ns, length_ns)}"


class LengthUnrecorded(LookupError):
    """An upstream recording input's ref carries no recorded length, so the job's bucket is unknown."""


def _span_ns(group: RegularGroup | IrregularGroup) -> int:
    if isinstance(group, IrregularGroup):
        times = group.timestamps_ns
        return int(times[-1] - times[0]) if len(times) else 0
    return int(Fraction(group.frames) * NS_PER_S / Fraction(group.sampling_rate))


def recording_span_ns(value: object) -> int | None:
    """Return the longest span of `value`'s groups in ns when it is a recording, else None."""
    return max(_span_ns(g) for g in value.groups.values()) if isinstance(value, Recording) else None


def job_length_ns(job: "Job") -> int | None:
    """Return the longest span of `job`'s recording inputs in ns, None when it has none.

    A held input is measured; an upstream input, or an item of one, is its ref's recorded `length_ns`, so no stored
    value is read. A gathered (list) input and an accepted `Absent` do not count.

    Raises:
        LengthUnrecorded: an upstream input declared a recording type has a ref with no recorded length.
    """
    held = [recording_span_ns(v) for port, v in job.values.items() if port not in job.upstream]
    read = []
    for port, up in job.upstream.items():
        for ref in () if up.gathered else up.refs:
            if isinstance(ref, AbsentRead):
                continue
            declared = up.declared if ref.item is None else (list_item(up.declared) or up.declared)
            if ref.length_ns is None and recording_type(declared):
                raise LengthUnrecorded(f"input {port!r} reads recording {ref.outputs}, whose length was not recorded")
            read.append(ref.length_ns)
    lengths = [n for n in (*held, *read) if n is not None]
    return max(lengths) if lengths else None


def job_text_chars(job: "Job") -> int | None:
    """Return the characters of `job`'s held text inputs, None when it holds none; an upstream text is not read."""
    held = [len(v.content) for port, v in job.values.items() if port not in job.upstream and isinstance(v, Text)]
    return sum(held) if held else None


def bucket_edges(backend: BackendSpec, task: TaskSpec, unit_kind: str) -> tuple[float, ...]:
    """Return the grid's edges in the units of an estimate of `unit_kind` when a length picks the formation, else none.

    Only recording seconds are cut by length buckets; the edges of any other unit kind are not the grid's.
    """
    if fixed_formation(backend, task) is not None or unit_kind != "audio_s":
        return ()
    return BucketGrid.load_default().edges_s


def formation_class_of(backend: BackendSpec, task: TaskSpec) -> str:
    """Return the formation class of every call of `task` to `backend`: its fixed formation, else the grid's."""
    return fixed_formation(backend, task) or BucketGrid.load_default().unindexed


def formation(job: "Job", backend: BackendSpec, grid: BucketGrid) -> str:
    """Return the formation `job` is sent and keyed in: its call's fixed one, else its length's bucket in `grid`.

    A job whose recording inputs are all absent has no length and is in the first bucket.

    Raises:
        LengthUnrecorded: as `job_length_ns`, for a call a length picks.
    """
    fixed = fixed_formation(backend, job.call.task)
    if fixed is not None:
        return fixed
    return grid.formation(job_length_ns(job) or 0)


def keyed_formation(job: "Job", backend: BackendSpec, grid: BucketGrid) -> tuple[str, LengthUnrecorded | None]:
    """Return the formation `job` is keyed under and, when its length is unrecorded, why: then `grid.unindexed`."""
    try:
        return formation(job, backend, grid), None
    except LengthUnrecorded as exc:
        return grid.unindexed, exc
