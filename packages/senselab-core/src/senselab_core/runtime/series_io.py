"""Table files (CSV, Parquet) read as series: `open_series` stamps one and holds it as a recording.

A layout (`SeriesLayout`) with a `rate` is regular: the file is stamped and its samples are read lazily by `READER`.
A layout with a `time_column` and its `time_unit` is irregular: its samples and timestamps are held. A channel is
named by the column it is read from, so the stamp's channels are the columns read and a decode needs nothing else. A
table file is read whole, once per stamp and process (`PARSED`), and its channels are read as float32. Reading needs
`pyarrow` (extra `parquet`).
"""

import importlib
import io
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Final, TypeVar

import numpy
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import value_digest
from senselab_core.kernel.dataset_profile import SeriesLayout
from senselab_core.kernel.signals import (
    ChannelInfo,
    IrregularGroup,
    Recording,
    RegularGroup,
    SourceStamp,
    UndecodableSource,
)
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import stamping
from senselab_core.runtime.stamping import Probe

R = TypeVar("R", bound=Recording)

FORMATS = {".csv": "csv", ".parquet": "parquet"}
"""The table formats, by file suffix."""

TIME_UNITS_NS = {"s": NS_PER_S, "ms": NS_PER_S // 1_000, "us": NS_PER_S // 1_000_000, "ns": 1}
"""Nanoseconds in each unit of a time column."""

PARSED_ENTRIES: Final = 4  # invariant: a pass reads one recording's windows in turn; the rest is re-parsed on a miss
"""How many parsed series a process keeps, by (path, stamp); the least recently used is evicted first."""

PARSED = stamping.Memo(PARSED_ENTRIES)
"""The samples of each stamped table file this process has parsed and verified."""

INT64_LIMIT = float(numpy.iinfo(numpy.int64).max)


class TimeColumnUnreadable(ValueError):
    """A time column that is not numbers, holds a missing time, or is past int64 nanoseconds in its unit."""


class TableBackedInput(ValueError):
    """A table-backed recording given as a task input, which is not supported yet."""


def _arrow() -> tuple[Any, Any, Any]:
    try:
        names = ("pyarrow", "pyarrow.csv", "pyarrow.parquet")
        arrow, csv, parquet = (importlib.import_module(name) for name in names)
    except ImportError as exc:
        raise ImportError("table files are read with pyarrow: install senselab-core[parquet]") from exc
    return arrow, csv, parquet


def _format(path: Path) -> str:
    fmt = FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"a series file has a suffix of {sorted(FORMATS)}, got {path.suffix!r}")
    return fmt


class SeriesCodec:
    """The `stamping.Codec` of table files of one format, read whole, whose channels are the named columns."""

    def __init__(self, fmt: str, columns: tuple[str, ...], rate: float | None) -> None:
        """Read files of `fmt` (a value of `FORMATS`), whose `columns` are the channels, sampled at `rate`."""
        self.fmt, self.columns, self.rate = fmt, columns, rate

    @classmethod
    def of(cls, stamp: SourceStamp, source: str | os.PathLike[str]) -> "SeriesCodec":
        """Return the codec a stamp of the file at `source` was taken under: its channels name its columns."""
        return cls(_format(Path(source)), tuple(c.name for c in stamp.channels), stamp.sampling_rate)

    @contextmanager
    def open(self, file: BinaryIO) -> Iterator[Any]:
        """Parse `file` as a table.

        Raises:
            UndecodableSource: if it is not a table of this format.
            ValueError: if a column is not in it.
        """
        arrow, csv, parquet = _arrow()
        data = io.BytesIO(file.read())
        try:
            table = csv.read_csv(data) if self.fmt == "csv" else parquet.read_table(data)
        except arrow.ArrowException as exc:
            raise UndecodableSource(f"not a {self.fmt} table: {exc}") from exc
        if missing := [c for c in self.columns if c not in table.column_names]:
            raise ValueError(f"column {missing[0]!r} is not in the file's columns {table.column_names}")
        yield table

    def probe(self, opened: Any) -> Probe:  # noqa: ANN401 - the parsed table
        """Return the table's rows, the rate and channel count, and a digest of its schema.

        Raises:
            ValueError: if the codec has no rate.
        """
        if self.rate is None:
            raise ValueError("a timed layout has no sampling rate to stamp")
        columns = [[name, str(opened.schema.field(name).type)] for name in opened.column_names]
        header = value_digest("series.info", {"rows": opened.num_rows, "columns": columns, "format": self.fmt})
        return Probe(opened.num_rows, self.rate, len(self.columns), header)

    def default_channels(self, count: int) -> tuple[ChannelInfo, ...]:
        """Refuse: a series stamp names its channels."""
        raise ValueError(f"a series stamp names its {count} channels")


def _samples(table: Any, columns: tuple[str, ...]) -> numpy.ndarray:  # noqa: ANN401 - the parsed table
    arrow, _, _ = _arrow()
    rows = [table.column(c).cast(arrow.float32()).to_numpy(zero_copy_only=False) for c in columns]
    samples: numpy.ndarray = numpy.stack(rows).astype(numpy.float32, copy=False)
    return samples


def _nanoseconds(table: Any, column: str, unit: str) -> numpy.ndarray:  # noqa: ANN401 - the parsed table
    """Return the time column in int64 nanoseconds, exactly for integers.

    Raises:
        TimeColumnUnreadable: if the column is not integers or floats, has a missing time, or a time past int64.
    """
    arrow, _, _ = _arrow()
    values = table.column(column)
    kind = values.type
    if not (arrow.types.is_integer(kind) or arrow.types.is_floating(kind)):
        raise TimeColumnUnreadable(f"time column {column!r} is {kind}, not numbers (ISO datetimes are not parsed)")
    if values.null_count:
        raise TimeColumnUnreadable(f"time column {column!r} holds a missing time")
    numbers: numpy.ndarray = values.to_numpy(zero_copy_only=False)
    scale = TIME_UNITS_NS[unit]
    past = f"time column {column!r} is past int64 nanoseconds in {unit}"
    if numpy.issubdtype(numbers.dtype, numpy.integer):
        limit = numpy.iinfo(numpy.int64).max // scale
        if (numbers > limit).any() or (numbers < -limit).any():
            raise TimeColumnUnreadable(past)
        return numbers.astype(numpy.int64) * scale
    scaled = numbers.astype(numpy.float64) * scale
    if not numpy.isfinite(scaled).all():
        raise TimeColumnUnreadable(f"time column {column!r} holds a non-finite time")
    if (numpy.abs(scaled) >= INT64_LIMIT).any():
        raise TimeColumnUnreadable(past)
    return numpy.rint(scaled).astype(numpy.int64)


class SeriesReader:
    """The `SourceReader` of table-backed groups: it verifies the stamp, parses the file once and slices the rows."""

    def decode(self, source: Path, stamp: SourceStamp, first: int, count: int) -> numpy.ndarray:
        """Return `(channels, count)` float32 samples from row `first`, after checking the file still has `stamp`.

        Raises:
            StaleSource: if the file differs from `stamp`.
        """
        codec = SeriesCodec.of(stamp, source)
        key = (os.fspath(source), stamp.canonical_digest())
        samples = PARSED.get(key)
        if isinstance(samples, numpy.ndarray):
            stamping.check(stamp, source, codec)
        else:
            with stamping.verified(source, stamp, codec) as (table, ctime_ns):
                samples = _samples(table, codec.columns)
            stamping.remember(source, stamp, ctime_ns)
            PARSED.put(key, samples)
        window: numpy.ndarray = samples[:, first : first + count]
        return numpy.ascontiguousarray(window)


READER = SeriesReader()
"""The process's table-series reader; pass it to `RegularGroup.read` for a table-backed group."""


def _check_layout(layout: SeriesLayout) -> None:
    if layout.rate is not None and layout.time_column is not None:
        raise ValueError("a series layout is regular or timed (a rate or a time column), not both")
    for column, channel in layout.columns.items():
        if channel.name != column:
            raise ValueError(
                f"channel {channel.name!r} is read from column {column!r}; a channel is named by its column"
            )


def open_series(path: str | Path, layout: SeriesLayout, *, kind: type[R]) -> R:
    """Return the `kind` recording of the CSV or Parquet file at `path`, read as `layout` describes.

    A regular layout gives a source group, stamped and read through `READER`; a timed layout gives an irregular
    group holding the samples. The one group is named `kind.GROUP` and the clock is `layout.clock_id`.

    Raises:
        ValueError: if the layout is both or neither regular and timed, a channel is not named by its column, a
            column is missing, a sample is unreadable, or `kind` does not hold the group.
        TimeColumnUnreadable: if the time column is not usable as times.
        UndecodableSource: if the file is not a table of its suffix's format.
        StaleSource: if the file changed while it was read.
    """
    source = Path(path)
    _check_layout(layout)
    fmt = _format(source)
    columns = tuple(layout.columns)
    channels = tuple(layout.columns.values())
    if layout.rate is not None:
        taken = stamping.stamp(source, SeriesCodec(fmt, columns, layout.rate), channels=channels)
        group: RegularGroup | IrregularGroup = RegularGroup(
            channels=channels, sampling_rate=layout.rate, source=source, source_stamp=taken
        )
    else:
        assert layout.time_column is not None and layout.time_unit is not None
        with stamping.read(source, SeriesCodec(fmt, (layout.time_column, *columns), None)) as (table, _, _):
            times = _nanoseconds(table, layout.time_column, layout.time_unit)
            group = IrregularGroup(channels=channels, timestamps_ns=times, data=_samples(table, columns))
    return kind(groups={kind.GROUP: group}, anchor=TimeAnchor(clock_id=layout.clock_id, absolute_start_ns=None))


def refuse_table_backed(port: str, value: object) -> None:
    """Raise `TableBackedInput` if `value` is a recording with a table-backed group.

    Raises:
        TableBackedInput: naming `port`; a task's jobs read source groups as sound only.
    """
    groups = value.groups.values() if isinstance(value, Recording) else ()
    for group in groups:
        if (
            isinstance(group, RegularGroup)
            and group.source is not None
            and Path(group.source).suffix.lower() in FORMATS
        ):
            raise TableBackedInput(
                f"input {port!r} is read from a CSV or Parquet file ({group.source}); a table-backed series is not a"
                " task input yet: pass its samples, or use the group's own read"
            )
