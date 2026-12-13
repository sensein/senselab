"""Table files (CSV, Parquet) read as series: `open_series` stamps one and holds it as a recording.

A layout (`SeriesLayout`) with a `rate` is regular: the file is stamped and its samples are read lazily by a
`SeriesReader`. A layout with a `time_column`, in seconds, is irregular: its samples and timestamps are held. A table
file is read whole, and its channels are read as float32. Reading needs `pyarrow` (extra `parquet`).
"""

import importlib
import io
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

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
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.stamping import Probe

R = TypeVar("R", bound=Recording)

FORMATS = {".csv": "csv", ".parquet": "parquet"}
"""The table formats, by file suffix."""


@cache
def units_table() -> Mapping[str, Mapping[str, float]]:
    """Return the known units of each channel type, each with its scale to the SI unit (`data/units.yaml`)."""
    table: Mapping[str, Mapping[str, float]] = load_yaml(
        resources.files("senselab_core.runtime").joinpath("data", "units.yaml"), "units table"
    )
    return table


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
    """The `stamping.Codec` of table files of one format, read whole and checked to hold a layout's columns."""

    def __init__(self, layout: SeriesLayout, fmt: str) -> None:
        """Read files of `fmt` (a value of `FORMATS`) as `layout` describes."""
        self.layout, self.fmt = layout, fmt

    @contextmanager
    def open(self, file: BinaryIO) -> Iterator[Any]:
        """Parse `file` as a table.

        Raises:
            UndecodableSource: if it is not a table of this format.
            ValueError: if a column of the layout is not in it.
        """
        arrow, csv, parquet = _arrow()
        data = io.BytesIO(file.read())
        try:
            table = csv.read_csv(data) if self.fmt == "csv" else parquet.read_table(data)
        except arrow.ArrowException as exc:
            raise UndecodableSource(f"not a {self.fmt} table: {exc}") from exc
        wanted = [*self.layout.columns, *([self.layout.time_column] if self.layout.time_column else [])]
        if missing := [c for c in wanted if c not in table.column_names]:
            raise ValueError(f"column {missing[0]!r} of the layout is not in the file's columns {table.column_names}")
        yield table

    def probe(self, opened: Any) -> Probe:  # noqa: ANN401 - the parsed table
        """Return the table's rows, the layout's rate and channel count, and a digest of its schema.

        Raises:
            ValueError: if the layout has no rate.
        """
        if self.layout.rate is None:
            raise ValueError("a timed layout has no sampling rate to stamp")
        columns = [[name, str(opened.schema.field(name).type)] for name in opened.column_names]
        header = value_digest("series.info", {"rows": opened.num_rows, "columns": columns, "format": self.fmt})
        return Probe(opened.num_rows, self.layout.rate, len(self.layout.columns), header)

    def default_channels(self, count: int) -> tuple[ChannelInfo, ...]:
        """Return the layout's channels; `count` is the layout's own."""
        assert count == len(self.layout.columns)
        return tuple(self.layout.columns.values())


def _samples(table: Any, layout: SeriesLayout) -> numpy.ndarray:  # noqa: ANN401 - the parsed table
    arrow, _, _ = _arrow()
    rows = [table.column(c).cast(arrow.float32()).to_numpy(zero_copy_only=False) for c in layout.columns]
    samples: numpy.ndarray = numpy.stack(rows).astype(numpy.float32, copy=False)
    return samples


def _nanoseconds(table: Any, column: str) -> numpy.ndarray:  # noqa: ANN401 - the parsed table
    arrow, _, _ = _arrow()
    seconds: numpy.ndarray = table.column(column).cast(arrow.float64()).to_numpy(zero_copy_only=False)
    if not numpy.isfinite(seconds).all():
        raise ValueError(f"time column {column!r} holds a missing or non-finite time")
    whole = numpy.floor(seconds)
    return whole.astype(numpy.int64) * NS_PER_S + numpy.rint((seconds - whole) * NS_PER_S).astype(numpy.int64)


class SeriesReader:
    """The `SourceReader` of a layout's table files: a decode verifies the stamp's chunks, then slices the rows."""

    def __init__(self, layout: SeriesLayout) -> None:
        """Read the regular groups `layout` describes."""
        self.layout = layout

    def decode(self, source: Path, stamp: SourceStamp, first: int, count: int) -> numpy.ndarray:
        """Return `(channels, count)` float32 samples from row `first`, after checking the file still has `stamp`.

        Raises:
            StaleSource: if the file differs from `stamp`.
        """
        with stamping.verified(source, stamp, SeriesCodec(self.layout, _format(Path(source)))) as (table, _):
            window: numpy.ndarray = _samples(table, self.layout)[:, first : first + count]
            return numpy.ascontiguousarray(window)


def _check_layout(layout: SeriesLayout) -> None:
    if layout.rate is not None and layout.time_column is not None:
        raise ValueError("a series layout is regular or timed (a rate or a time column), not both")
    known = units_table()
    for channel in layout.columns.values():
        if channel.type in known and channel.units not in known[channel.type]:
            units = sorted(known[channel.type])
            raise ValueError(f"{channel.type} channel {channel.name!r} has units {channel.units!r}; known: {units}")


def open_series(path: str | Path, layout: SeriesLayout, *, kind: type[R]) -> R:
    """Return the `kind` recording of the CSV or Parquet file at `path`, read as `layout` describes.

    A regular layout gives a source group, stamped and read through `SeriesReader(layout)`; a timed layout gives
    an irregular group holding the samples. The one group is named `kind.GROUP` and the clock is `layout.clock_id`.

    Raises:
        ValueError: if the layout is both or neither regular and timed, a unit is not known for its channel type, a
            column is missing, a sample or the time column is unreadable, or `kind` does not hold the group.
        UndecodableSource: if the file is not a table of its suffix's format.
        StaleSource: if the file changed while it was read.
    """
    source = Path(path)
    _check_layout(layout)
    codec = SeriesCodec(layout, _format(source))
    channels = tuple(layout.columns.values())
    if layout.rate is not None:
        taken = stamping.stamp(source, codec, channels=channels)
        group: RegularGroup | IrregularGroup = RegularGroup(
            channels=channels, sampling_rate=layout.rate, source=source, source_stamp=taken
        )
    else:
        assert layout.time_column is not None
        with stamping.read(source, codec) as (table, _, _):
            times, data = _nanoseconds(table, layout.time_column), _samples(table, layout)
        group = IrregularGroup(channels=channels, timestamps_ns=times, data=data)
    return kind(groups={kind.GROUP: group}, anchor=TimeAnchor(clock_id=layout.clock_id, absolute_start_ns=None))
