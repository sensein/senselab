"""How a result is shown: a text table, a list of lines, a data frame, plain JSON values."""

import math
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import Any

import numpy
from senselab_core.runtime.execution.results import MissingExtra

WIDTH = 120
"""The longest printed line of prose, in characters."""


def text_table(header: Sequence[str], rows: Iterable[Sequence[str]], *, names: int = 1) -> str:
    """Return `rows` under `header`, the first `names` columns flush left and the others, numbers, flush right."""
    cells = [header, *rows]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i < names else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in cells
    )


def p_text(value: float | None) -> str:
    """Return a p-value with two digits that count, `-` for None."""
    return "-" if value is None else f"{value:.2g}"


def bullets(title: str, lines: Iterable[str]) -> str:
    """Return `title` with a bullet per line, or empty text without lines."""
    wrap = textwrap.TextWrapper(
        WIDTH, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False, break_long_words=False
    )
    listed = [wrap.fill(line) for line in lines]
    return "\n".join([title, *listed]) if listed else ""


def data_frame(name: str, tables: Mapping[str, tuple[Sequence[str], Iterable[Mapping[str, object]]]]) -> Any:  # noqa: ANN401
    """Return `tables[name]`, its columns and its rows, as a pandas data frame; it has the columns without rows too.

    Raises:
        ValueError: `tables` has no `name`.
        MissingExtra: pandas is not installed.
    """
    if name not in tables:
        raise ValueError(f"no table {name!r}; the tables are {', '.join(tables)}")
    try:
        import pandas  # noqa: PLC0415 - optional
    except ImportError as error:
        raise MissingExtra("pandas") from error
    columns, rows = tables[name]
    return pandas.DataFrame(list(rows), columns=list(columns))


def plain(value: object) -> Any:  # noqa: ANN401 - a JSON value
    """Return dataclasses and mappings as dicts, tuples, lists and arrays as lists, and numpy numbers as Python's.

    A number JSON does not have, NaN or an infinity, is None. Any other value is returned as it is.
    """
    if isinstance(value, (numpy.generic, numpy.ndarray)):
        value = value.tolist()
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value
