"""How a result is shown: a text table, a list of lines, a data frame, plain JSON values."""

import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import Any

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


def bullets(title: str, lines: Iterable[str]) -> str:
    """Return `title` with a bullet per line, or empty text without lines."""
    listed = [textwrap.fill(line, WIDTH, initial_indent="- ", subsequent_indent="  ") for line in lines]
    return "\n".join([title, *listed]) if listed else ""


def data_frame(name: str, tables: Mapping[str, Iterable[Mapping[str, object]]]) -> Any:  # noqa: ANN401 - a DataFrame
    """Return the rows of `tables[name]` as a pandas data frame.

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
    return pandas.DataFrame(list(tables[name]))


def plain(value: object) -> Any:  # noqa: ANN401 - a JSON value
    """Return dataclasses and mappings as dicts, tuples as lists, and any other value as it is."""
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    return [plain(v) for v in value] if isinstance(value, tuple) else value
