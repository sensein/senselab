"""Dataset constructors: in-memory records, and input manifests built from a dataset's files."""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

from senselab_core.kernel._base import FrozenMapping, thawed, value_digest
from senselab_core.kernel.dataset import (
    Dataset,
    FileInput,
    InputManifest,
    InputRef,
    ManifestRow,
    Record,
    ValueInput,
)
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.layers import load_profile


class RecordSet:
    """A `Dataset` over records held in memory, with the `root` its file inputs are relative to."""

    def __init__(self, records: Iterable[Record], root: Path | None = None) -> None:
        """Hold `records` sorted by id.

        Raises:
            ValueError: if two records share an id.
        """
        self._records = tuple(sorted(records, key=lambda r: r.id))
        ids = [r.id for r in self._records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"record ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
        self._root = root

    def locate(self, path: str) -> str:
        """Return the file system path of a `FileInput.path`: under the root, or as given without one."""
        return path if self._root is None else str(self._root / path)

    def records(self) -> Iterator[Record]:
        """Yield the records sorted by id."""
        return iter(self._records)

    def entities(self) -> Mapping[str, tuple[str, ...]]:
        """Return each entity name with the sorted values it takes."""
        found: dict[str, set[str]] = {}
        for record in self._records:
            for name, value in record.entities.items():
                found.setdefault(name, set()).add(value)
        return {name: tuple(sorted(values)) for name, values in sorted(found.items())}

    def filter(self, **entities: str | Sequence[str]) -> Dataset:
        """Return the records whose entity `name` is the given value, or one of the given values."""
        wanted = {n: {v} if isinstance(v, str) else set(v) for n, v in entities.items()}
        kept = [r for r in self._records if all(r.entities.get(n) in values for n, values in wanted.items())]
        return RecordSet(kept, self._root)

    def shard(self, by: str, index: int, count: int) -> Dataset:
        """Return shard `index` of `count`: the records whose entity `by` hashes to `index`, a value never split.

        Membership depends on a record's own `by` value and `count` only, so it commutes with `filter` and a
        record added to the dataset moves no other.

        Raises:
            ValueError: if `index` is outside `[0, count)` or a record has no entity `by`.
        """
        if count < 1 or not 0 <= index < count:
            raise ValueError(f"shard {index} of {count} is not a shard")
        self._require(by)
        kept = [
            r
            for r in self._records
            if int(value_digest("shard", {"by": by, "value": r.entities[by]}), 16) % count == index
        ]
        return RecordSet(kept, self._root)

    def groups(self, by: str) -> Iterator[tuple[str, Dataset]]:
        """Yield `(value, dataset)` for each value the entity `by` takes, sorted, each dataset all records of it.

        Raises:
            ValueError: if a record has no entity `by`.
        """
        self._require(by)
        held: dict[str, list[Record]] = {}
        for record in self._records:
            held.setdefault(record.entities[by], []).append(record)
        return ((value, RecordSet(held[value], self._root)) for value in sorted(held))

    def layers(self) -> Mapping[str, Dataset]:
        """Return no layers: a dataset of in-memory records has none beside its records."""
        return FrozenMapping({})

    def _require(self, by: str) -> None:
        missing = [r.id for r in self._records if by not in r.entities]
        if missing:
            raise ValueError(f"records {missing[:3]} have no entity {by!r}; a group or shard is closed under {by!r}")


def load_dataset_profile(source: str | Path, *, overrides: Mapping[str, Any] | None = None) -> DatasetProfile:
    """Return the dataset profile `source` names (`name:version` or a file), merged through its layers.

    The layers are `layers.load_profile`'s; a file that extends another states its own `name`.

    Raises:
        FileNotFoundError, ExtendsCycle, ConfigError: as `layers.load_profile`.
        pydantic.ValidationError: the merged mapping is not a `dataset-profile@1.0`.
    """
    loaded = load_profile("dataset", source, overrides=overrides, require=("name",))
    return DatasetProfile.model_validate(thawed(loaded.document))


def _ref(value: Any) -> InputRef:  # noqa: ANN401 - a row's input is any JSON value or a path
    if isinstance(value, PurePath):
        return FileInput(path=value.as_posix())
    return ValueInput(value=value)


def from_records(rows: Iterable[Mapping[str, Any]], *, id_key: str = "id") -> Dataset:
    """Return a dataset of `rows`: mappings with the id at `id_key` and optional `entities`, `inputs` and `sidecar`.

    An input given as a `Path` is a file, used as given; any other input is a JSON value.

    Raises:
        ValueError: if a row has no `id_key` or two rows share an id.
    """
    records = []
    for row in rows:
        if id_key not in row:
            raise ValueError(f"a row has no {id_key!r}: {sorted(row)}")
        records.append(
            Record(
                id=str(row[id_key]),
                entities={k: str(v) for k, v in row.get("entities", {}).items()},
                inputs={k: _ref(v) for k, v in row.get("inputs", {}).items()},
                sidecar=row.get("sidecar", {}),
            )
        )
    return RecordSet(records)


def from_mapping(
    mapping: Mapping[str, Mapping[str, Any]], *, entities: Sequence[str] = (), sidecar: Sequence[str] = ()
) -> Dataset:
    """Return a dataset of the rows in `mapping`, by record id: each row maps a column to its value.

    The columns named in `entities` are the record's entities (as text), those in `sidecar` its sidecar, and every
    other column an input; an input given as a `Path` is a file, used as given, any other value a JSON value.

    Raises:
        ValueError: if a row lacks a column named in `entities` or `sidecar`.
    """
    named = {*entities, *sidecar}
    records = []
    for key, row in mapping.items():
        missing = sorted(c for c in named if c not in row)
        if missing:
            raise ValueError(f"row {key!r} has no column {missing[0]!r}")
        records.append(
            Record(
                id=str(key),
                entities={c: str(row[c]) for c in entities},
                inputs={c: _ref(v) for c, v in row.items() if c not in named},
                sidecar={c: row[c] for c in sidecar},
            )
        )
    return RecordSet(records)


def _plain(value: Any) -> Any:  # noqa: ANN401 - a table cell
    """Return a table cell as a JSON value: a numpy scalar as its Python value, a missing number as None."""
    item = getattr(value, "item", None)
    value = item() if callable(item) and hasattr(value, "dtype") else value
    return None if isinstance(value, float) and math.isnan(value) else value


def from_frame(
    frame: Any,  # noqa: ANN401 - a pandas DataFrame, which is not imported
    *,
    id_column: str = "id",
    entities: Sequence[str] = (),
    sidecar: Sequence[str] = (),
) -> Dataset:
    """Return a dataset of the rows of `frame`, a pandas DataFrame: `id_column` is the id, the rest as `from_mapping`.

    A cell is read as its plain Python value, a missing number as None.

    Raises:
        ValueError: if `id_column` is not a column, two rows share an id, or a column named in `entities` or
            `sidecar` is not one.
    """
    if id_column not in frame.columns:
        raise ValueError(f"the frame has no column {id_column!r}: {list(frame.columns)}")
    rows = frame.to_dict("records")
    ids = [str(row[id_column]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"record ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
    return from_mapping(
        {i: {c: _plain(v) for c, v in row.items() if c != id_column} for i, row in zip(ids, rows, strict=True)},
        entities=entities,
        sidecar=sidecar,
    )


def from_hf(
    dataset: Iterable[Mapping[str, Any]],
    *,
    columns: Mapping[str, str],
    entities: Mapping[str, str] | None = None,
    id_column: str = "id",
) -> Dataset:
    """Return a dataset of the rows of `dataset`, a Hugging Face `datasets.Dataset` or any iterable of row mappings.

    `columns` maps each input name to the column it is read from, `entities` each entity name to its column, and
    `id_column` is the record id. Other columns are not read. Values are taken as `from_mapping` takes them.

    Raises:
        ValueError: if a row lacks `id_column` or a column named, or two rows share an id.
    """
    named = dict(entities or {})
    wanted = {**columns, **named}
    if len(wanted) != len(columns) + len(named):
        raise ValueError("an input and an entity share a name")
    mapping: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(dataset):
        absent = [c for c in (id_column, *wanted.values()) if c not in row]
        if absent:
            raise ValueError(f"row {index} has no column {absent[0]!r}")
        key = str(row[id_column])
        if key in mapping:
            raise ValueError(f"record ids repeat: {[key]}")
        mapping[key] = {name: row[column] for name, column in wanted.items()}
    return from_mapping(mapping, entities=list(named))


def build_manifest(
    dataset: Dataset, ports: Mapping[str, str], *, bind: Mapping[str, str] | None = None
) -> InputManifest:
    """Return the manifest of `dataset` for a graph whose inputs are `ports`, as port name to port type.

    See `sourced_manifest`, which also returns what each row's inputs were read from.
    """
    return sourced_manifest(dataset, ports, bind=bind)[0]


def record_bind(dataset: Dataset, ports: Iterable[str], bind: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return `bind` with the one port that has no input bound to the records' single input.

    A port reads `bind[port]`, else the record input of its name. When exactly one port has neither, every record has
    exactly one input, of one name, and no other port reads it, that port binds to it.

    Raises:
        ValueError: if a port has neither and does not bind automatically; the message names the cause, and the
            `bind` to pass when exactly one input every record has, unread by another port, fits.
    """
    chosen, ports, records = dict(bind or {}), list(ports), list(dataset.records())
    unbound = [p for p in ports if p not in chosen and any(p not in r.inputs for r in records)]
    if not unbound:
        return chosen
    read = {chosen.get(p, p) for p in ports if p not in unbound}
    shapes = sorted({tuple(sorted(r.inputs)) for r in records})
    shared = sorted(set.intersection(*(set(r.inputs) for r in records)))
    fits = [n for n in shared if n not in read]
    if len(unbound) == 1 and shapes == [tuple(fits)] and len(fits) == 1:
        return {**chosen, unbound[0]: fits[0]}
    missing = f"no input {', '.join(map(repr, unbound))}"
    held = (
        f"record inputs are {shared}"
        if len(shapes) == 1
        else f"records differ in their inputs {[list(s) for s in shapes]}, sharing {shared}"
    )
    if len(fits) < len(unbound) and read & set(shared):
        cause = f"another port reads {sorted(read & set(shared))}, leaving {fits}"
    elif len(fits) < len(unbound):
        cause = f"the unbound ports outnumber the inputs every record has, {fits}"
    elif len(unbound) == 1:
        cause = f"pass bind={ {unbound[0]: fits[0]} }" if len(fits) == 1 else f"pass bind naming one of {fits}"
    else:
        cause = f"pass bind naming one of {fits} for each of {unbound}"
    raise ValueError(f"{missing}; {held}; {cause}")


def sourced_manifest(
    dataset: Dataset, ports: Mapping[str, str], *, bind: Mapping[str, str] | None = None
) -> tuple[InputManifest, list[dict[str, object]]]:
    """Return the manifest of `dataset` for a graph whose inputs are `ports`, and each row's input sources by port.

    A source is what `bind_input` reads the input from: the file's path as text, or the JSON value.

    Each port binds to the record input of the same name; `bind[port]` names another input instead (for BIDS, a
    suffix); a single port named for no input binds to the records' single input (`record_bind`). A file input is
    read as `bind_input` reads a path for the port's type, so its identity is the one a run keys on and comes from
    the file's content.

    Raises:
        ValueError: if a record has no input for a port, or a file input is bound to a port type not read from a path.
    """
    chosen = record_bind(dataset, ports, bind)
    rows = []
    sources: list[dict[str, object]] = []
    for record in dataset.records():
        identities: dict[str, InputIdentity] = {}
        read: dict[str, object] = {}
        for port, port_type in ports.items():
            ref = record.inputs.get(chosen.get(port, port))
            if ref is None:
                raise ValueError(
                    f"record {record.id!r} has no input for port {port!r} (looked for {chosen.get(port, port)!r}); "
                    f"it has {sorted(record.inputs)}"
                )
            if isinstance(ref, FileInput):
                if port_type not in kernel_types() or port_type == "Text":
                    raise ValueError(f"port {port!r} is a {port_type}, which is not read from a file")
                value: object = dataset.locate(ref.path)
            else:
                value = ref.value
            identities[port] = bind_input(port, port_type, value)[0]
            read[port] = value
        rows.append(ManifestRow(id=record.id, entities=record.entities, inputs=identities))
        sources.append(read)
    return InputManifest(rows=tuple(rows)), sources
