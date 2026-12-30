"""Dataset constructors: in-memory records, and input manifests built from a dataset's files."""

import io
import math
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any, NamedTuple

from pydantic import ValidationError
from senselab_worker.hashing import content_identity

from senselab_core.kernel._base import FrozenMapping, thawed, value_digest
from senselab_core.kernel.dataset import (
    Dataset,
    FileInput,
    HeldInput,
    IgnoredReason,
    InputManifest,
    InputRef,
    ManifestRow,
    Record,
    StoredInput,
    ValueInput,
)
from senselab_core.kernel.dataset_profile import DatasetProfile, EntitySpec
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import InputIdentity
from senselab_core.runtime.call import ClocksGiven, GivenInput, bind_input, naming, refuse_absent, refuse_two_clocks
from senselab_core.runtime.layers import load_profile
from senselab_core.runtime.storage import publish


class Opened(NamedTuple):
    """An output of a stored result: the `source` a plan reads it from, and its `value` where it had to be read.

    Without a value it is a recording of content `identity`.
    """

    source: object
    value: object = None
    identity: InputIdentity | None = None


OpenStored = Callable[[StoredInput, str], Opened]
"""Opens an output of a stored result for a port of the type named."""


class NoRecordings(ValueError):
    """A source without one record: a folder, pattern, list or tree with no record file, or rows with no row."""


class RecordSet:
    """A `Dataset` over records held in memory, with the `root` its file inputs are relative to."""

    def __init__(
        self,
        records: Iterable[Record],
        root: Path | None = None,
        ignored: Mapping[IgnoredReason, tuple[str, ...]] | None = None,
    ) -> None:
        """Hold `records` sorted by id, and the `ignored` paths of their source by reason.

        Raises:
            ValueError: if two records share an id.
        """
        self._records = tuple(sorted(records, key=lambda r: r.id))
        ids = [r.id for r in self._records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"record ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
        self._root = root
        self.ignored = FrozenMapping(ignored or {})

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
        return RecordSet(kept, self._root, self.ignored)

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
        return RecordSet(kept, self._root, self.ignored)

    def groups(self, by: str) -> Iterator[tuple[str, Dataset]]:
        """Yield `(value, dataset)` for each value the entity `by` takes, sorted, each dataset all records of it.

        Raises:
            ValueError: if a record has no entity `by`.
        """
        self._require(by)
        held: dict[str, list[Record]] = {}
        for record in self._records:
            held.setdefault(record.entities[by], []).append(record)
        return ((value, RecordSet(held[value], self._root, self.ignored)) for value in sorted(held))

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


def _plain_lists(value: Any) -> Any:  # noqa: ANN401 - a row's input
    """Return `value` with each tuple in it, as a wire form holds, a list."""
    if isinstance(value, Mapping):
        return {k: _plain_lists(v) for k, v in value.items()}
    return [_plain_lists(v) for v in value] if isinstance(value, list | tuple) else value


def _ref(value: Any) -> InputRef:  # noqa: ANN401 - a row's input is any path, JSON value or kernel value
    """Return a row's input: a path is a file, a JSON value itself, a kernel value or a list of them held in memory.

    Raises:
        ValidationError: `value` is none of these.
    """
    if isinstance(value, PurePath):
        return FileInput(path=value.as_posix())
    try:
        return ValueInput(value=_plain_lists(value))
    except ValidationError:
        return HeldInput(value=value)


def from_records(rows: Iterable[Mapping[str, Any]], *, id_key: str = "id") -> Dataset:
    """Return a dataset of `rows`: mappings with the id at `id_key` and optional `entities`, `inputs` and `sidecar`.

    An input given as a `Path` is a file, used as given; any other is a JSON value, a kernel value or a list of them.

    Raises:
        NoRecordings: if `rows` is empty.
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
    if not records:
        raise NoRecordings("no records: the rows are empty")
    return RecordSet(records)


class EmbeddedFileChanged(ValueError):
    """A file written for embedded audio bytes, named by their content, no longer holds that content."""


class UnsupportedCell(ValueError):
    """A cell that is not a path, a JSON value or a kernel value, or an entity that is not a string or an integer."""


def _at(document: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return whether the dotted key `path` is in `document`, and what it holds there."""
    value: Any = document
    for key in path.split("."):
        if not isinstance(value, Mapping) or key not in value:
            return False, None
        value = value[key]
    return True, value


def sidecar_fields(profile: DatasetProfile | None, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a record's sidecar: `raw` as read, or under `profile` the fields it maps, each from its key path."""
    if profile is None:
        return dict(raw)
    found = {name: _at(raw, path) for name, path in profile.sidecar.items()}
    return {name: value for name, (present, value) in found.items() if present}


def view_names(profile: DatasetProfile | None, suffix: str) -> list[str]:
    """Return the input names a file of `suffix` gives: the profile's views of that suffix, else the suffix."""
    named = [] if profile is None else [name for name, view in profile.views.items() if view.suffix == suffix]
    return named or [suffix]


def _plain(value: Any) -> Any:  # noqa: ANN401 - a table cell
    """Return a table cell as a JSON value: a numpy scalar as its Python value, a missing number as None."""
    item = getattr(value, "item", None)
    value = item() if callable(item) and hasattr(value, "dtype") else value
    return None if isinstance(value, float) and math.isnan(value) else value


def _decoded_audio(value: object) -> bool:
    """Whether `value` is the cell of a decoded Hugging Face `Audio` feature."""
    return (isinstance(value, Mapping) and "array" in value) or hasattr(value, "get_all_samples")


def _embedded_audio(value: object) -> bool:
    """Whether `value` is a cell holding audio bytes, the Hub's `{"path", "bytes"}` of a parquet audio column."""
    return isinstance(value, Mapping) and value.get("bytes") is not None


def _input(key: str, column: str, value: Any) -> InputRef:  # noqa: ANN401 - a cell
    """Return a cell as an input: a `Path` or a not-decoded audio cell is a file, any other as `_ref`."""
    if isinstance(value, Mapping) and set(value) == {"path", "bytes"} and value["bytes"] is None:
        return FileInput(path=str(value["path"]))
    if _embedded_audio(value):
        raise UnsupportedCell(
            f"row {key!r} column {column!r} holds embedded audio bytes, which a record cannot hold; "
            "write them to files and give the paths (`from_hf(..., embedded=<directory>)` does)"
        )
    try:
        return _ref(value)
    except ValidationError as err:
        hint = (
            f"; cast an audio column first: cast_column({column!r}, Audio(decode=False))"
            if _decoded_audio(value)
            else ""
        )
        raise UnsupportedCell(
            f"row {key!r} column {column!r} holds {_described(value)}, not a path, a JSON value, a kernel value or a "
            f"list of kernel values{hint}"
        ) from err


def _described(value: object) -> str:
    """Return what `value` is, for a list with the types it holds: `a set`, `a list of list`."""
    held = " or ".join(sorted({type(v).__name__ for v in value})) if isinstance(value, list | tuple) else ""
    return f"a {type(value).__name__}" + (f" of {held}" if held else "")


def _on_disk(cell: Any, directory: Path | None) -> Any:  # noqa: ANN401 - a cell
    """Return `cell`, or when it holds audio bytes and `directory` is given, the file of them written there."""
    if directory is None or not _embedded_audio(cell):
        return cell
    data: bytes = cell["bytes"]
    root = content_identity(io.BytesIO(data))["root"]
    target = directory / (root.replace(":", "-") + Path(str(cell.get("path") or "")).suffix)
    directory.mkdir(parents=True, exist_ok=True)
    if not publish(target, data) and content_identity(target)["root"] != root:
        raise EmbeddedFileChanged(f"{target} is named for other content than it holds; remove it and read again")
    return target.resolve()


def _label(key: str, column: str, value: Any) -> str:  # noqa: ANN401 - a cell
    """Return an entity cell as its label: a string, or an integer in decimal."""
    value = _plain(value)
    if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool)):
        return str(value)
    raise UnsupportedCell(f"row {key!r} column {column!r} is {value!r}; an entity is a string or an integer")


def _shorthand(profile: DatasetProfile | None, entities: Sequence[str]) -> DatasetProfile | None:
    """Return `profile`, or the profile whose entities are the columns `entities`, outermost first."""
    if profile is not None and entities:
        raise ValueError("give a profile or entities, not both")
    if not entities:
        return profile
    return DatasetProfile(name="columns", entities={c: EntitySpec(source=c, level=i) for i, c in enumerate(entities)})


def profile_columns(profile: DatasetProfile | None) -> set[str]:
    """Return the columns a row holds for `profile`'s entities and sidecar fields; the others are inputs."""
    if profile is None:
        return set()
    return {s.source for s in profile.entities.values()} | {p.split(".")[0] for p in profile.sidecar.values()}


def _record(key: str, row: Mapping[str, Any], profile: DatasetProfile | None) -> Record:
    """Return the record `row` is: under `profile`, entities, sidecar and inputs as it maps them."""
    if profile is None:
        return Record(id=key, inputs={c: _input(key, c, v) for c, v in row.items()})
    for spec in profile.entities.values():
        if spec.source not in row:
            raise ValueError(f"row {key!r} has no column {spec.source!r}")
    taken = profile_columns(profile)
    return Record(
        id=key,
        entities={name: _label(key, spec.source, row[spec.source]) for name, spec in profile.entities.items()},
        inputs={
            name: _input(key, column, value)
            for column, value in row.items()
            if column not in taken
            for name in view_names(profile, column)
        },
        sidecar=sidecar_fields(profile, row),
    )


def from_mapping(
    mapping: Mapping[str, Mapping[str, Any]], *, profile: DatasetProfile | None = None, entities: Sequence[str] = ()
) -> Dataset:
    """Return a dataset of the rows in `mapping`, by record id: each row maps a column to its value.

    Without a profile every column is an input. Under `profile`, an entity is read from the column its `source`
    names, a sidecar field from the key path in its columns, and every other column is an input, named by the view
    of that suffix if the profile has one. `entities` is shorthand for a profile naming those columns as entities,
    outermost first. An input given as a `Path`, or as a not-decoded audio cell, is a file used as given; any other
    value is a JSON value, a kernel value or a list of kernel values, which the port it binds reads as one input.
    Kernel values stay in memory, so a run over them cannot be resumed by another process; a path, or a value's
    `json_form`, can.

    Raises:
        NoRecordings: if `mapping` is empty.
        ValueError: if a row lacks a column the profile reads, or `profile` and `entities` are both given.
        UnsupportedCell: if an entity cell is not a string or an integer (a missing one included), or an input
            is neither a path, a JSON value, a kernel value nor a list of kernel values.
    """
    chosen = _shorthand(profile, entities)
    records = [_record(str(key), row, chosen) for key, row in mapping.items()]
    if not records:
        raise NoRecordings("no records: the mapping is empty")
    return RecordSet(records)


def from_frame(
    frame: Any,  # noqa: ANN401 - a pandas DataFrame, which is not imported
    *,
    id_column: str = "id",
    profile: DatasetProfile | None = None,
    entities: Sequence[str] = (),
) -> Dataset:
    """Return a dataset of the rows of `frame`, a pandas DataFrame: `id_column` is the id, the rest as `from_mapping`.

    A cell is read as its plain Python value, a missing number as None.

    Raises:
        NoRecordings: if `frame` has no rows.
        ValueError: if `id_column` is not a column or two rows share an id; as `from_mapping`.
        UnsupportedCell: as `from_mapping`.
    """
    if id_column not in frame.columns:
        raise ValueError(f"the frame has no column {id_column!r}: {list(frame.columns)}")
    rows = frame.to_dict("records")
    if not rows:
        raise NoRecordings("no records: the frame has no rows")
    ids = [_label(f"#{i}", id_column, row[id_column]) for i, row in enumerate(rows)]
    if len(set(ids)) != len(ids):
        raise ValueError(f"record ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
    return from_mapping(
        {i: {c: _plain(v) for c, v in row.items() if c != id_column} for i, row in zip(ids, rows, strict=True)},
        profile=profile,
        entities=entities,
    )


def from_hf(
    dataset: Iterable[Mapping[str, Any]],
    *,
    columns: Mapping[str, str],
    profile: DatasetProfile | None = None,
    id_column: str = "id",
    embedded: Path | None = None,
) -> Dataset:
    """Return a dataset of the rows of `dataset`, a Hugging Face `datasets.Dataset` or any iterable of row mappings.

    `columns` maps each input name to the column it is read from, and `id_column` is the record id. Under `profile`
    the columns of its entities and sidecar fields are read too, as `from_mapping` reads them. Other columns are not
    read. An `Audio` column must be cast with `Audio(decode=False)`, so each cell is a path or, on a parquet dataset,
    holds its bytes: with `embedded`, a directory, the bytes are written there to a file named by their content, once,
    and the record's input is that file; without it such a cell is refused.

    Raises:
        NoRecordings: if `dataset` has no rows.
        ValueError: if a row lacks `id_column` or a column named, or two rows share an id; as `from_mapping`.
        UnsupportedCell: as `from_mapping`; a decoded or embedded audio cell is one.
    """
    wanted = {**{column: column for column in profile_columns(profile)}, **columns}
    if shared := profile_columns(profile) & set(columns):
        raise ValueError(f"an input and an entity or sidecar column share a name: {sorted(shared)}")
    mapping: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(dataset):
        absent = [c for c in (id_column, *wanted.values()) if c not in row]
        if absent:
            raise ValueError(f"row {index} has no column {absent[0]!r}")
        key = _label(f"#{index}", id_column, row[id_column])
        if key in mapping:
            raise ValueError(f"record ids repeat: {[key]}")
        mapping[key] = {name: _on_disk(row[column], embedded) for name, column in wanted.items()}
    if not mapping:
        raise NoRecordings("no records: the rows are empty")
    return from_mapping(mapping, profile=profile)


def build_manifest(
    dataset: Dataset, ports: Mapping[str, str], *, bind: Mapping[str, str] | None = None
) -> InputManifest:
    """Return the manifest of `dataset` for a graph whose inputs are `ports`, as port name to port type.

    See `sourced_manifest`, which also returns what each row's inputs were read from.
    """
    return sourced_manifest(dataset, ports, bind=bind)[0]


def record_bind(
    dataset: Dataset, ports: Iterable[str], bind: Mapping[str, str] | None = None, optional: Collection[str] = ()
) -> dict[str, str]:
    """Return `bind` with the one port that has no input bound to the records' single input.

    A port reads `bind[port]`, else the record input of its name. When exactly one port has neither, every record has
    exactly one input, of one name, and no other port reads it, that port binds to it. A port in `optional` has no
    input in a record that lacks it, and binds automatically to none.

    Raises:
        ValueError: if `bind` gives a port in `optional` a name no record has; if another port has neither and does
            not bind automatically; the message names the cause, and the `bind` to pass when exactly one input every
            record has, unread by another port, fits.
    """
    chosen, ports, records = dict(bind or {}), list(ports), list(dataset.records())
    for port in (p for p in ports if p in optional and p in chosen):
        if records and all(chosen[port] not in r.inputs for r in records):
            names = sorted({name for r in records for name in r.inputs})
            raise ValueError(
                f"bind gives port {port!r} the input {chosen[port]!r}, which no record has; they have {names}"
            )
    ports = [p for p in ports if p not in optional or any(chosen.get(p, p) in r.inputs for r in records)]
    unbound = [p for p in ports if p not in (*chosen, *optional) and any(p not in r.inputs for r in records)]
    if not unbound:
        return chosen
    read = {chosen.get(p, p) for p in ports if p not in unbound}
    shapes = sorted({tuple(sorted(r.inputs)) for r in records})
    shared = sorted(set.intersection(*(set(r.inputs) for r in records)))
    fits = [n for n in shared if n not in read]
    if len(unbound) == 1 and shapes == [tuple(fits)] and len(fits) == 1:
        return {**chosen, unbound[0]: fits[0]}
    lacking = [r.id for r in records if any(p not in r.inputs for p in unbound)]
    some = f" in {len(lacking)} of {len(records)} records, first {lacking[0]!r}" if len(lacking) < len(records) else ""
    missing = f"no input {', '.join(map(repr, unbound))}{some}"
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


def _value_of(dataset: Dataset, ref: FileInput | ValueInput | HeldInput, port: str, port_type: str) -> object:
    """Return what `bind_input` reads an input from: the path of a file, or the value.

    Raises:
        ValueError: a file input is bound to a port type not read from a path.
    """
    if not isinstance(ref, FileInput):
        return list(ref.value) if isinstance(ref.value, tuple) else ref.value
    if port_type not in kernel_types() or port_type == "Text":
        raise ValueError(f"port {port!r} is a {port_type}, which is not read from a file")
    return dataset.locate(ref.path)


def sourced_manifest(  # noqa: PLR0913 - the dataset and what binds its records
    dataset: Dataset,
    ports: Mapping[str, str],
    *,
    bind: Mapping[str, str] | None = None,
    accepting: Collection[str] = (),
    clocks: ClocksGiven | None = None,
    placed: Collection[str] = (),
    open_stored: OpenStored | None = None,
    optional: Collection[str] = (),
) -> tuple[InputManifest, list[dict[str, object]], dict[InputIdentity, object]]:
    """Return the manifest of `dataset` for a graph of inputs `ports`, each row's input sources by port and live values.

    A source is what `bind_input` reads the input from: the file's path as text, or the JSON value; an input held in
    memory is `{"memory": <identity>}`, its value the live value of that identity. An output of a stored result is
    opened by `open_stored`, which gives its source.

    Each port binds to the record input of the same name; `bind[port]` names another input instead (for a layout, a
    suffix); a single port named for no input binds to the records' single input (`record_bind`). A file input is
    read as `bind_input` reads a path for the port's type, so its identity is the one a run keys on and comes from
    the file's content. An `Absent` is given only to a port in `accepting`. `clocks` holds the run's other inputs
    and `placed` the ports that a task keys a clip's place by (`refuse_two_clocks`). A record without the input of a
    port in `optional` leaves it out: its row and its sources lack the port.

    Raises:
        InputMismatch, InputUnreadable: as `bind_input`, `refuse_absent` and `refuse_two_clocks`, naming the record.
        ValueError: if a record has no input for a port, or a file input is bound to a port type not read from a path.
    """
    chosen = record_bind(dataset, ports, bind, optional)
    rows = []
    sources: list[dict[str, object]] = []
    live: dict[InputIdentity, object] = {}
    clocks = {} if clocks is None else clocks
    for record in dataset.records():
        identities: dict[str, InputIdentity] = {}
        read: dict[str, object] = {}
        for port, port_type in ports.items():
            ref = record.inputs.get(chosen.get(port, port))
            if port in optional and (ref is None or (isinstance(ref, ValueInput) and ref.value is None)):
                continue
            if ref is None:
                raise ValueError(
                    f"record {record.id!r} has no input for port {port!r} (looked for {chosen.get(port, port)!r}); "
                    f"it has {sorted(record.inputs)}"
                )
            if isinstance(ref, StoredInput):
                if open_stored is None:
                    raise ValueError(f"record {record.id!r} names a stored output, and no store is given")
                with naming(f"record {record.id!r}"):
                    opened = open_stored(ref, port_type)
                if opened.identity is not None:
                    where = f"input {port!r} of record {record.id!r}"
                    clocks.setdefault(opened.identity, GivenInput(where, None, [None], False))
                    identities[port], read[port] = opened.identity, opened.source
                    continue
                value = opened.value
            else:
                value = _value_of(dataset, ref, port, port_type)
            with naming(f"record {record.id!r}"):
                identity, bound, _ = bind_input(port, port_type, value)
                refuse_absent({port: bound}, accepting)
            where = f"input {port!r} of record {record.id!r}"
            refuse_two_clocks(clocks, where, identity, bound, placed=port in placed)
            identities[port], read[port] = identity, value
            if isinstance(ref, HeldInput):
                live[identity], read[port] = bound, {"memory": identity}
            elif isinstance(ref, StoredInput):
                read[port] = opened.source
        rows.append(ManifestRow(id=record.id, entities=record.entities, inputs=identities))
        sources.append(read)
    return InputManifest(rows=tuple(rows)), sources, live
