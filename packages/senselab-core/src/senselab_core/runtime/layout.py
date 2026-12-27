"""The layout adapter: files of a tree laid out as a dataset profile declares, a BIDS-like layout by default.

It reads a structured layout (directories `key-label`, files `key-label_..._suffix.ext`), not BIDS as a standard: it
enforces what the profile and this layout state and nothing of the BIDS schema.
"""

import csv
import json
import os
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from senselab_core.kernel._base import FrozenMapping
from senselab_core.kernel.dataset import Dataset, FileInput, IgnoredReason, InputRef, Record
from senselab_core.kernel.dataset_profile import DatasetProfile, EntitySpec
from senselab_core.runtime.datasets import NoRecordings, RecordSet, sidecar_fields, view_names

_PAIR = re.compile(r"([a-z]+)-([A-Za-z0-9]+)")
_SUFFIX = re.compile(r"[A-Za-z0-9]+")
_RESERVED = frozenset({"datatype", "suffix", "extension"})
_DERIVATIVES = "derivatives"
_PIPELINE_DEPTH = 2
"""A file under `derivatives/<pipeline>/` has more path parts than this."""
_NOT_READ = frozenset({"sourcedata", "code"})
DEFAULT_ENTITIES: Mapping[str, EntitySpec] = FrozenMapping(
    {"sub": EntitySpec(source="sub", level=0), "ses": EntitySpec(source="ses", level=1)}
)
"""The entities of a tree read without a profile, or under one that lists none: the subject and session directories."""


class LayoutError(ValueError):
    """A tree the adapter refuses to read."""


class LayoutDataset(RecordSet):
    """A dataset read from a tree laid out as a profile declares.

    `ignored` holds, for each reason one occurred for, the sorted root-relative paths of the files of a requested
    extension that are not records. `layers()` holds one dataset per `derivatives/<pipeline>/`.
    """

    def __init__(
        self,
        records: Iterable[Record],
        root: Path,
        ignored: Mapping[IgnoredReason, tuple[str, ...]],
        layers: Mapping[str, Dataset] | None = None,
    ) -> None:
        """Hold `records` read under `root`, the files not read, and the annotation `layers`."""
        super().__init__(records, root, ignored)
        self._layers = FrozenMapping(layers or {})

    def layers(self) -> Mapping[str, Dataset]:
        """Return the annotation layers, `derivatives/<pipeline>/` each, by pipeline name."""
        return self._layers


def parse_name(stem: str) -> tuple[dict[str, str], str] | None:
    """Return the entities and the suffix of a file stem `key-value_..._suffix`, or None outside that grammar."""
    *pairs, suffix = stem.split("_")
    entities: dict[str, str] = {}
    for part in pairs:
        match = _PAIR.fullmatch(part)
        if match is None or match.group(1) in entities or match.group(1) in _RESERVED:
            return None
        entities[match.group(1)] = match.group(2)
    if not pairs or not _SUFFIX.fullmatch(suffix):
        return None
    return entities, suffix


def _checked(root: Path, relative: str, path: Path) -> None:
    try:
        target = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise LayoutError(f"{relative} is a broken or looping link") from exc
    if not target.is_relative_to(root):
        raise LayoutError(f"{relative} links outside {root}")


def _unread(root: Path, path: Path) -> IgnoredReason | None:
    """Return why the file or directory `path` cannot be read from under `root`, or None."""
    if not (path.is_symlink() or not path.exists()):
        return None
    try:
        target = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return "unreadable"
    return None if target.is_relative_to(root) else "symlink-out-of-root"


def _participants(root: Path) -> dict[str, dict[str, str]]:
    table = root / "participants.tsv"
    if not (table.is_symlink() or table.exists()):
        return {}
    _checked(root, table.name, table)
    with table.open(newline="", encoding="utf-8") as f:
        return {
            row["participant_id"]: dict(row) for row in csv.DictReader(f, delimiter="\t") if "participant_id" in row
        }


def _read_json(path: Path, root: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LayoutError(f"{path.relative_to(root).as_posix()} is not JSON") from exc
    if not isinstance(content, dict):
        raise LayoutError(f"{path.relative_to(root).as_posix()} is not a JSON object")
    return content


class _Sidecars:
    """The JSON files of a tree, read once per directory."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._levels: dict[Path, list[tuple[dict[str, str], str, int, Path]]] = {}

    def _level(self, directory: Path) -> list[tuple[dict[str, str], str, int, Path]]:
        if directory not in self._levels:
            found = []
            for candidate in sorted(directory.glob("*.json")):
                parsed = parse_name(candidate.stem)
                if parsed is not None:
                    _checked(self._root, candidate.relative_to(self._root).as_posix(), candidate)
                    found.append((parsed[0], parsed[1], len(parsed[0]), candidate))
            self._levels[directory] = found
        return self._levels[directory]

    def of(self, directory: Path, pairs: Mapping[str, str], suffix: str) -> dict[str, Any]:
        """Merge the JSON files that apply to a file, root first, within a directory fewer pairs first."""
        merged: dict[str, Any] = {}
        relative = directory.relative_to(self._root)
        for level in [self._root, *(self._root / Path(*relative.parts[: i + 1]) for i in range(len(relative.parts)))]:
            applicable = [
                (count, path)
                for named, kind, count, path in self._level(level)
                if kind == suffix and all(pairs.get(k) == v for k, v in named.items())
            ]
            for _, path in sorted(applicable, key=lambda item: (item[0], item[1].name)):
                merged.update(_read_json(path, self._root))
        return merged


class _Layout:
    """Where a file may be and what its name must say, from a profile's entities: directories in level order."""

    def __init__(self, profile: DatasetProfile | None) -> None:
        entities = (profile.entities if profile is not None else {}) or DEFAULT_ENTITIES
        ordered = sorted(entities.items(), key=lambda item: item[1].level)
        self.sources = [spec.source for _, spec in ordered]
        self.names = {spec.source: name for name, spec in ordered}
        if len({s.level for _, s in ordered}) != len(ordered) or len(set(self.sources)) != len(ordered):
            raise LayoutError("a profile's entities each have their own level and source")
        if _RESERVED & set(entities):
            raise LayoutError(f"entity names {sorted(_RESERVED & set(entities))} are structural")
        self.profile = profile

    def read(self, parts: tuple[str, ...], pairs: Mapping[str, str]) -> IgnoredReason | dict[str, str]:
        """Return the entities of the file at `parts` named `pairs`, or why it is not a record."""
        directories = parts[:-2]
        placed: dict[str, str] = {}
        for part in directories:
            match = _PAIR.fullmatch(part)
            if match is None or match.group(1) not in self.names or match.group(1) in placed:
                return "outside-layout"
            placed[match.group(1)] = match.group(2)
        if list(placed) != [s for s in self.sources if s in placed] or self.sources[0] not in placed:
            return "outside-layout"
        if {s: pairs[s] for s in self.sources if s in pairs} != placed:
            return "entity-mismatch"
        entities = {self.names[s]: label for s, label in placed.items()}
        others = {k: v for k, v in pairs.items() if k not in self.names}
        if set(entities) & set(others):
            return "outside-layout"
        return {**entities, **others}

    def inputs(self, kind: str, ref: InputRef) -> dict[str, InputRef]:
        """Return a file of suffix `kind`'s inputs: one per view of that suffix, else one named for it."""
        return {name: ref for name in view_names(self.profile, kind)}

    def sidecar(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Return the sidecar a record holds: `raw` as read, or under a profile the fields it maps."""
        return sidecar_fields(self.profile, raw)


@dataclass
class _Files:
    """The files of a requested extension of a tree: the raw ones, and each derivative pipeline's."""

    raw: list[Path] = field(default_factory=list)
    derived: dict[str, list[Path]] = field(default_factory=dict)
    ignored: dict[IgnoredReason, list[str]] = field(default_factory=dict)

    def refuse(self, reason: IgnoredReason, relative: str) -> None:
        self.ignored.setdefault(reason, []).append(relative)


def _extension(name: str, extensions: tuple[str, ...]) -> str | None:
    """Return the longest of `extensions` that `name` ends with, ignoring case, in lower case; None if none."""
    ends = [e for e in extensions if name.lower().endswith(e)]
    return max(ends, key=len) if ends else None


def _walk(root: Path, extensions: tuple[str, ...], files: _Files) -> dict[str, list[Path]]:
    """Return the files of `extensions` under `root` by normalised name, counting the links and directories not read."""

    def unreadable(error: OSError) -> None:
        files.refuse("unreadable", Path(str(error.filename)).relative_to(root).as_posix())

    named: dict[str, list[Path]] = {}
    for directory, dirs, names in os.walk(root, onerror=unreadable):
        here = Path(directory)
        kept = []
        for d in sorted(dirs):
            path = here / d
            if d.startswith(".") or (here == root and d in _NOT_READ):
                continue
            if not path.is_symlink():
                kept.append(d)
            elif (reason := _unread(root, path)) is not None:
                files.refuse(reason, path.relative_to(root).as_posix())
        dirs[:] = kept
        for name in names:
            if _extension(name, extensions) is not None:
                key = unicodedata.normalize("NFC", (here / name).relative_to(root).as_posix()).casefold()
                named.setdefault(key, []).append(here / name)
    return named


def _collect(root: Path, extensions: tuple[str, ...]) -> _Files:
    """Walk `root` less dot directories, `sourcedata` and `code`, and sort its files of `extensions` into `_Files`."""
    files = _Files()
    for paths in _walk(root, extensions, files).values():
        for path in paths:
            relative = path.relative_to(root).parts
            if len(paths) > 1:
                files.refuse("caseless-collision", "/".join(relative))
            elif (reason := _unread(root, path)) is not None:
                files.refuse(reason, "/".join(relative))
            elif relative[0] == _DERIVATIVES:
                files.refuse("derivative", "/".join(relative))
                if len(relative) > _PIPELINE_DEPTH:
                    files.derived.setdefault(relative[1], []).append(path)
            else:
                files.raw.append(path)
    return files


@dataclass(frozen=True)
class _Query:
    """What a read keeps: the extensions asked for, and the datatype and suffix when given."""

    extensions: tuple[str, ...]
    datatype: str | None
    suffix: str | None


def _records(
    root: Path, base: Path, paths: Iterable[Path], grammar: _Layout, query: _Query
) -> tuple[list[Record], dict[IgnoredReason, list[str]]]:
    """Return the records of `paths`, files of the tree at `base` in the dataset at `root`, and those that are not."""
    participants = _participants(base)
    sidecars = _Sidecars(base)
    records: dict[frozenset[tuple[str, str]], Record] = {}
    refused: dict[IgnoredReason, list[str]] = {}
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        extension = _extension(path.name, query.extensions) or ""
        parsed = parse_name(path.name[: -len(extension)])
        read = grammar.read(path.relative_to(base).parts, parsed[0]) if parsed is not None else "outside-layout"
        if isinstance(read, str) or parsed is None:
            refused.setdefault(read if isinstance(read, str) else "outside-layout", []).append(relative)
            continue
        pairs, kind = parsed
        place = path.parent.name
        if query.datatype not in (None, place) or query.suffix not in (None, kind):
            continue
        first = grammar.sources[0]
        raw = {k: v for k, v in participants.get(f"{first}-{pairs[first]}", {}).items() if k != "participant_id"}
        raw.update(sidecars.of(path.parent, pairs, kind))
        full = {**read, "datatype": place, "suffix": kind, "extension": extension}
        if frozenset(full.items()) in records:
            raise LayoutError(f"{relative} has the same entities as {records[frozenset(full.items())].id}")
        records[frozenset(full.items())] = Record(
            id=unicodedata.normalize("NFC", relative),
            entities=full,
            inputs=grammar.inputs(kind, FileInput(path=relative)),
            sidecar=grammar.sidecar(raw),
        )
    return list(records.values()), refused


def layout_dataset(
    root: Path,
    *,
    profile: DatasetProfile | None = None,
    datatype: str | None = None,
    suffix: str | None = None,
    extensions: tuple[str, ...] = (".wav", ".flac"),
) -> LayoutDataset:
    """Return the files of the layout at `root` with one of `extensions`, one record per file.

    A file is read only at `<key-label>/.../<datatype>/<name>`: the directories are the profile's entities in level
    order (`sub`, `ses` without a profile or under one listing none), the first required, and the name is
    `key-value_..._suffix.ext`, matched whole, with no dot in the stem and each of those entities equal to its
    directory's. Every other file of those extensions is counted in `ignored` under its reason; none is read in dot
    directories, `sourcedata` or `code`, or behind a link. Files under `derivatives/` are never records: they are
    `ignored` as derivatives, and `layers()` holds each `derivatives/<pipeline>/` read the same way.

    The conventions fixed in the adapter, which a profile does not declare: a directory or name part is
    `<lowercase key>-<alphanumeric label>`, parts of a name are joined by `_` and the last, the suffix, is
    alphanumeric; the first entity's `participants.tsv` row, keyed `<key>-<label>`, joins a record's sidecar; the
    JSON files named like the file's own parts apply to it; `derivatives/` is the layers directory.

    A record's id is the file's root-relative POSIX path (NFC). Its entities are the profile's names for the
    directories' labels, the name's other `key-value` pairs, `datatype`, `suffix` and `extension`. Its inputs are the
    profile's views of the file's suffix, else one named by the suffix. Its sidecar is the `participants.tsv` row of
    its first entity and the JSON files that apply, nearer ones overriding; under a profile, only the fields
    `profile.sidecar` maps, by key path. `datatype` and `suffix` keep only matching files. `filter`, `shard` and
    `groups` return plain datasets with the same `ignored` and no `layers`.

    Raises:
        NoRecordings: if no file is a record.
        LayoutError: if a sidecar, a `participants.tsv` or a profile's entities are invalid, one of those files is a
            link leaving `root` or a broken one, or two files have the same entities.
    """
    root = root.resolve()
    query = _Query(tuple(e.lower() for e in extensions), datatype, suffix)
    grammar = _Layout(profile)
    files = _collect(root, query.extensions)
    records, refused = _records(root, root, files.raw, grammar, query)
    layers: dict[str, Dataset] = {}
    for pipeline, paths in sorted(files.derived.items()):
        found, _ = _records(root, root / _DERIVATIVES / pipeline, paths, grammar, query)
        layers[pipeline] = RecordSet(found, root)
    ignored = {
        reason: tuple(sorted([*files.ignored.get(reason, []), *refused.get(reason, [])]))
        for reason in sorted({*files.ignored, *refused})
    }
    if not records:
        counts = ", ".join(f"{len(paths)} {reason}" for reason, paths in ignored.items()) or "none"
        raise NoRecordings(
            f"no file in {root} is laid out as <key>-<label>/.../<datatype>/<name>_<suffix> with one of "
            f"{', '.join(query.extensions)}; files left out: {counts}. Dataset.files(folder) reads a plain folder"
        )
    return LayoutDataset(records, root, ignored, layers)
