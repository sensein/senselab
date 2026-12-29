"""Datasets: records of named inputs, the `Dataset` protocol, and the input manifest `input-manifest@1.0`.

A `Record` names its inputs, files under a dataset's root or values. A `Dataset` is read through `records`,
`entities`, `filter`, `shard`, `groups` and `layers`. `InputManifest` lists each record's id, entities and the content
identity of every input a graph binds; `InputManifest.digest` identifies it and does not depend on where the root is.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Annotated, Any, ClassVar, Final, Literal, Protocol

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    JsonValue,
    PlainSerializer,
    PlainValidator,
    StringConstraints,
    model_validator,
)
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr
from senselab_core.kernel.formats import INPUT_MANIFEST_FORMAT, FormatTag, Formatted, later_minor
from senselab_core.kernel.identity import InputIdentity, OutputIdentity, Params
from senselab_core.kernel.time import ClockFrame
from senselab_core.kernel.wire import from_wire_form, wire_form

MANIFEST_DIGEST_TAG = "input-manifest@1"
"""The identity tag of an input manifest's canonical JSON."""

IgnoredReason = Literal[
    "outside-layout",
    "derivative",
    "symlink-out-of-root",
    "entity-mismatch",
    "caseless-collision",
    "unreadable",
    "other-kind",
    "sound-in-container",
    "linked-folder",
]
"""Why a file of a dataset's source is not one of its records."""

CONTAINER_SOUND: Final = "sound-in-container"
"""The reason of a file with sound that has to be taken out of a container first."""

DATA_LOSS: frozenset[IgnoredReason] = frozenset(
    {"symlink-out-of-root", "unreadable", "caseless-collision", CONTAINER_SOUND, "linked-folder"}
)
"""The reasons a file may be data the run silently misses or misattributes; a plan refuses them unless acknowledged."""

RecordId = Annotated[str, StringConstraints(min_length=1)]
"""A record's id, stable across runs: the root-relative POSIX path of a file in a layout, the given id in memory."""


class FileInput(Frozen):
    """An input read from a file: `path` is POSIX text relative to the dataset root, or as given without a root."""

    path: NonEmptyStr


class ValueInput(Frozen):
    """An input given as a value: a path as text for a port read from a file, or the value itself."""

    value: JsonValue


def _kernel_value(value: object) -> Frozen:
    found = from_wire_form(value) if isinstance(value, Mapping) else value
    if not isinstance(found, Frozen):
        raise ValueError(f"a {type(found).__name__} is not a kernel value")  # noqa: TRY004 - pydantic reads ValueError
    return found


KernelValue = Annotated[Any, PlainValidator(_kernel_value), PlainSerializer(wire_form)]
"""A kernel value held as it is, given as itself or as its wire form."""


def _listed(value: object) -> object:
    if not isinstance(value, list | tuple):
        raise ValueError(f"a {type(value).__name__} is not a list")  # noqa: TRY004 - pydantic reads ValueError
    return value


class HeldInput(Frozen):
    """An input held in memory: a kernel value, or a list of them for a port that takes a list."""

    value: KernelValue | Annotated[tuple[KernelValue, ...], BeforeValidator(_listed)]


class StoredInput(Frozen):
    """An input that is output `port` of a stored result, or item `item` of a list there.

    `checksum` and `fingerprint` are the address of the result's entry and `outputs` its output identity. `frame` holds
    the live anchors of the clocks the stored value carries, and `item_frames` those of each member of a list.
    """

    checksum: NonEmptyStr
    fingerprint: NonEmptyStr
    outputs: OutputIdentity
    port: NonEmptyStr
    item: Annotated[int, Field(ge=0)] | None = None
    frame: ClockFrame = ClockFrame()
    item_frames: tuple[ClockFrame, ...] = ()


InputRef = FileInput | ValueInput | HeldInput | StoredInput
"""What a record's input names: a file, a JSON value, a value held in memory or an output of a stored result."""


class Record(Frozen):
    """One item of a dataset: its id, its entities, its named inputs and its sidecar metadata.

    `sidecar` is read from files beside the data and is not part of a manifest's identity.
    """

    id: RecordId
    entities: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    inputs: Annotated[Mapping[str, InputRef], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    sidecar: Params = FrozenMapping({})


class Dataset(Protocol):
    """Records a graph runs over."""

    @property
    def ignored(self) -> Mapping[IgnoredReason, tuple[str, ...]]:
        """Return the files of its source that are not records, as paths by reason; a cut keeps them all."""
        ...

    def locate(self, path: str) -> str:
        """Return the file system path of a `FileInput.path` of this dataset."""
        ...

    def records(self) -> Iterator[Record]:
        """Yield the records sorted by id."""
        ...

    def entities(self) -> Mapping[str, tuple[str, ...]]:
        """Return each entity name with the sorted values it takes."""
        ...

    def filter(self, **entities: str | Sequence[str]) -> "Dataset":
        """Return the records whose entity `name` is the given value, or one of the given values."""
        ...

    def shard(self, by: str, index: int, count: int) -> "Dataset":
        """Return shard `index` of `count`: the records whose entity `by` hashes to `index`, a value never split.

        Raises:
            ValueError: if `index` is outside `[0, count)` or a record has no entity `by`.
        """
        ...

    def groups(self, by: str) -> Iterator[tuple[str, "Dataset"]]:
        """Yield `(value, dataset)` for each value the entity `by` takes, sorted, each dataset all records of it.

        The groups partition the records and a value is never split, so a shard or filter of a group is closed under
        `by` (I-7).

        Raises:
            ValueError: if a record has no entity `by`.
        """
        ...

    def layers(self) -> Mapping[str, "Dataset"]:
        """Return the annotation layers beside the records, by name; none of their records is one of this dataset's."""
        ...


class ManifestRow(Frozen):
    """One record of a manifest: its id, its entities and the identity of each bound input."""

    id: RecordId
    entities: Annotated[Mapping[str, str], AfterValidator(FrozenMapping), PlainSerializer(dict)]
    inputs: Annotated[Mapping[str, InputIdentity], AfterValidator(FrozenMapping), PlainSerializer(dict)]


class InputManifest(Formatted):
    """An `input-manifest@1.0` document: rows sorted by id, one per record, identified by `digest`."""

    format: FormatTag = INPUT_MANIFEST_FORMAT
    port_value: ClassVar[bool] = False
    rows: tuple[ManifestRow, ...] = ()

    @model_validator(mode="after")
    def _sorted_unique(self) -> "InputManifest":
        ids = [r.id for r in self.rows]
        if ids != sorted(set(ids)):
            raise ValueError("manifest rows are sorted by id, each id once")
        return self

    def digest(self) -> str:
        """Return `identity_digest("input-manifest@1", {"rows": ...})`.

        Raises:
            ValueError: if the manifest declares a later minor than `input-manifest@1.0`.
        """
        if later_minor(INPUT_MANIFEST_FORMAT, self.format):
            raise ValueError(f"a {self.format} manifest has fields a {INPUT_MANIFEST_FORMAT} reader does not hold")
        return identity_digest(MANIFEST_DIGEST_TAG, {"rows": self.model_dump(mode="json")["rows"]})
