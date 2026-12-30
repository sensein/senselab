"""Wire forms of kernel values: plain data tagged with a format, which an isolated worker reads without the kernel.

A value's wire form is its `model_dump()` with `format` set to its registered tag (`WIRE_FORMATS`): nested
values are objects, arrays stay arrays (the worker codec sends them as `.npy` files), tuples are lists. A
regular group read from a file travels as `RegularGroup.decoded_from` builds it, its decoded samples with the file's
stamp, so it keeps the file's identity and no path reaches a worker. A `Video` travels as it is, its path and stamp
included: a worker reads the file and checks it against the stamp.
"""

from collections.abc import Mapping
from typing import Any

import numpy

from senselab_core.kernel._base import Frozen, FrozenMapping, array_form, is_array_form
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.formats import Formatted, FormatVerdict, check, reading
from senselab_core.kernel.media import Video, VideoBlob
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.reduced_embeddings import ReducedEmbeddings
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.results import (
    Annotation,
    Embedding,
    EmbeddingRows,
    Events,
    Intervals,
    LayerEmbeddings,
    Metric,
    RecognizerAgreement,
    TextSpans,
    Transcript,
    Trials,
)
from senselab_core.kernel.signals import (
    Accelerometry,
    Audio,
    PlainText,
    Recording,
    RegularGroup,
    RegularRecording,
    SourceReader,
)
from senselab_core.kernel.time import TimeMap
from senselab_core.kernel.word_agreement import WordAgreement
from senselab_core.kernel.word_comparison import WordComparison


def _tag(cls: type[Formatted]) -> str:
    return str(cls.model_fields["format"].default)


_FORMATTED: tuple[type[Formatted], ...] = (
    Absent,
    TimeMap,
    RecognizerAgreement,
    WordAgreement,
    WordComparison,
    OptionProbabilities,
    Annotation,
    Embedding,
    EmbeddingGroups,
    EmbeddingRows,
    LayerEmbeddings,
    ReducedEmbeddings,
    Intervals,
    Events,
    PlainText,
    Transcript,
    TextSpans,
    Trials,
    Metric,
    Video,
    VideoBlob,
)
_SIGNALS: dict[str, type[Frozen]] = {
    "recording@3.0": Recording,
    "audio@5.0": Audio,
    "accelerometry@1.0": Accelerometry,
    "regular-group@3.0": RegularGroup,
    "regular-recording@1.0": RegularRecording,
}
WIRE_FORMATS: Mapping[str, type[Frozen]] = FrozenMapping(_SIGNALS | {_tag(t): t for t in _FORMATTED})
"""The wire format of every kernel value a port may carry, by tag; a `Formatted` type's tag is its own format."""

RETIRED_WIRE_FORMATS = frozenset(
    {
        "recording@1",
        "audio@1",
        "regular-group@1",
        "recording@2",
        "audio@2",
        "audio@3",
        "regular-group@2",
        "metric@1",
        "embedding-groups@1",
        "transcript@1",
        "transcript@2",
        "intervals@1",
        "intervals@2",
        "events@1",
        "video@1",
        "video-blob@1",
        "video@2",
        "video-blob@2",
    }
)
"""Wire formats 2.x no longer reads, as `<name>@<major>`."""
WIRE_MIGRATION_STATEMENT = "specs/20261030-140022-senselab-2x-api/migration-ledger.md#retired-wire-formats"
"""Where the statement on retired wire formats is: they are not read; re-reading the source migrates."""


class WireFormatRetired(ValueError, Refused):
    """A wire form in a retired format (`RETIRED_WIRE_FORMATS`).

    Attributes:
        found: The format tag the form declares.
    """

    def __init__(self, found: str) -> None:
        """Name the declared format and the migration statement."""
        super().__init__(
            f"a wire form declares the retired format {found}; it is not read, and migrating a value is re-reading"
            f" its source or recomputing it under this version. See {WIRE_MIGRATION_STATEMENT}"
        )
        self.found = found


_TAGS: Mapping[type[Frozen], str] = FrozenMapping({t: tag for tag, t in WIRE_FORMATS.items()})

TYPE_TAGS: frozenset[str] = frozenset(tag.split(".", 1)[0] for tag in WIRE_FORMATS)
"""Every kernel type with a wire format, as `<name>@<major>`: the names an identity policy keys its hashers by."""


def type_tag(cls: type) -> str | None:
    """Return the kernel type `<name>@<major>` of `cls`, or None when `cls` has no wire format."""
    tag = _TAGS.get(cls)
    return None if tag is None else tag.split(".", 1)[0]


def wire_form(value: Frozen, reader: SourceReader | None = None) -> dict[str, Any]:
    """Return `value`'s wire form; a file-backed regular group is decoded by `reader` into held samples.

    Raises:
        ValueError: if `value`'s type has no wire format, or it holds a file-backed group and `reader` is None.
        StaleSource: if a file changed since it was stamped.
    """
    tag = _TAGS.get(type(value))
    if tag is None:
        raise ValueError(f"{type(value).__name__} has no wire format; registered: {sorted(WIRE_FORMATS)}")
    form = value.model_dump()
    if isinstance(value, RegularGroup):
        form = _held(value, reader)
    elif isinstance(value, Recording):
        groups = value.groups.items()
        form["groups"] = {n: _held(g, reader) if isinstance(g, RegularGroup) else g.model_dump() for n, g in groups}
    return {**form, "format": value.format if isinstance(value, Formatted) else tag}


def _held(group: RegularGroup, reader: SourceReader | None) -> dict[str, Any]:
    if group.source is None:
        return group.model_dump()
    if reader is None:
        raise ValueError(f"{group.source} is a source group; read it through a SourceReader")
    return RegularGroup.decoded_from(group, reader).model_dump()


def json_form(value: object, reader: SourceReader | None = None) -> Any:  # noqa: ANN401 - a JSON value
    """Return `value` as JSON that reads back as the same value: a kernel value, its wire form, or a list of them.

    Each array is written as its dtype, shape and values (`array_form`), so its number type is kept. A file-backed
    regular group is decoded by `reader`.

    Raises:
        ValueError: as `wire_form`, or an array has no JSON form.
    """
    if isinstance(value, Frozen):
        value = wire_form(value, reader)
    if isinstance(value, numpy.ndarray):
        return array_form(value)
    if isinstance(value, Mapping):
        return {k: json_form(v, reader) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_form(v, reader) for v in value]
    return value.item() if isinstance(value, numpy.generic) else value


_CONTAINERS = (dict, list, tuple)
"""The types of the JSON values that hold others."""


def holds_array_form(value: object) -> bool:
    """Whether the JSON `value` holds an array written by `json_form`, at any depth."""
    pending: list[Any] = [value] if isinstance(value, _CONTAINERS) else []
    while pending:
        held = pending.pop()
        if isinstance(held, dict):
            if is_array_form(held):
                return True
            held = held.values()
        pending += [v for v in held if isinstance(v, _CONTAINERS)]
    return False


def from_wire_form(form: Mapping[str, Any]) -> Frozen:
    """Return the kernel value a wire form holds, read by the registered type of its tag's name and major version.

    An array of the form is an array, its JSON form (`json_form`) or a list, whose numbers are read as numpy reads them.

    Raises:
        WireFormatRetired: if `form`'s format is retired.
        ValueError: if `form` has no `format` naming a registered wire format of a readable version.
        pydantic.ValidationError: if the fields do not validate as that type.
    """
    found = form.get("format")
    verdicts = {tag: check(tag, found, RETIRED_WIRE_FORMATS) for tag in WIRE_FORMATS}
    tag = next((tag for tag, v in verdicts.items() if v is FormatVerdict.ACCEPTED), None)
    if tag is None and FormatVerdict.RETIRED in verdicts.values():
        raise WireFormatRetired(str(found))
    if tag is None:
        raise ValueError(f"no wire format reads {found!r}; registered: {sorted(WIRE_FORMATS)}")
    cls = WIRE_FORMATS[tag]
    fields = dict(form)
    if not issubclass(cls, Formatted):
        del fields["format"]
    with reading(tag, found):
        return cls.model_validate(fields)
