"""The dataset profile `dataset-profile@1.0`: how a dataset's records are read, and the values fitted on it.

`runtime.datasets.load_dataset_profile` reads one through its layers. Task code reads a part of it only as a declared
profile slice `dataset.<section>.<key>` (`TaskSpec.profile_slices`), `<section>` one of `SECTIONS`.
"""

import math
import re
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Final, Literal, TypeVar

from pydantic import AfterValidator, BeforeValidator, Field, PlainSerializer, StringConstraints, model_validator

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, Rate, thawed
from senselab_core.kernel.formats import DATASET_PROFILE_FORMAT, FormatTag, Formatted
from senselab_core.kernel.identity import SLICE_PART
from senselab_core.kernel.signals import ChannelInfo, Hex64

SECTIONS: Final = ("entities", "sidecar", "views", "fitted", "artifacts")
"""The sections of a dataset profile a `dataset.` profile slice may name."""

FITTED_SLICE: Final = "dataset.fitted."
"""The prefix of a slice of a fitted value; one holding None at any depth makes its node absent, `unfitted`, at plan
time."""

ARTIFACT_SLICE: Final = "dataset.artifacts."
"""The prefix of a slice of one artifact, keyed by the artifact's sha256 alone (`keyed_value`)."""

ProfileKey = Annotated[str, StringConstraints(pattern=rf"^{SLICE_PART}$")]
"""A key of a section: one part of a slice's dotted path."""


V = TypeVar("V")
Section = Annotated[Mapping[ProfileKey, V], AfterValidator(FrozenMapping), PlainSerializer(dict)]
"""A read-only section of a profile, by key; serialised as a dict."""


def _fitted(value: object, path: str = "fitted") -> object:
    """Return `value` as a fitted value: a finite number, None, or a read-only mapping of keys to fitted values."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        bad = [k for k in value if not isinstance(k, str) or re.fullmatch(SLICE_PART, k) is None]
        if bad:
            raise ValueError(f"{path}: keys {bad} are not slice parts")
        return FrozenMapping({k: _fitted(v, f"{path}.{k}") for k, v in value.items()})
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{path}: {value!r} is not a finite number, None or a mapping")  # noqa: TRY004 - a value error
    return float(value)


Fitted = Annotated[
    Mapping[ProfileKey, Any], BeforeValidator(_fitted), AfterValidator(FrozenMapping), PlainSerializer(thawed)
]
"""The fitted section: each key a finite number, None (not yet fitted) or a mapping of the same."""


def keyed_value(name: str, value: Any) -> Any:  # noqa: ANN401 - a slice's JSON value
    """Return what the value of slice `name` enters a key as.

    An artifact enters as its sha256; a fitted value holding None at any depth as None, the unfitted value; any other
    value as it is.
    """
    if name.startswith(ARTIFACT_SLICE):
        return value["sha256"]
    return None if name.startswith(FITTED_SLICE) and unfitted(value) else value


def unfitted(value: object) -> bool:
    """Whether `value` is a fitted value not yet fitted: a None, or a mapping holding one at any depth."""
    if isinstance(value, Mapping):
        return any(unfitted(v) for v in value.values())
    return value is None


class EntitySpec(Frozen):
    """An entity of a record: the key it is read from (`source`) and its grouping level, 0 the outermost."""

    source: NonEmptyStr
    level: int = Field(ge=0)


class SeriesLayout(Frozen):
    """How a table file is a series: its time column and the unit it is in, its channels by column, its rate, its clock.

    A layout without a time column is regular at `rate`; one without a rate is timed by its time column, whose
    `time_unit` is `s`, `ms`, `us` or `ns`. A regular layout has no time unit.
    """

    time_column: NonEmptyStr | None = None
    time_unit: Literal["s", "ms", "us", "ns"] | None = None
    columns: Annotated[Mapping[NonEmptyStr, ChannelInfo], AfterValidator(FrozenMapping), PlainSerializer(dict)]
    rate: Rate | None = None
    clock_id: NonEmptyStr

    clock_fields: ClassVar[tuple[str, ...] | None] = ()

    @model_validator(mode="after")
    def _timed(self) -> "SeriesLayout":
        if self.time_column is None and self.rate is None:
            raise ValueError("a series layout states its time_column or rate")
        if (self.time_column is None) != (self.time_unit is None):
            raise ValueError("a series layout states a time_unit exactly when it has a time_column")
        return self


class ViewSpec(Frozen):
    """How a record's file of `suffix` becomes an input of kernel type `kind`; a table file also names its `layout`."""

    suffix: NonEmptyStr
    kind: NonEmptyStr
    layout: SeriesLayout | None = None


class ArtifactRef(Frozen):
    """A fitted-profile artifact: where it is and the sha256 of its bytes."""

    uri: NonEmptyStr
    sha256: Hex64


class DatasetProfile(Formatted):
    """A `dataset-profile@1.0` document.

    Attributes:
        name: The profile's name.
        entities: Each entity by name.
        sidecar: Each canonical field by name, as the key path it is read from in a record's sidecar.
        views: Each typed input a record's files give, by name.
        fitted: Each value fitted on the dataset, by name: a number, None (not yet fitted) or a mapping of the same.
        artifacts: Each fitted-profile artifact, by name.
    """

    format: FormatTag = DATASET_PROFILE_FORMAT
    port_value: ClassVar[bool] = False
    name: NonEmptyStr
    entities: Section[EntitySpec] = FrozenMapping({})
    sidecar: Section[NonEmptyStr] = FrozenMapping({})
    views: Section[ViewSpec] = FrozenMapping({})
    fitted: Fitted = FrozenMapping({})
    artifacts: Section[ArtifactRef] = FrozenMapping({})

    def sections(self) -> dict[str, Any]:
        """Return the sections `dataset.` slices are cut from, as JSON."""
        return self.model_dump(mode="json", include=set(SECTIONS))
