"""The runtime catalogue: the models a task can name, each pinned by identity and carrying its license (`catalogue@2`).

An entry is `{id, revision, tasks, backends, stacks, license, default_for}`, and may hold `max_input` (the longest
audio it takes), `files` (the sha256 of files its revision holds, which a loader checks) and `precision` (that of a
quantized checkpoint). `revision` is a 40-hex commit or a 64-hex weights digest, never a ref. `license.expression` is
an SPDX expression; its flags are derived (`senselab_core.runtime.licenses`) and a flag written in the file must equal
the derived one. `Catalogue.load` takes YAML text or a `Path`; the packaged catalogue belongs to `senselab`.
"""

import keyword
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator
from senselab_worker.digest import COMMIT_HEX, SHA256_HEX
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr, ignoring_unknown_fields, value_digest
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.formats import (
    CATALOGUE_FORMAT,
    RETIRED_CATALOGUE_FORMATS,
    FormatTag,
    Formatted,
    FormatVerdict,
    check,
    later_minor,
)
from senselab_core.kernel.identity import ModelRef, ModelSource, ResolvedModel
from senselab_core.kernel.languages import LanguageCode
from senselab_core.kernel.license import License
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.licenses import license_record

_FLAGS = ("commercial_use", "copyleft", "attribution")


def backend_params_digest(params: BaseModel) -> str:
    """Return the digest of a backend's params as a pool call sends them (`model_dump(mode="json")`)."""
    return value_digest("backend-params", params.model_dump(mode="json"))


BATCH_INVARIANCE_FORMAT = "catalogue@2.1"
"""The catalogue format that added `batch_invariance`."""
INPUT_FORMAT = "catalogue@2.2"
"""The catalogue format that added an entry's `input`."""
PRECISION_FORMAT = "catalogue@2.3"
"""The catalogue format that added an entry's `precision`."""
UNCLEAR_FORMAT = "catalogue@2.4"
"""The catalogue format that added an entry's `unclear`."""
UNUSED_FORMAT = "catalogue@2.5"
"""The catalogue format that added an entry's `unused`."""
LANGUAGES_FORMAT = "catalogue@2.6"
"""The catalogue format that added an entry's `languages`."""
WHY_DEFAULT_FORMAT = "catalogue@2.7"
"""The catalogue format that added an entry's `why_default`."""
NAME_FORMAT = "catalogue@2.8"
"""The catalogue format that added an entry's `name` and `gives`."""


class UnknownModel(KeyError):
    """The catalogue has no such entry or default."""


class CatalogueFormatRetired(ValueError, Refused):
    """A catalogue in a retired format; its entries are rewritten as the current format."""

    def __init__(self, found: str) -> None:
        """Name the declared format."""
        super().__init__(
            f"the catalogue declares the retired format {found}; it is not read. Rewrite it as {CATALOGUE_FORMAT}:"
            " drop each entry's inline resources"
        )
        self.found = found


def _license(raw: Mapping[str, Any]) -> License:
    given = dict(raw)
    try:
        expression, source, verified, gated = (given.pop(k) for k in ("expression", "source", "verified", "gated"))
    except KeyError as err:
        raise ValueError(f"a license needs expression, source, verified and gated; missing {err}") from err
    unknown = set(given) - set(_FLAGS)
    if unknown and not ignoring_unknown_fields():
        raise ValueError(f"a license holds no field {sorted(unknown)}")
    given = {k: v for k, v in given.items() if k not in unknown}
    return license_record(expression, source=source, verified=verified, gated=gated, flags=given)


def _digests(files: Mapping[str, str]) -> Mapping[str, str]:
    bad = sorted(name for name, digest in files.items() if not SHA256_HEX.fullmatch(digest))
    if bad:
        raise ValueError(f"files {bad} are not 64-hex sha256 digests")
    return files


class MaxInput(Frozen):
    """The longest audio a model takes: `samples` at `sampling_rate` Hz."""

    samples: int = Field(gt=0)
    sampling_rate: int = Field(gt=0)

    @property
    def seconds_ns(self) -> int:
        """The length in whole ns, rounded down."""
        return self.samples * NS_PER_S // self.sampling_rate


class ConfigSource(Frozen):
    """Where a value was read: `key` of the config `file` at the entry's pinned revision."""

    file: NonEmptyStr
    key: NonEmptyStr


class InputTarget(Frozen):
    """One input target of a model: its `value` and the `source` it was read from."""

    value: int | float | tuple[int, int] | str
    source: ConfigSource


INPUT_TARGETS: Mapping[str, tuple[type, ...]] = FrozenMapping(
    {
        "resolution": (int, tuple),
        "resolution_mode": (str,),
        "resolution_multiple": (int,),
        "fps": (int, float),
        "audio_rate": (int,),
        "audio_channels": (int,),
    }
)
"""The targets a model's `input` may hold, each with the types its value takes; the names are `video.standardize`'s."""


class ModelInput(Frozen):
    """What a model's processor takes as input, by target (`INPUT_TARGETS`); a target its config lacks is left out.

    Each target is read from the processor config of the entry's revision (`ConfigSource`), never recalled or assumed.
    """

    resolution: InputTarget | None = None
    resolution_mode: InputTarget | None = None
    resolution_multiple: InputTarget | None = None
    fps: InputTarget | None = None
    audio_rate: InputTarget | None = None
    audio_channels: InputTarget | None = None

    @model_validator(mode="after")
    def _typed(self) -> "ModelInput":
        stated = self.targets()
        if not stated:
            raise ValueError("an input names no target")
        for name, value in stated.items():
            if isinstance(value, bool) or not isinstance(value, INPUT_TARGETS[name]):
                raise ValueError(
                    f"input {name} is {value!r}, not a {' or '.join(t.__name__ for t in INPUT_TARGETS[name])}"
                )
        return self

    def targets(self) -> dict[str, Any]:
        """Return the value of each target the entry states, by name."""
        found = {name: getattr(self, name) for name in INPUT_TARGETS}
        return {name: t.value for name, t in found.items() if t is not None}


class ModelPrecision(Frozen):
    """The precision a quantized checkpoint fixes: the `value` a run records, and the config keys it was read from.

    `value` names the bits of the weights and of the activations, as `w4a16`.
    """

    value: str = Field(pattern=r"^w[0-9]+a[0-9]+$")
    source: tuple[ConfigSource, ...] = Field(min_length=1)


class MoreAccurate(Frozen):
    """A model that did better than a default: its id, the numbers of both, and where they are published."""

    model: NonEmptyStr
    measured: NonEmptyStr
    source: str = Field(pattern=r"^https://")


class WhyDefault(Frozen):
    """Why a model is the default of a task, in a sentence, and the model that was measured to be more accurate."""

    why: NonEmptyStr
    more_accurate: MoreAccurate | None = None


class CatalogueEntry(Frozen):
    """One model: its id, pinned identity, the tasks, backends and stacks that serve it, and its license.

    The `id` is a hub id, a URL or a file of a package (`ModelRef`). The `revision` of a hub id is a commit or a digest
    of the weights; that of the others is the sha256 of the file. `unclear` says why the terms of a model are unclear
    although its license is known. `unused` holds the patterns (`fnmatch`) of the files of a hub id's revision that no
    backend reads, which a fetch leaves out. `languages` holds the ISO 639 codes of the languages a model was made for;
    one that states none takes those of its backend. `why_default` says why it is the default of a
    task of `default_for`. `name` is the short name people write for it in code, a Python name that no other model of
    its tasks has and that stays when the revision moves. `gives` says in a few words what it gives,
    or what it gives in each of its tasks.
    """

    id: NonEmptyStr
    name: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    gives: NonEmptyStr | Annotated[Mapping[NonEmptyStr, NonEmptyStr], AfterValidator(FrozenMapping)] | None = None
    revision: NonEmptyStr
    tasks: tuple[NonEmptyStr, ...]
    backends: tuple[NonEmptyStr, ...]
    stacks: tuple[NonEmptyStr, ...]
    license: License
    default_for: tuple[NonEmptyStr, ...] = ()
    why_default: Annotated[Mapping[NonEmptyStr, WhyDefault], AfterValidator(FrozenMapping)] = FrozenMapping({})
    max_input: MaxInput | None = None
    input: ModelInput | None = None
    precision: ModelPrecision | None = None
    unclear: NonEmptyStr | None = None
    unused: tuple[NonEmptyStr, ...] = ()
    languages: tuple[LanguageCode, ...] = ()
    files: Annotated[Mapping[NonEmptyStr, str], AfterValidator(_digests)] = FrozenMapping({})

    @model_validator(mode="before")
    @classmethod
    def _derive_license(cls, data: Any) -> Any:  # noqa: ANN401
        if isinstance(data, Mapping) and isinstance(data.get("license"), Mapping):
            return {**data, "license": _license(data["license"])}
        return data

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, v: str) -> str:
        if not (COMMIT_HEX.fullmatch(v) or SHA256_HEX.fullmatch(v)):
            raise ValueError(f"revision must be a 40-hex commit or a 64-hex weights digest, never a ref: got {v!r}")
        return v

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str | None) -> str | None:
        if v is not None and keyword.iskeyword(v):
            raise ValueError(f"a name is written in code, and {v!r} is a word of Python")
        return v

    def gives_in(self, task: str) -> str:
        """Return what the model gives in `task`, empty when the entry does not say."""
        said = self.gives.get(task) if isinstance(self.gives, Mapping) else self.gives
        return said or ""

    @property
    def ref(self) -> ModelRef:
        """The pinned reference of this entry: `<id>@<revision>`, or `<source>:<id>#sha256=<revision>` off the hub."""
        source: ModelSource = "url" if "://" in self.id else "package" if "==" in self.id else "hf"
        return ModelRef(source=source, id=self.id, ref=self.revision)

    @model_validator(mode="after")
    def _check_entry(self) -> "CatalogueEntry":
        _ = self.ref
        if not set(self.default_for) <= set(self.tasks):
            raise ValueError(f"{self.id}: default_for {sorted(set(self.default_for) - set(self.tasks))} not in tasks")
        if isinstance(self.gives, Mapping) and set(self.gives) != set(self.tasks):
            raise ValueError(f"{self.id}: gives names {sorted(self.gives)}, not its tasks {sorted(self.tasks)}")
        if extra := sorted(set(self.why_default) - set(self.default_for)):
            raise ValueError(f"{self.id}: why_default names {extra}, which it is not the default for")
        return self


class BatchEvidence(Frozen):
    """A passing batch-invariance run of one backend configuration: what it measured, and where and when it ran.

    `backend` is the backend's label (`declare.backend_label`), `model` the revision of the model it served (None for
    none), `env_lock` its env's lock digest, `device` the device kind it ran on and `backend_params` the digest of the
    backend params it sent (`backend_params_digest`); `sha` and `job` are the commit and
    the job of the run, whose `verdict` is `pass`.
    """

    backend: NonEmptyStr
    backend_version: NonEmptyStr
    model: NonEmptyStr | None
    env_lock: NonEmptyStr
    device: NonEmptyStr
    backend_params: NonEmptyStr
    sha: str = Field(pattern=f"^{COMMIT_HEX.pattern}$")
    job: NonEmptyStr
    verdict: Literal["pass"]


class Catalogue(Formatted):
    """The entries in file order, and the passing batch-invariance runs (`catalogue@2.1`)."""

    format: FormatTag = CATALOGUE_FORMAT
    entries: tuple[CatalogueEntry, ...]
    batch_invariance: tuple[BatchEvidence, ...] = ()

    @model_validator(mode="after")
    def _check_catalogue(self) -> "Catalogue":
        ids = [e.id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"catalogue ids repeat: {sorted({i for i in ids if ids.count(i) > 1})}")
        defaults = [t for e in self.entries for t in e.default_for]
        if len(set(defaults)) != len(defaults):
            raise ValueError(
                f"a task has two catalogue defaults: {sorted({t for t in defaults if defaults.count(t) > 1})}"
            )
        if self.batch_invariance and later_minor(self.format, BATCH_INVARIANCE_FORMAT):
            raise ValueError(f"batch_invariance is a {BATCH_INVARIANCE_FORMAT} field; declare that format")
        if any(e.input for e in self.entries) and later_minor(self.format, INPUT_FORMAT):
            raise ValueError(f"an entry's input is a {INPUT_FORMAT} field; declare that format")
        if any(e.precision for e in self.entries) and later_minor(self.format, PRECISION_FORMAT):
            raise ValueError(f"an entry's precision is a {PRECISION_FORMAT} field; declare that format")
        if any(e.unclear for e in self.entries) and later_minor(self.format, UNCLEAR_FORMAT):
            raise ValueError(f"an entry's unclear is a {UNCLEAR_FORMAT} field; declare that format")
        if any(e.unused for e in self.entries) and later_minor(self.format, UNUSED_FORMAT):
            raise ValueError(f"an entry's unused is a {UNUSED_FORMAT} field; declare that format")
        if any(e.languages for e in self.entries) and later_minor(self.format, LANGUAGES_FORMAT):
            raise ValueError(f"an entry's languages is a {LANGUAGES_FORMAT} field; declare that format")
        if any(e.why_default for e in self.entries) and later_minor(self.format, WHY_DEFAULT_FORMAT):
            raise ValueError(f"an entry's why_default is a {WHY_DEFAULT_FORMAT} field; declare that format")
        return self

    @model_validator(mode="after")
    def _check_names(self) -> "Catalogue":
        named = [(t, e.name) for e in self.entries if e.name for t in e.tasks]
        if len(set(named)) != len(named):
            raise ValueError(f"two models of a task have one name: {sorted({n for n in named if named.count(n) > 1})}")
        if any(e.name or e.gives for e in self.entries) and later_minor(self.format, NAME_FORMAT):
            raise ValueError(f"an entry's name and gives are {NAME_FORMAT} fields; declare that format")
        return self

    def batch_evidence(  # noqa: PLR0913 - every field of the configuration a run measured
        self, label: str, version: str, model: str | None, env_lock: str, device: str, backend_params: str
    ) -> bool:
        """Whether a passing batch-invariance run measured `label` at `version`, `model`, `env_lock` and `device`."""
        found = (label, version, model, env_lock, device, backend_params)
        return any(
            (e.backend, e.backend_version, e.model, e.env_lock, e.device, e.backend_params) == found
            for e in self.batch_invariance
        )

    @classmethod
    def load(cls, text_or_path: str | Path) -> "Catalogue":
        """Return the catalogue in YAML `text_or_path` (the text, or the file when a `Path`).

        Raises:
            CatalogueFormatRetired: the document declares a retired format.
            ValueError: the document does not validate.
        """
        raw = load_yaml(text_or_path, "catalogue")
        if check(CATALOGUE_FORMAT, raw.get("format"), RETIRED_CATALOGUE_FORMATS) is FormatVerdict.RETIRED:
            raise CatalogueFormatRetired(str(raw.get("format")))
        return cls.model_validate(raw)

    def entry(self, model_id: str) -> CatalogueEntry:
        """Return the entry for `model_id`, or raise `UnknownModel`."""
        for e in self.entries:
            if e.id == model_id:
                return e
        raise UnknownModel(f"{model_id} is not in the catalogue")

    def recorded_precision(self, model_id: str, revision: str) -> str | None:
        """Return the precision recorded for `model_id` at `revision`; None when there is no entry or it has none."""
        held = (e.precision for e in self.entries if (e.id, e.revision) == (model_id, revision))
        return next((p.value for p in held if p is not None), None)

    def entry_of(self, model: ResolvedModel | None) -> "CatalogueEntry | None":
        """Return the entry of the pinned `model`, or None if there is none."""
        if model is None:
            return None
        return next((e for e in self.entries if (e.id, e.revision) == (model.ref.id, model.identity)), None)

    def input_targets(self, model_id: str) -> dict[str, Any]:
        """Return the input targets of model `model_id` by name, none when its entry states none.

        Raises:
            UnknownModel: `model_id` is not in the catalogue.
        """
        entry = self.entry(model_id)
        return {} if entry.input is None else entry.input.targets()

    def default(self, task: str) -> CatalogueEntry:
        """Return the entry that is the default model of `task`, or raise `UnknownModel`."""
        for e in self.entries:
            if task in e.default_for:
                return e
        raise UnknownModel(f"the catalogue names no default model for task {task!r}")

    def backend_entry(self, backend: BackendSpec) -> "CatalogueEntry | None":
        """Return the entry `backend` runs: its first declared model, else its task's default, else None.

        Raises:
            UnknownModel: the backend's first declared model is not in the catalogue.
        """
        if backend.models:
            return self.entry(backend.models[0])
        try:
            return self.default(backend.task)
        except UnknownModel:
            return None

    def unclear(self, model: ResolvedModel) -> str | None:
        """Return why the terms of `model` at its identity are unclear although its license is known, else None."""
        found = (e.unclear for e in self.entries if (e.id, e.revision) == (model.ref.id, model.identity))
        return next(found, None)

    def unused_files(self, model_id: str, revision: str) -> tuple[str, ...]:
        """Return the patterns of the files of `model_id` at `revision` that no backend reads."""
        return next((e.unused for e in self.entries if (e.id, e.revision) == (model_id, revision)), ())

    def license_of(self, model: ResolvedModel) -> License | None:
        """Return the license record of `model` at its identity, None when no entry is of those weights."""
        found = (e.license for e in self.entries if (e.id, e.revision) == (model.ref.id, model.identity))
        return next(found, None)

    def sources(self) -> tuple[str, ...]:
        """Return the sorted hub organisations and URL hosts of the entries (`ModelRef.origin`)."""
        return tuple(sorted({origin for e in self.entries if (origin := e.ref.origin)}))
