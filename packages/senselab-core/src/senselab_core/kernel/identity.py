"""Identity v2: model references, call identities, execution context and reuse policy (ADR-002, P-38)."""

import functools
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, ClassVar, Final, Literal, assert_never
from urllib.parse import urlsplit

import numpy
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    PlainSerializer,
    Strict,
    StringConstraints,
    model_validator,
)
from senselab_worker.canonical import jcs_dumps, jcs_loads
from senselab_worker.digest import COMMIT_HEX, SHA256_HEX, identity_digest

from senselab_core.kernel._base import (
    INT64_MAX,
    INT64_MIN,
    FiniteFloat,
    Frozen,
    FrozenMapping,
    NonEmptyStr,
    StrMap,
    thawed,
)
from senselab_core.kernel.formats import IDENTITY_POLICY_FORMAT, FormatTag, Formatted
from senselab_core.kernel.license import License
from senselab_core.kernel.variations import Reproducibility

_HF_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_HF_REF = re.compile(r"(?!.*\.\.)[^\s@/\\.][^\s@/\\]*(/[^\s@/\\.][^\s@/\\]*)*")
_URL_HASH = "#sha256="
ModelSource = Literal["hf", "url", "package", "local"]
"""Where a model's weights are: a hub repo, a URL, a file of an installed Python package or a local path."""
_HASHED: Final[tuple[ModelSource, ...]] = ("url", "package")
"""The sources whose text form ends in the sha256 of the weights."""
_PACKAGE_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*==[^\s/#]+(/(?!\.\.?(/|$))[^\s/\\#]+)+")

ContentIdentity = Annotated[str, StringConstraints(pattern=r"^content:[0-9a-f]{64}$")]
"""The identity of source bytes: `content:` and a 64-hex digest."""


@dataclass(frozen=True)
class TextIdentityMark:
    """Marks a field holding the identity of a text: given as `content:<hex>` or as `{"content": <the text>}`."""


TextIdentity = Annotated[ContentIdentity, TextIdentityMark()]
"""The identity of a text, `PlainText(content=<text>).identity`."""

TEXT_IDENTITY_FORMS = (
    "`content:` and 64 lowercase hex digits, the identity of the text",
    '`{"content": "<the text>"}`, from which the identity is computed',
)
"""The two forms a call may give a `TextIdentity` field, in the order the error and `describe` state them."""


def text_identity_fields(model: type[BaseModel]) -> tuple[str, ...]:
    """Return the names of the `TextIdentity` fields of `model`."""
    return tuple(n for n, f in model.model_fields.items() if any(isinstance(m, TextIdentityMark) for m in f.metadata))


OutputIdentity = Annotated[str, StringConstraints(pattern=r"^output:[0-9a-f]{64}$")]
"""The identity of a stored result's outputs: `output:` and a 64-hex digest."""

GATHER = "gather:"
"""The prefix of a gathered input's identity."""
GatherIdentity = Annotated[str, StringConstraints(pattern=rf"^{GATHER}[0-9a-f]{{64}}$")]
"""The identity of a gathered input: `gather:` and the digest of its elements' content identities, in element order."""

InputIdentity = ContentIdentity | GatherIdentity
"""What a logical key's input names: the content identity of its value, or a gather of such identities."""


def gather_identity(elements: Sequence[str]) -> GatherIdentity:
    """Return the identity of a gathered input over `elements`, content identities in element order."""
    return GATHER + identity_digest("port-gather@1", list(elements))


def is_gather(identity: str) -> bool:
    """Whether `identity` is that of a gathered input (`gather_identity`)."""
    return identity.startswith(GATHER)


ProfileSliceIdentity = Annotated[str, StringConstraints(pattern=r"^profile:[0-9a-f]{64}$")]
"""The identity of a profile slice a call reads: `profile:` and a 64-hex digest."""

ProfileSlices = Annotated[Mapping[str, ProfileSliceIdentity], AfterValidator(FrozenMapping), PlainSerializer(dict)]
"""The profile slices a call reads, by name, read-only."""

SLICE_PART = r"[A-Za-z_][A-Za-z0-9_-]*"
"""One key of a profile slice's dotted path."""
SLICE_PLACEHOLDER = r"\{([A-Za-z_][A-Za-z0-9_]*)\}"
"""A part of a declared slice's path filled from the param it names, `{param}`."""

SliceName = Annotated[str, StringConstraints(pattern=rf"^(run|dataset)(\.({SLICE_PART}|{SLICE_PLACEHOLDER}))+$")]
"""A profile slice a task reads: `run.<path>` in the run config's settings or `dataset.<path>` in the dataset
profile, `<path>` a dotted key path whose parts may be `{param}` placeholders."""


class UnpinnedModel(ValueError):
    """A model whose identity does not pin its weights was asked for a key identity."""


def _pinned_identity_error(source: str, identity: str) -> str | None:
    pattern, form = (COMMIT_HEX, "a 40-hex commit") if source == "hf" else (SHA256_HEX, "a sha256")
    if pattern.fullmatch(identity):
        return None
    return f"a pinned {source} model's identity is {form}, got {identity!r}"


def _text_fields(text: str) -> tuple[ModelSource, str, str]:
    """Return the `(source, id, ref)` a reference's text form names; raise `ValueError` if it names none."""
    if text.startswith("local:"):
        return "local", text[len("local:") :], ""
    for source in _HASHED:
        if text.startswith(f"{source}:"):
            where, sep, digest = text[len(source) + 1 :].partition(_URL_HASH)
            return source, where, digest if sep else ""
    model_id, sep, ref = text.partition("@")
    if not sep:
        raise ValueError(f"{text!r} needs an explicit revision: '{text}@<ref>', or a 'url:' or 'local:' prefix")
    return "hf", model_id, ref


class ModelRef(Frozen):
    """A model reference: hub id and revision, a URL, a file of a package, or a local path.

    Text forms, read by `parse` and written by `str`:
    - `<id>@<ref>`: source `hf`. `<id>` is `name` or `org/name` (letters, digits, `.`, `_`, `-`);
      `<ref>` is a branch, tag or commit: `/`-separated non-empty components without whitespace, `@` or a backslash,
      none starting with `.`, and no `..` anywhere.
    - `url:<url>#sha256=<64 hex>`: source `url`. `<url>` is the id and must be an absolute URL with a
      scheme and a host; `ref` holds the declared weight hash (pip-style), which `resolve` requires and
      which is checked against the downloaded bytes at load. `ref` is empty only for a url with no
      declared hash, which `resolve` refuses.
    - `package:<name>==<version>/<path>#sha256=<64 hex>`: source `package`. The id is a file of an installed Python
      package, `<path>` from the folder packages are installed in; `ref` is the file's sha256. Only a backend's
      companion is one (`Companion`).
    - `local:<path>`: source `local`. The rest of the string is the id verbatim, any non-empty path;
      `ref` is empty.

    Every reference has a text form: one whose `str` does not parse back to it is refused.
    """

    source: ModelSource
    id: NonEmptyStr
    ref: str

    @model_validator(mode="after")
    def _check_form(self) -> "ModelRef":
        self._check_source_form()
        if _text_fields(str(self)) != (self.source, self.id, self.ref):
            raise ValueError(f"{self.source} reference {self.id!r} has no text form that parses back to it")
        return self

    def _check_source_form(self) -> None:
        if self.source == "hf":
            if not _HF_ID.fullmatch(self.id):
                raise ValueError(f"hub id must be 'name' or 'org/name', got {self.id!r}")
            if not _HF_REF.fullmatch(self.ref):
                raise ValueError(
                    f"hub reference {self.id!r} needs a revision of '/'-separated components without whitespace, "
                    f"'@', '\\', a leading '.' or '..', got {self.ref!r}"
                )
            return
        if self.source == "local" and self.ref:
            raise ValueError(f"local references carry no revision, got {self.ref!r}")
        if self.source == "package":
            if not _PACKAGE_FILE.fullmatch(self.id) or not SHA256_HEX.fullmatch(self.ref):
                raise ValueError(f"a package file is '<name>==<version>/<path>#sha256=<64 hex>', got {str(self)!r}")
        if self.source == "url":
            if self.ref and not SHA256_HEX.fullmatch(self.ref):
                raise ValueError(f"a url reference's declared hash is 64 lowercase hex, got {self.ref!r}")
            parts = urlsplit(self.id)
            if not parts.scheme or not parts.netloc or re.search(r"\s", self.id):
                raise ValueError(f"url reference must be an absolute URL with a host, got {self.id!r}")

    @property
    def origin(self) -> str | None:
        """Who the weights are fetched from: the hub organisation ('' for an id without one) or the URL's host.

        None for a path and for a file of a package, which comes with its env.
        """
        if self.source == "hf":
            return self.id.split("/")[0] if "/" in self.id else ""
        return urlsplit(self.id).hostname or "" if self.source == "url" else None

    @classmethod
    def parse(cls, text: str) -> "ModelRef":
        """Parse `org/name@rev`, `url:<url>` or `local:<path>`; raise `ValueError` on anything else."""
        source, model_id, ref = _text_fields(text)
        return cls(source=source, id=model_id, ref=ref)

    def __str__(self) -> str:
        """Return the text form that `parse` reads."""
        if self.source == "hf":
            return f"{self.id}@{self.ref}"
        return f"{self.source}:{self.id}" + (f"{_URL_HASH}{self.ref}" if self.ref else "")


class ResolvedModel(Frozen):
    """A reference bound to the identity of its weights.

    A pinned (`unresolved_reason is None`) hub model's identity is its 40-hex commit; a pinned url or
    local model's is the sha256 of its weight set (for a url, the hash declared in the reference).
    A source that cannot be pinned carries a non-empty `unresolved_reason`, and its identity is
    unconstrained; none exists in Phase 1.
    """

    ref: ModelRef
    identity: NonEmptyStr
    unresolved_reason: NonEmptyStr | None = None
    license: License | None = None

    @model_validator(mode="after")
    def _check_identity(self) -> "ResolvedModel":
        if self.unresolved_reason is None and (error := _pinned_identity_error(self.ref.source, self.identity)):
            raise ValueError(error)
        return self

    @property
    def pinned(self) -> bool:
        """Whether the identity pins the weights."""
        return self.unresolved_reason is None

    def key_identity(self) -> "ModelIdentity":
        """Return the model's identity as a logical key holds it.

        Raises:
            UnpinnedModel: if the model is not pinned.
        """
        if not self.pinned:
            raise UnpinnedModel(f"{self.ref} is not pinned ({self.unresolved_reason}); it cannot enter a key")
        model_id = self.ref.id if self.ref.source == "hf" else None
        return ModelIdentity(id=model_id, identity=self.identity)


class ModelIdentity(Frozen):
    """A pinned model's identity in a logical key: a hub repo and commit, or the digest of the weights alone.

    Built by `ResolvedModel.key_identity`. With `id` a hub repo id, `identity` is its 40-hex commit;
    with `id` None, `identity` is the sha256 of the weights (`file@1` of a single file, `weights@3` of
    a set), whether they were reached by `url:` or `local:`. The source is recorded in the execution
    context (`ExecutionContext.model_source`), not here.
    """

    id: NonEmptyStr | None
    identity: NonEmptyStr

    @model_validator(mode="after")
    def _check_pinned(self) -> "ModelIdentity":
        if error := _pinned_identity_error("hf" if self.id is not None else "weights", self.identity):
            raise ValueError(error)
        return self


def _freeze(v: object) -> object:
    if isinstance(v, Mapping):
        return FrozenMapping({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, list):
        return tuple(_freeze(x) for x in v)
    return v


def _canonical_params(v: object) -> object:
    if not isinstance(v, Mapping):
        raise ValueError(f"params must be a JSON object, got {type(v).__name__}")
    try:
        return jcs_loads(jcs_dumps(thawed(v)))
    except TypeError as e:
        raise ValueError(f"params must be canonical JSON: {e}") from e


Params = Annotated[
    Mapping[str, Any],
    BeforeValidator(_canonical_params),
    AfterValidator(_freeze),
    PlainSerializer(thawed),
]
"""A JSON object held in its RFC 8785 canonical value, deeply read-only (objects as mappings, arrays as tuples)."""


class Attestation(Frozen):
    """What a running model server is.

    `engine_version` and `served_model` are observed: what the server reports at `/version` and `/v1/models`.
    `model_identity` and `config_digest` are asserted: the pinned model and the settings the server was launched with.
    """

    engine_version: NonEmptyStr
    served_model: NonEmptyStr
    model_identity: NonEmptyStr
    config_digest: NonEmptyStr

    def driver(self) -> dict[str, str]:
        """Return the attestation as `ExecutionContext.driver` entries; `observed` names the observed ones."""
        return {
            "engine_version": self.engine_version,
            "served_model": self.served_model,
            "model_identity": self.model_identity,
            "config_digest": self.config_digest,
            "observed": "engine_version served_model",
        }


def policy_slice(applied: Mapping[str, "TypeHasher"]) -> str:
    """Return the digest of the hashers actually applied, by kernel type, to one value or one whole policy.

    An exact hasher contributes nothing, so the slice is `EXACT_SLICE` whenever every hasher applied is exact, whatever
    the policy's name.
    """
    return identity_digest(
        "identity-slice@1", {t: h.model_dump() for t, h in sorted(applied.items()) if h.canonical != "exact"}
    )


EXACT_SLICE: Final = identity_digest("identity-slice@1", {})
"""The slice of a key whose inputs were all hashed exact (`policy_slice` of no quantised hasher)."""


def _dumped(models: Mapping[str, ModelIdentity]) -> dict[str, dict[str, Any]]:
    return {role: m.model_dump() for role, m in models.items()}


class CallIdentity(Frozen):
    """What a task call computes, apart from its inputs: the call input of every compiled node (ADR-002).

    `model` is a pinned model's identity; `params` and `backend_params` are canonicalised (NFC strings, JCS numbers)
    at construction and refused if they are not JSON; `profile_slices` maps slice names to `profile:` identities;
    `batch_formation` is `single` or `mixed`;
    `service` is the attestation of the service a server backend's call is answered by, None for any other backend;
    `companion_models` are the identities of the companion models the call runs, by role, in the digest when it runs
    any. No input, execution context, code or environment is part of it.
    """

    schema_version: Annotated[int, Strict(), Field(ge=1)] = 1
    task: NonEmptyStr
    task_version: NonEmptyStr
    backend: NonEmptyStr
    backend_version: NonEmptyStr
    model: ModelIdentity | None
    params: Params
    backend_params: Params
    profile_slices: ProfileSlices = FrozenMapping({})
    batch_formation: Annotated[str, StringConstraints(pattern=r"^\S+$")] | None = None
    chunk_grid: NonEmptyStr | None = None
    service: Attestation | None = None
    companion_models: Annotated[
        Mapping[str, ModelIdentity], AfterValidator(FrozenMapping), PlainSerializer(_dumped)
    ] = FrozenMapping({})

    def _derived(self) -> Mapping[str, object]:
        fields = self.model_dump(exclude=None if self.companion_models else {"companion_models"})
        return {**super()._derived(), "_digest": identity_digest(CALL_TAG, fields)}

    def digest(self) -> str:
        """Return `identity_digest("senselab_call@1", fields)`, computed at construction."""
        return str(self.__pydantic_private__["_digest"])  # type: ignore[index]


CALL_TAG: Final = "senselab_call@1"
"""The registered digest tag of a `CallIdentity`."""
CONTENT_TAG: Final = "senselab_content@1"
"""The registered digest tag of a value read by content: an input, an upstream port or element, a kernel value."""
ENV_TAG: Final = "senselab_env@1"
"""The registered digest tag of an `EnvLock`."""


def content_digest(identity: str, hasher: str) -> str:
    """Return the registered digest of a value of content identity `identity` taken under hasher digest `hasher`.

    An exact value's digest is its identity's alone, so it is the same under every identity policy; a quantised one's
    embeds its hasher.
    """
    held: object = identity if hasher == EXACT_SLICE else [identity, hasher]
    return f"{CONTENT_TAG}:{identity_digest(CONTENT_TAG, held)}"


class EnvLock(Frozen):
    """The lock of the env a job runs in, as a keyed input under an identity policy whose environment mode is `keyed`.

    `digest` is the env's lock sha (`EnvHandle.lock_sha`); its registered digest is `senselab_env@1:<digest>`.
    """

    digest: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

    def tagged(self) -> str:
        """Return the registered digest, `senselab_env@1:<digest>`."""
        return f"{ENV_TAG}:{self.digest}"


class ExecutionContext(Frozen):
    """Where and how a result was computed; recorded with each result, never keyed (ADR-002).

    `protocol` is recorded but checked only at the worker handshake; `model_source` is how the model's weights were
    reached (a `ModelSource`, or None for a call without a model); `env_license` is the code license of the env, derived
    from its lock's license records (None when no records were handed to the runtime). `companions` are the companion
    models the call ran, by role, each as its reference's text, or None in a record that does not say. `host` is the
    writer's `host_token()`, never a name. None of these, nor `host`, `accepted_licenses`, `model_terms`, `cpu` and
    `reproducibility`, is fingerprinted; whether `env_license` is recorded is. `accepted_licenses` are the models and
    tools the run's license policy refuses by default and was set to accept, by model id or backend name, each with
    the entry that accepts it; None in a record that does not say. `model_terms` are the license of the weights and what
    is known of the training data (`training_data.terms_text`) of each model the call ran, companions included, by its
    id; None in a record that does not say. `cpu` is the `vendor` and `model` of the computer's processor, each
    `unknown` when it could not be read; None in a record that does not say. `reproducibility` is what the backend
    declares of another run on this device (`BackendSpec.varies`), None when it declares nothing.
    """

    env_lock: NonEmptyStr
    platform: NonEmptyStr
    wheel_set: NonEmptyStr
    numerics: StrMap
    decoder: NonEmptyStr | None
    driver: StrMap
    host: NonEmptyStr
    protocol: NonEmptyStr
    model_source: ModelSource | None
    env_license: License | None
    companions: StrMap | None = None
    accepted_licenses: StrMap | None = None
    model_terms: StrMap | None = None
    cpu: StrMap | None = None
    reproducibility: Reproducibility | None = None

    def fingerprint(self) -> str:
        """Return `identity_digest("context@5", fields)`: every field but the nine not fingerprinted, and `licensed`.

        `licensed` is whether `env_license` is recorded.
        """
        told = ("host", "protocol", "model_source", "env_license", "companions", "accepted_licenses", "model_terms")
        fields = self.model_dump(exclude={*told, "cpu", "reproducibility"})
        return identity_digest("context@5", {**fields, "licensed": self.env_license is not None})


class ReusePolicy(str, Enum):
    """Whether a stored result from another execution context may serve the current one."""

    EXACT = "exact"
    EQUIVALENT = "equivalent"
    TOLERANT = "tolerant"


DEFAULT_REUSE_POLICY = ReusePolicy.EQUIVALENT

Equivalence = Mapping[str, Mapping[str, frozenset[str]]]
"""Measured equivalence classes: backend name to class name to its members, each a `member_key`."""


def member_key(numerics: Mapping[str, str], env_lock: str) -> str:
    """Return an equivalence class member, a numerics class in one env lock, as the JCS text of both."""
    return jcs_dumps({"env_lock": env_lock, "numerics": dict(numerics)}).decode()


NO_EQUIVALENCE: Equivalence = FrozenMapping({})
"""The empty table: no measured classes, so `equivalent` reuse admits only equal fingerprints."""


def acceptable(
    stored: ExecutionContext,
    current: ExecutionContext,
    policy: ReusePolicy | str,
    *,
    backend: str,
    equivalence: Equivalence = NO_EQUIVALENCE,
) -> bool:
    """Return whether a result `backend` computed in `stored` may be reused in `current` under `policy`.

    `policy` is coerced with `ReusePolicy(policy)`. `exact` needs equal fingerprints; `equivalent`
    also accepts two contexts whose (numerics class, env lock) members (`member_key`) are in one of the backend's
    classes in `equivalence`; both keep a result to its env lock unless a class measured that pair. `tolerant`
    accepts any context.

    Raises:
        ValueError: if `policy` is not a `ReusePolicy` value.
    """
    policy = ReusePolicy(policy)
    a, b = stored.fingerprint(), current.fingerprint()
    match policy:
        case ReusePolicy.TOLERANT:
            return True
        case ReusePolicy.EXACT:
            return a == b
        case ReusePolicy.EQUIVALENT:
            na, nb = member_key(stored.numerics, stored.env_lock), member_key(current.numerics, current.env_lock)
            return a == b or any(na in members and nb in members for members in equivalence.get(backend, {}).values())
        case _:
            assert_never(policy)


_INDEX = re.compile(r"\[\d+\]")


def index_free(path: str) -> str:
    """Return `path` with every `[n]` as `[*]`."""
    return _INDEX.sub("[*]", path)


@functools.cache
def field_pattern(text: str) -> re.Pattern[str]:
    """Return the pattern a field path is matched by in full: `text` with each `*` matching any characters."""
    return re.compile(".*".join(map(re.escape, text.split("*"))))


RELATIVE_FLOOR: Final = 2.0**-40  # invariant: keeps relative indices below 2**53 for every float64
BLOCK: Final = 2**16  # invariant: elements bucketed per pass, so temporaries do not grow with the array
NAN_BUCKET: Final = INT64_MIN
POSITIVE_INFINITY_BUCKET: Final = INT64_MAX
NEGATIVE_INFINITY_BUCKET: Final = INT64_MIN + 1


class Grid(Frozen):
    """A tolerance as a precision: `step` is `np.allclose`'s `atol`, `relative` its `rtol`.

    A float `x` has bucket index `floor(x / step)` while `|x| <= seam`, with `r = max(relative, RELATIVE_FLOOR)` and
    `seam = step / r`. Above it, with `|x| = m * 2**e` (`frexp`, `m` in [0.5, 1)), each binary octave is cut into `N`
    equal parts, `N` the least power of two with `1 / N <= r`: the index is `sign(x) * (S + (e - e0) * N + j - j0)`,
    `j = floor((m - 0.5) * 2N)`, `(e0, j0)` the seam's and `S = floor(seam / step) + 1`. Every step is exact, so every
    host gives one index, and a relative bucket is no wider than `r * |x|`. Indices are below `2**53` in magnitude;
    `NAN_BUCKET` and the two infinity buckets lie outside them. `-0.0` is `0.0`. An integer `x` under a grid whose
    `relative` is 0 and whose `step` is a whole number has bucket index `(x + step // 2) // step`, so a bucket is
    centred on each multiple of `step`.
    """

    step: Annotated[FiniteFloat, Field(ge=sys.float_info.min)]
    relative: Annotated[FiniteFloat, Field(ge=0)]


TIME_STEP_FIELD: Final = "time_step_ns"
"""The field of a kernel value holding the step, in ns, of the model grid its times lie on."""


class FrameGrid(Frozen):
    """A tolerance of `frames` steps of the value's own model grid: the `Grid` of step `frames * time_step_ns`."""

    frames: Annotated[int, Strict(), Field(ge=1)]

    def at(self, time_step_ns: int) -> Grid:
        """Return the grid of `frames * time_step_ns`, `relative` 0, so an integer time takes the integer rule.

        Raises:
            ValueError: if the step is not a positive integer, or the product is not exact as a float64.
        """
        if isinstance(time_step_ns, bool) or not isinstance(time_step_ns, int) or time_step_ns < 1:
            raise ValueError(f"a frame grid needs a positive integer {TIME_STEP_FIELD}, got {time_step_ns!r}")
        width = self.frames * time_step_ns
        if float(width) != width:
            raise ValueError(f"a frame grid of {width} ns is not exact as a float64 step")
        return Grid(step=width, relative=0)


def _integer_buckets(a: numpy.ndarray, step: int) -> numpy.ndarray:
    size = numpy.int64(step)
    whole, rest = numpy.divmod(a.astype(numpy.int64), size)
    out: numpy.ndarray = whole + (rest + numpy.int64(step // 2)) // size
    return out


def _integer_rule(a: numpy.ndarray, grid: Grid) -> bool:
    """Whether `a` is bucketed by the integer rule: integers, a grid of no `relative` and a whole `step`."""
    return a.dtype.kind == "i" and grid.relative == 0 and grid.step.is_integer() and grid.step <= INT64_MAX


def _octave_parts(relative: float) -> int:
    """Return the least power of two `N` with `1 / N <= max(relative, RELATIVE_FLOOR)`."""
    _, exponent = math.frexp(max(relative, RELATIVE_FLOOR))
    return int(2 ** max(1 - exponent, 0))


def _octave_index(magnitude: numpy.ndarray, parts: int) -> numpy.ndarray:
    mantissa, exponent = numpy.frexp(magnitude)
    part = numpy.floor((mantissa - 0.5) * (2 * parts)).astype(numpy.int64)
    out: numpy.ndarray = exponent.astype(numpy.int64) * parts + part
    return out


def _float_buckets(a: numpy.ndarray, grid: Grid) -> numpy.ndarray:
    x = a.astype(numpy.float64)
    seam = grid.step / max(grid.relative, RELATIVE_FLOOR)
    finite = numpy.isfinite(x)
    magnitude = numpy.abs(numpy.where(finite, x, 0.0))
    linear = magnitude <= seam
    with numpy.errstate(all="ignore"):
        low = numpy.floor(numpy.where(linear, x, 0.0) / grid.step)
    out = numpy.where(finite & linear, low, 0.0).astype(numpy.int64)
    above = finite & ~linear
    if above.any():
        parts = _octave_parts(grid.relative)
        start = math.floor(seam / grid.step) + 1 - int(_octave_index(numpy.array([seam]), parts)[0])
        index = start + _octave_index(magnitude[above], parts)
        out[above] = numpy.sign(x[above]).astype(numpy.int64) * index
    out[numpy.isnan(x)] = NAN_BUCKET
    out[numpy.isposinf(x)] = POSITIVE_INFINITY_BUCKET
    out[numpy.isneginf(x)] = NEGATIVE_INFINITY_BUCKET
    return out


def resolves(values: object, grid: Grid) -> bool:
    """Whether every finite element of `values` lies where its bucket is no wider than `atol + rtol * |x|`.

    A grid whose `relative` is at least `RELATIVE_FLOOR`, and the integer rule, resolve every value; any other grid
    resolves values up to its seam, `step / RELATIVE_FLOOR`.
    """
    a = numpy.asarray(values)
    if grid.relative >= RELATIVE_FLOOR or _integer_rule(a, grid):
        return True
    seam, flat = grid.step / RELATIVE_FLOOR, a.reshape(-1)
    magnitudes = (numpy.abs(flat[i : i + BLOCK].astype(numpy.float64)) for i in range(0, flat.size, BLOCK))
    return all(bool((~numpy.isfinite(m) | (m <= seam)).all()) for m in magnitudes)


def quantised(values: object, grid: Grid) -> object:
    """Return a number's or array's quantised form under `grid`: its bucket indices, or `{"exact": values}`.

    The exact form is taken when `values` does not resolve (`resolves`), so a value no bucket holds within the
    tolerance is compared exactly.
    """
    if not resolves(values, grid):
        return {"exact": values}
    return buckets(values, grid) if isinstance(values, numpy.ndarray) else bucket(values, grid)  # type: ignore[arg-type]


def buckets(values: object, grid: Grid) -> numpy.ndarray:
    """Return the int64 bucket index of every element of `values` under `grid`, in `values`' shape.

    Elements are bucketed `BLOCK` at a time, so the temporaries are bounded by `BLOCK` whatever the length.
    """
    a = numpy.asarray(values)
    whole = _integer_rule(a, grid)
    flat = a.reshape(-1)
    out = numpy.empty(flat.shape, dtype=numpy.int64)
    for start in range(0, flat.size, BLOCK):
        chunk = flat[start : start + BLOCK]
        out[start : start + BLOCK] = _integer_buckets(chunk, int(grid.step)) if whole else _float_buckets(chunk, grid)
    return out.reshape(a.shape)


def bucket(value: int | float | numpy.number[Any], grid: Grid) -> int:
    """Return the bucket index of one number under `grid`, as a Python int; an int takes the integer rule."""
    return int(buckets(value, grid))


def bucket_edge(grid: Grid, near: float) -> tuple[float, float]:
    """Return the adjacent floats `below < above`, at or above finite `near`, whose buckets under `grid` differ."""
    gap = max(abs(math.ulp(near)), sys.float_info.min)
    while bucket(near + gap, grid) == bucket(near, grid):
        gap *= 2
    low, high = near, near + gap
    while math.nextafter(low, math.inf) != high:
        middle = low + (high - low) / 2
        low, high = (middle, high) if bucket(middle, grid) == bucket(low, grid) else (low, middle)
    return low, high


class TypeHasher(Frozen):
    """How one kernel type is canonicalised before it is hashed.

    `exact` keeps every leaf as it is; `quantised` replaces a numeric leaf whose index-free path matches a key of
    `precision` by its bucket index under that key's `Grid`, or under a `FrameGrid` at the value's own
    `time_step_ns` (the pattern with the most literal characters wins, then the first in sorted order). A field path
    is dotted below the type's own `format` leaf, a list index written `[n]` and matched as `[*]`; `*` matches any
    characters. What a type is not made of (`Frozen.identity_ignore`) is left out under every hasher.
    """

    canonical: Literal["exact", "quantised"] = "exact"
    precision: Annotated[Mapping[str, Grid | FrameGrid], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({})
    )

    @model_validator(mode="after")
    def _precision_matches_canonical(self) -> "TypeHasher":
        if (self.canonical == "quantised") != bool(self.precision):
            raise ValueError(f"a {self.canonical} hasher {'has no' if self.precision else 'needs a'} precision")
        return self

    def grid(self, path: str, time_step_ns: int | None = None) -> Grid | None:
        """Return the grid of the leaf at `path` in a value of model step `time_step_ns`, None when it is kept exact.

        A `FrameGrid` leaf of a value with no step is kept exact.

        Raises:
            ValueError: as `FrameGrid.at`.
        """
        free = index_free(path)
        hits = [p for p in self.precision if field_pattern(p).fullmatch(free)]
        held = self.precision[min(hits, key=lambda p: (-len(p.replace("*", "")), p))] if hits else None
        if not isinstance(held, FrameGrid):
            return held
        return None if time_step_ns is None else held.at(time_step_ns)


EXACT = TypeHasher()
"""The hasher of a type a policy does not name: every leaf exact."""


EnvironmentMode = Literal["context", "keyed"]
"""Where a backend's env lock goes: in the entry's slot (`context`) or in its checksum, as a keyed input (`keyed`)."""
ANY_BACKEND: Final = "*"
"""The key of `IdentityPolicy.environment` naming every backend without an entry of its own."""


class IdentityPolicy(Formatted):
    """A named set of per-type hashers (`TypeHasher`), by kernel type `<name>@<major>`.

    A type without an entry is hashed exact. A policy holds no comparison and no threshold: two values match when
    their identities are equal. `environment` maps a backend name, or `*`, to its `EnvironmentMode`.
    """

    format: FormatTag = IDENTITY_POLICY_FORMAT
    name: NonEmptyStr
    types: Annotated[Mapping[str, TypeHasher], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    environment: Annotated[Mapping[str, EnvironmentMode], AfterValidator(FrozenMapping), PlainSerializer(dict)] = (
        FrozenMapping({ANY_BACKEND: "context"})
    )

    port_value: ClassVar[bool] = False

    def hasher(self, type_tag: str) -> TypeHasher:
        """Return the hasher of the kernel type `type_tag`, `EXACT` when the policy names none."""
        return self.types.get(type_tag, EXACT)

    def environment_mode(self, backend: str) -> EnvironmentMode:
        """Return where `backend`'s env lock goes: its own entry, else the `*` entry, else `context`."""
        return self.environment.get(backend, self.environment.get(ANY_BACKEND, "context"))

    def digest(self) -> str:
        """Return the digest of the whole policy, name and environment modes included."""
        return identity_digest("identity-policy@2", self.model_dump())
