"""Identity v2: model references, logical keys, execution context and reuse policy (ADR-002, P-38)."""

import functools
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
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
    value_digest,
)
from senselab_core.kernel.formats import IDENTITY_POLICY_FORMAT, FormatTag, Formatted
from senselab_core.kernel.license import License

_HF_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_HF_REF = re.compile(r"(?!.*\.\.)[^\s@/\\.][^\s@/\\]*(/[^\s@/\\.][^\s@/\\]*)*")
_URL_HASH = "#sha256="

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

GatherIdentity = Annotated[str, StringConstraints(pattern=r"^gather:[0-9a-f]{64}$")]
"""The identity of a gathered input: `gather:` and the digest of its elements' port identities, in element order."""

InputIdentity = ContentIdentity | OutputIdentity | GatherIdentity
"""What a logical key's input names: source content, one output port of an upstream job, or a gather of such ports."""


def port_output_identity(key_digest: str, port: str) -> OutputIdentity:
    """Return the identity of output `port` of the job keyed `key_digest` (identity tag `port-output@1`)."""
    return "output:" + identity_digest("port-output@1", {"key": key_digest, "port": port})


def gather_identity(elements: Sequence[str]) -> GatherIdentity:
    """Return the identity of a gathered input over `elements`, port output identities in element order."""
    return "gather:" + identity_digest("port-gather@1", list(elements))


ProfileSliceIdentity = Annotated[str, StringConstraints(pattern=r"^profile:[0-9a-f]{64}$")]
"""The identity of a profile slice a call reads: `profile:` and a 64-hex digest."""

SliceName = Annotated[str, StringConstraints(pattern=r"^(run|dataset)(\.[A-Za-z_][A-Za-z0-9_-]*)+$")]
"""A profile slice a task reads: `run.<path>` in the run config's settings or `dataset.<path>` in the dataset
profile, `<path>` a dotted key path."""


class UnpinnedModel(ValueError):
    """A model whose identity does not pin its weights was asked for a key identity."""


def _pinned_identity_error(source: str, identity: str) -> str | None:
    pattern, form = (COMMIT_HEX, "a 40-hex commit") if source == "hf" else (SHA256_HEX, "a sha256")
    if pattern.fullmatch(identity):
        return None
    return f"a pinned {source} model's identity is {form}, got {identity!r}"


def _text_fields(text: str) -> tuple[Literal["hf", "url", "local"], str, str]:
    """Return the `(source, id, ref)` a reference's text form names; raise `ValueError` if it names none."""
    if text.startswith("local:"):
        return "local", text[len("local:") :], ""
    if text.startswith("url:"):
        url, sep, digest = text[len("url:") :].partition(_URL_HASH)
        return "url", url, digest if sep else ""
    model_id, sep, ref = text.partition("@")
    if not sep:
        raise ValueError(f"{text!r} needs an explicit revision: '{text}@<ref>', or a 'url:' or 'local:' prefix")
    return "hf", model_id, ref


class ModelRef(Frozen):
    """A model reference: hub id and revision, a URL, or a local path.

    Text forms, read by `parse` and written by `str`:
    - `<id>@<ref>`: source `hf`. `<id>` is `name` or `org/name` (letters, digits, `.`, `_`, `-`);
      `<ref>` is a branch, tag or commit: `/`-separated non-empty components without whitespace, `@` or a backslash,
      none starting with `.`, and no `..` anywhere.
    - `url:<url>#sha256=<64 hex>`: source `url`. `<url>` is the id and must be an absolute URL with a
      scheme and a host; `ref` holds the declared weight hash (pip-style), which `resolve` requires and
      which is checked against the downloaded bytes at load. `ref` is empty only for a url with no
      declared hash, which `resolve` refuses.
    - `local:<path>`: source `local`. The rest of the string is the id verbatim, any non-empty path;
      `ref` is empty.

    Every reference has a text form: one whose `str` does not parse back to it is refused.
    """

    source: Literal["hf", "url", "local"]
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
        if self.source == "url":
            if self.ref and not SHA256_HEX.fullmatch(self.ref):
                raise ValueError(f"a url reference's declared hash is 64 lowercase hex, got {self.ref!r}")
            parts = urlsplit(self.id)
            if not parts.scheme or not parts.netloc or re.search(r"\s", self.id):
                raise ValueError(f"url reference must be an absolute URL with a host, got {self.id!r}")

    @classmethod
    def parse(cls, text: str) -> "ModelRef":
        """Parse `org/name@rev`, `url:<url>` or `local:<path>`; raise `ValueError` on anything else."""
        source, model_id, ref = _text_fields(text)
        return cls(source=source, id=model_id, ref=ref)

    def __str__(self) -> str:
        """Return the text form that `parse` reads."""
        if self.source == "hf":
            return f"{self.id}@{self.ref}"
        return (
            f"url:{self.id}{_URL_HASH}{self.ref}" if self.source == "url" and self.ref else f"{self.source}:{self.id}"
        )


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


class LogicalKey(Frozen):
    """The exact, portable identity of a task call (ADR-002).

    `model` is a pinned model's identity; `params` and `backend_params` are canonicalised (NFC strings,
    JCS numbers) at construction and refused if they are not JSON; `inputs` maps input names to `content:` or
    `output:` identities and `profile_slices` slice names to `profile:` identities; `service` is the attestation of
    the service a server backend's call is answered by, None for any other backend. The digest is computed at
    construction, so a key that validates can be digested. No execution context, code or environment is part of the
    key.
    """

    schema_version: Annotated[int, Strict(), Field(ge=1)] = 1
    task: NonEmptyStr
    task_version: NonEmptyStr
    backend: NonEmptyStr
    backend_version: NonEmptyStr
    model: ModelIdentity | None
    params: Params
    backend_params: Params
    inputs: Annotated[Mapping[str, InputIdentity], AfterValidator(FrozenMapping), PlainSerializer(dict)]
    profile_slices: Annotated[
        Mapping[str, ProfileSliceIdentity], AfterValidator(FrozenMapping), PlainSerializer(dict)
    ] = FrozenMapping({})
    batch_formation: NonEmptyStr | None = None
    chunk_grid: NonEmptyStr | None = None
    service: Attestation | None = None

    def _derived(self) -> Mapping[str, object]:
        return {**super()._derived(), "_digest": identity_digest("logical-key@7", self.model_dump())}

    def digest(self) -> str:
        """Return `identity_digest("logical-key@7", fields)`, computed at construction."""
        return str(self.__pydantic_private__["_digest"])  # type: ignore[index]


class ExecutionContext(Frozen):
    """Where and how a result was computed; recorded with each result, never keyed (ADR-002).

    `protocol` is recorded but checked only at the worker handshake; `model_source` is how the model's
    weights were reached (`hf`, `url`, `local`, or None for a call without a model); `env_license` is the code
    license of the env, derived from its lock's license records (None when no records were handed to the runtime).
    `host` is the writer's `host_token()`, never a name. None of these, nor `host`, is fingerprinted; whether
    `env_license` is recorded is.
    """

    env_lock: NonEmptyStr
    platform: NonEmptyStr
    wheel_set: NonEmptyStr
    numerics: StrMap
    decoder: NonEmptyStr | None
    driver: StrMap
    host: NonEmptyStr
    protocol: NonEmptyStr
    model_source: Literal["hf", "url", "local"] | None
    env_license: License | None

    def fingerprint(self) -> str:
        """Return `identity_digest("context@5", fields)`: every field but the four not fingerprinted, and `licensed`.

        `licensed` is whether `env_license` is recorded.
        """
        fields = self.model_dump(exclude={"host", "protocol", "model_source", "env_license"})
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


RELATIVE_FLOOR: Final = 2.0**-40  # invariant: below it a float64 log cannot resolve one relative bucket
NAN_BUCKET: Final = INT64_MIN
POSITIVE_INFINITY_BUCKET: Final = INT64_MAX
NEGATIVE_INFINITY_BUCKET: Final = INT64_MIN + 1


class Grid(Frozen):
    """A tolerance as a precision: `step` is `np.allclose`'s `atol`, `relative` its `rtol`.

    A float `x` has bucket index `floor(x / step)` while `|x| <= seam`, and `sign(x) * (S + floor(log(|x| * r / step)
    / log(1 + r)))` above, with `r = max(relative, RELATIVE_FLOOR)`, `seam = step / r` and `S = floor(1 / r) + 1`.
    Indices are below `2**53` in magnitude; `NAN_BUCKET` and the two infinity buckets lie outside them. `-0.0` is
    `0.0`. An integer `x` under a grid whose `relative` is 0 and whose `step` is a whole number has bucket index
    `(x + step // 2) // step`, so a bucket is centred on each multiple of `step`.
    """

    step: Annotated[FiniteFloat, Field(ge=sys.float_info.min)]
    relative: Annotated[FiniteFloat, Field(ge=0)]


def _integer_buckets(a: numpy.ndarray, step: int) -> numpy.ndarray:
    size = numpy.int64(step)
    whole, rest = numpy.divmod(a.astype(numpy.int64), size)
    out: numpy.ndarray = whole + (rest + numpy.int64(step // 2)) // size
    return out


def buckets(values: object, grid: Grid) -> numpy.ndarray:
    """Return the int64 bucket index of every element of `values` under `grid`, in `values`' shape."""
    a = numpy.asarray(values)
    if a.dtype.kind == "i" and grid.relative == 0 and grid.step.is_integer() and grid.step <= INT64_MAX:
        return _integer_buckets(a, int(grid.step))
    x = a.astype(numpy.float64)
    rel = max(grid.relative, RELATIVE_FLOOR)
    seam_index = math.floor(1 / rel) + 1
    finite = numpy.isfinite(x)
    magnitude = numpy.abs(numpy.where(finite, x, 0.0))
    linear = magnitude <= grid.step / rel
    with numpy.errstate(all="ignore"):
        low = numpy.floor(numpy.where(linear, x, 0.0) / grid.step)
        scaled = numpy.log(numpy.where(linear, 1.0, magnitude)) + (math.log(rel) - math.log(grid.step))
        high = numpy.sign(x) * (seam_index + numpy.floor(scaled / math.log1p(rel)))
    out = numpy.where(finite, numpy.where(linear, low, high), 0.0).astype(numpy.int64)
    out[numpy.isnan(x)] = NAN_BUCKET
    out[numpy.isposinf(x)] = POSITIVE_INFINITY_BUCKET
    out[numpy.isneginf(x)] = NEGATIVE_INFINITY_BUCKET
    return out


def bucket(value: float, grid: Grid) -> int:
    """Return the bucket index of one number under `grid`, as a Python int."""
    return int(buckets(value, grid))


class TypeHasher(Frozen):
    """How one kernel type is canonicalised before it is hashed.

    `exact` keeps every leaf as it is; `quantised` replaces a numeric leaf whose index-free path matches a key of
    `precision` by its bucket index under that key's `Grid` (the pattern with the most literal characters wins, then
    the first in sorted order). A field path is dotted below the type's own `format` leaf, a list index written `[n]`
    and matched as `[*]`; `*` matches any characters. A leaf whose path matches an `ignore` pattern is left out.
    """

    canonical: Literal["exact", "quantised"] = "exact"
    precision: Annotated[Mapping[str, Grid], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})
    ignore: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _precision_matches_canonical(self) -> "TypeHasher":
        if (self.canonical == "quantised") != bool(self.precision):
            raise ValueError(f"a {self.canonical} hasher {'has no' if self.precision else 'needs a'} precision")
        return self

    def ignores(self, path: str) -> bool:
        """Whether the leaf at `path` is left out of the canonical form."""
        free = index_free(path)
        return any(field_pattern(p).fullmatch(free) for p in self.ignore)

    def grid(self, path: str) -> Grid | None:
        """Return the grid of the leaf at `path`, or None when it is kept exact."""
        free = index_free(path)
        hits = [p for p in self.precision if field_pattern(p).fullmatch(free)]
        return self.precision[min(hits, key=lambda p: (-len(p.replace("*", "")), p))] if hits else None


EXACT = TypeHasher()
"""The hasher of a type a policy does not name: every leaf exact."""


class IdentityPolicy(Formatted):
    """A named set of per-type hashers (`TypeHasher`), by kernel type `<name>@<major>`.

    A type without an entry is hashed exact. A policy holds no comparison and no threshold: two values match when
    their identities are equal.
    """

    format: FormatTag = IDENTITY_POLICY_FORMAT
    name: NonEmptyStr
    types: Annotated[Mapping[str, TypeHasher], AfterValidator(FrozenMapping), PlainSerializer(dict)] = FrozenMapping({})

    port_value: ClassVar[bool] = False

    def hasher(self, type_tag: str) -> TypeHasher:
        """Return the hasher of the kernel type `type_tag`, `EXACT` when the policy names none."""
        return self.types.get(type_tag, EXACT)

    def slice(self, types: Iterable[str]) -> str:
        """Return the digest of the hashers of `types`: the policy slice a key carries, without the policy's name."""
        return identity_digest("identity-slice@1", {t: self.hasher(t).model_dump() for t in sorted(set(types))})

    def digest(self) -> str:
        """Return the digest of the whole policy, name included."""
        return identity_digest("identity-policy@1", self.model_dump())


def _numeric(node: object) -> bool:
    if isinstance(node, numpy.ndarray):
        return node.dtype.kind in "iuf"
    return isinstance(node, int | float | numpy.integer | numpy.floating) and not isinstance(node, bool)


def _canonical(node: object, path: str, hasher: TypeHasher) -> object:
    if isinstance(node, Mapping):
        children = ((str(k), v, f"{path}.{k}" if path else str(k)) for k, v in node.items())
        return {k: _canonical(v, p, hasher) for k, v, p in children if not hasher.ignores(p)}
    if isinstance(node, list | tuple):
        elements = ((v, f"{path}[{i}]") for i, v in enumerate(node))
        return [_canonical(v, p, hasher) for v, p in elements if not hasher.ignores(p)]
    grid = hasher.grid(path) if _numeric(node) else None
    if grid is None:
        return node
    return buckets(node, grid) if isinstance(node, numpy.ndarray) else bucket(float(node), grid)  # type: ignore[arg-type]


def canonical_form(value: object, hasher: TypeHasher) -> object:
    """Return `value`'s canonical form under `hasher`: its wire form with ignored leaves left out and bucketed leaves.

    A kernel value is read as its wire form (`wire_form`), anything else as it is.
    """
    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415 - wire imports this module through signals

    return _canonical(wire_form(value) if isinstance(value, Frozen) else value, "", hasher)


def content_identity(value: object, hasher: TypeHasher | None = None) -> InputIdentity:
    """Return the content identity of an input `value`: `content:` and a 64-hex digest.

    A text, and a recording read from a file, keep their own identity (the digest of their bytes) under every
    hasher. With `hasher` any other value has the digest of its canonical form (`canonical_form`) under `hasher`;
    without, a recording has its own identity, any other kernel value its `canonical_digest` and anything else the
    digest of its JSON.

    Raises:
        ValueError: with a hasher, if a kernel value has no wire form or holds a source not yet read.
    """
    from senselab_core.kernel.signals import PlainText, Recording, RegularGroup  # noqa: PLC0415 - signals imports this

    if isinstance(value, PlainText):
        return value.identity
    sourced = isinstance(value, Recording) and any(
        isinstance(g, RegularGroup) and g.source_stamp is not None for g in value.groups.values()
    )
    if isinstance(value, Recording) and (hasher is None or sourced):
        return value.identity
    if hasher is not None:
        fields = {"hasher": hasher.model_dump(), "form": canonical_form(value, hasher)}
        return "content:" + value_digest("identity-form", fields)
    if isinstance(value, Frozen):
        return "content:" + value.canonical_digest()
    return "content:" + value_digest("json", {"value": value})
