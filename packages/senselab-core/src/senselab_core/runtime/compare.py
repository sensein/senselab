"""Output agreement by standard comparisons: hash equality, exact equality, and `isclose` within named thresholds.

`runtime/data/comparison.yaml` (`comparison@1.1`) declares, per kernel type, how each field of its wire form
compares (`COMPARISONS`); the thresholds its rules name are the run config's (`RunConfigFile.load`, over the packaged
`runtime/data/run/default@1.yaml`). `compare` decides whether two outputs agree and returns the field-level
differences, each with the threshold it was judged by. Outputs are compared as their flattened leaves (`flatten`).
"""

import difflib
import functools
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import numpy
from pydantic import AfterValidator, Field, PlainSerializer, Strict, field_serializer, field_validator

from senselab_core.kernel._base import FiniteFloat, Frozen, FrozenMapping, NonEmptyStr, thawed, value_digest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.formats import FORMAT_PATTERN, RUN_CONFIG_FORMAT, FormatTag, Formatted, FormatVerdict, check
from senselab_core.kernel.identity import TIME_STEP_FIELD, field_pattern, index_free
from senselab_core.kernel.wire import TYPE_TAGS
from senselab_core.runtime.calibration import RunCalibration
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.layers import BASE_PROFILE, JsonDocument, load_profile

COMPARISON_FORMAT = "comparison@1.1"
FRAMES = "frames"
"""The `close` of a rule within a number of steps of the value's own `time_step_ns`, and the key giving that number."""

Value = list[float | None] | str
"""One output leaf: numbers as a float list, a None where a value is absent, or anything else as its JSON."""
Fields = dict[str, Value]
"""An output's leaves by dotted path."""

FLATTEN_VERSION = "flatten@2"
"""The version of `flatten` and its path form, recorded with every flattened file; a change to either bumps it."""


def stale_flatten(raw: Mapping[str, object], fmt: str) -> str | None:
    """Return why a file of flattened fields is not of format `fmt` and `FLATTEN_VERSION`, or None when it is."""
    if raw.get("format") == fmt and raw.get("flatten") == FLATTEN_VERSION:
        return None
    return f"written by {raw.get('flatten', 'flatten@1')} as {raw.get('format')}, read {FLATTEN_VERSION} as {fmt}"


def _numeric(value: object) -> bool:
    if isinstance(value, (bool, str)):
        return False
    if isinstance(value, numpy.ndarray):
        return value.dtype.kind in "biuf"
    try:
        numpy.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return True


class NotWireForm(TypeError):
    """A value `flatten` reads that is not a wire form, such as a decoded kernel value."""


def flatten(value: object, prefix: str = "") -> Fields:
    """Return the leaves of a wire form `value` by dotted path (`FLATTEN_VERSION`).

    Numbers, None and numeric arrays are float lists, a None (or NaN) where a value is absent; a non-numeric
    array is flattened element by element, like a list; a string or bool is its JSON.

    Raises:
        NotWireForm: a leaf is none of these (a kernel value compares as its `wire_form`); it names the path.
    """
    if isinstance(value, numpy.ndarray) and not _numeric(value):
        return flatten(value.tolist(), prefix)
    if isinstance(value, Mapping):
        out: Fields = {}
        for key in sorted(value, key=str):
            out |= flatten(value[key], f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(value, (list, tuple)) and not _numeric(value):
        out = {}
        for n, element in enumerate(value):
            out |= flatten(element, f"{prefix}[{n}]")
        return out
    if _numeric(value):
        floats = numpy.asarray(value, dtype=float).ravel().tolist()
        return {prefix: [None if math.isnan(x) else x for x in floats]}
    if isinstance(value, (str, bool)):
        return {prefix: json.dumps(value)}
    raise NotWireForm(f"{prefix or 'the value'} is a {type(value).__name__}, not a wire form")


class Threshold(Frozen):
    """`isclose` bounds: `actual` agrees with `expected` when `|actual - expected| <= atol + rtol * |expected|`."""

    rtol: Annotated[FiniteFloat, Field(ge=0)]
    atol: Annotated[FiniteFloat, Field(ge=0)]


class UnknownThreshold(ValueError):
    """A run config names a threshold, or a key, that the packaged run config does not define."""


class Thresholds(Frozen):
    """The named thresholds a comparison reads; `canonical_digest` is what a verify or parity decision records.

    `frames` holds, by kernel type `<name>@<major>`, the frames a type with a frames rule is judged within (0 is
    exact); a type it does not hold takes its comparison's (`frames_of`).
    """

    by_name: Mapping[str, Threshold]
    frames: Annotated[
        Mapping[str, Annotated[int, Strict(), Field(ge=0)]], AfterValidator(FrozenMapping), PlainSerializer(dict)
    ] = FrozenMapping({})


class IdentitySection(Frozen):
    """The run config's `identity` section: the identity policy in force and the user's own policies.

    Attributes:
        policy: The name of the policy a run keys inputs under: a packaged one, a registered one or one of `policies`.
        policies: The user's policies by name, each a mapping of kernel type to `{canonical: exact | quantised}`,
            read by `identity_policies.config_policy`.
        environment: Backend name, or `*`, to `context` or `keyed`, merged over the chosen policy's `environment`.
    """

    policy: NonEmptyStr
    policies: JsonDocument = FrozenMapping({})
    environment: JsonDocument = FrozenMapping({})


class RunConfigFile(Formatted):
    """A run config: the comparison `thresholds`, the `calibration` overrides and the `identity` section.

    `load` is the one reader: a user's run config, through its `extends:` chain, over the packaged
    `runtime/data/run/default@1.yaml`. `config_hash` is the identity of the validated config, so configs that
    validate to the same values share it however they were written.
    """

    format: FormatTag = RUN_CONFIG_FORMAT
    thresholds: Thresholds
    calibration: RunCalibration = RunCalibration()
    identity: IdentitySection

    port_value: ClassVar[bool] = False

    @field_validator("thresholds", mode="before")
    @classmethod
    def _by_name(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        given = {t: b[FRAMES] for t, b in value.items() if isinstance(b, Mapping) and FRAMES in b}
        return {"by_name": {n: b for n, b in value.items() if n not in given}, "frames": given}

    @field_serializer("thresholds")
    def _as_written(self, value: Thresholds) -> dict[str, dict[str, Any]]:
        named = {name: bound.model_dump() for name, bound in value.by_name.items()}
        return named | {t: {FRAMES: n} for t, n in value.frames.items()}

    @classmethod
    def load(cls, override: Mapping[str, Any] | Path | None = None) -> "RunConfigFile":
        """Return the run config `override` names (a run config mapping or YAML file) over the packaged one.

        A threshold of `override` may set `rtol`, `atol` or both, and a kernel type with a frames rule its `frames`
        (default its comparison's); `calibration` may set `trust`; `identity` may set `policy`, `policies` and
        `environment`.

        Raises:
            UnknownThreshold: a key, threshold, calibration or identity key the packaged run config lacks.
            ExtendsCycle: the file's `extends:` chain comes back to a file it already reads.
            pydantic.ValidationError: a format of another name or major, a section that is not a mapping, or an
                invalid bound or calibration value.
        """
        if override is None:
            return _packaged_config()
        source = override if isinstance(override, Path) else str(BASE_PROFILE["run"])
        loaded = load_profile("run", source, overrides=None if isinstance(override, Path) else override)
        merged: dict[str, Any] = thawed(loaded.document)
        _known("run config key", merged, cls.model_fields)
        framed = frame_defaults(COMPARISONS)
        _known("threshold", merged.get("thresholds"), (*_packaged_thresholds(), *framed))
        for name, bound in (merged["thresholds"] if isinstance(merged.get("thresholds"), Mapping) else {}).items():
            fields = (FRAMES,) if name in framed else tuple(Threshold.model_fields)
            _known(f"key of threshold {name!r}", bound, fields)
        if isinstance(merged.get("thresholds"), Mapping):
            merged["thresholds"] = {t: {FRAMES: n} for t, n in framed.items()} | dict(merged["thresholds"])
        _known("calibration key", merged.get("calibration"), RunCalibration.model_fields)
        _known("identity key", merged.get("identity"), IdentitySection.model_fields)
        return cls.model_validate(merged)

    @property
    def config_hash(self) -> str:
        """The digest of this config's values, which a run stamps and keys read."""
        return self.canonical_digest()


@functools.cache
def _packaged_config() -> RunConfigFile:
    return RunConfigFile.load({})


@functools.cache
def _packaged_thresholds() -> tuple[str, ...]:
    return tuple(thawed(load_profile("run", str(BASE_PROFILE["run"])).document)["thresholds"])


def _known(what: str, given: object, known: Iterable[str]) -> None:
    if not isinstance(given, Mapping):
        return
    names = sorted(known)
    for name in sorted(set(map(str, given)) - set(names)):
        closest = difflib.get_close_matches(name, names, n=1)
        raise UnknownThreshold(f"unknown {what} {name!r}" + (f"; did you mean {closest[0]!r}?" if closest else ""))


@dataclass(frozen=True)
class Rule:
    """How one field compares: `exact`, `close` within the threshold named `threshold`, `optional` or `ignored`.

    A `close` rule with `frames` (its `threshold` then `FRAMES`) is within `frames` steps of the `time_step_ns` of the
    kernel value holding the field: `atol` `frames * time_step_ns`, `rtol` 0.

    `optional` marks the parent of an optional nested value (`span: Span | None`): absent it is one `[None]` leaf,
    present it is the leaves below it, so None against None agrees and None against a value differs at the parent.
    `ignored` marks provenance a value carries and is not made of (`Absent.source`): it is never judged.
    """

    kind: Literal["exact", "close", "optional", "ignored"]
    threshold: str | None = None
    frames: int | None = None


@dataclass(frozen=True)
class TypeComparison:
    """How a kernel type's fields compare: `(pattern, rule)` pairs, first match wins, and its label columns.

    `holds` is the field pattern a value of the type holds its content at (`holds_content`); None when any field does.
    """

    fields: tuple[tuple[str, Rule], ...]
    match_labels: tuple[str, str, str] | None = None
    holds: str | None = None

    def rule(self, relative: str) -> Rule | None:
        """Return the rule of the first pattern matching the index-free `relative` path, or None."""
        free = index_free(relative)
        return next((r for p, r in self.fields if field_pattern(p).fullmatch(free)), None)


def _rule(where: str, raw: object) -> Rule:
    if raw == "exact":
        return Rule("exact")
    if raw == "optional":
        return Rule("optional")
    if raw == "ignored":
        return Rule("ignored")
    if isinstance(raw, Mapping) and raw.get("close") == FRAMES:
        n = raw.get(FRAMES)
        if set(raw) == {"close", FRAMES} and isinstance(n, int) and not isinstance(n, bool) and n >= 1:
            return Rule("close", FRAMES, n)
    elif isinstance(raw, Mapping) and set(raw) == {"close"} and isinstance(raw["close"], str) and raw["close"]:
        return Rule("close", raw["close"])
    raise ValueError(
        f"{COMPARISON_FORMAT} {where}: a rule is 'exact', 'optional', 'ignored', {{close: <threshold>}} or"
        f" {{close: frames, frames: <n >= 1>}}, got {raw!r}"
    )


def parse_comparisons(text: str) -> Mapping[str, TypeComparison]:
    """Return the per-type comparisons a `comparison@1.1` document declares, keyed by `<name>@<major>`.

    Raises:
        ValueError: the document is not of that format and form.
    """
    raw = load_yaml(text, "comparison table")
    if check(COMPARISON_FORMAT, raw.get("format")) is not FormatVerdict.ACCEPTED or not isinstance(
        raw.get("types"), dict
    ):
        raise ValueError(f"a comparison table is a mapping of format {COMPARISON_FORMAT!r} and 'types'")
    out = {}
    for name, entry in raw["types"].items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("fields"), dict)
            or set(entry) - {"fields", "match_labels", "holds"}
        ):
            raise ValueError(
                f"{COMPARISON_FORMAT} type {name}: a mapping of 'fields' and optional 'match_labels' and 'holds'"
            )
        holds = entry.get("holds")
        if holds is not None and (not isinstance(holds, str) or not holds):
            raise ValueError(f"{COMPARISON_FORMAT} type {name}: holds is a non-empty field pattern")
        labels = entry.get("match_labels")
        if labels is not None and (not isinstance(labels, dict) or set(labels) != {"label", "start", "end"}):
            raise ValueError(f"{COMPARISON_FORMAT} type {name}: match_labels names 'label', 'start' and 'end'")
        if len({r.get(FRAMES) for r in entry["fields"].values() if isinstance(r, dict) and FRAMES in r}) > 1:
            raise ValueError(f"{COMPARISON_FORMAT} type {name}: every frames rule of a type has one `frames`")
        out[str(name)] = TypeComparison(
            fields=tuple((str(p), _rule(f"{name}.{p}", r)) for p, r in entry["fields"].items()),
            match_labels=None if labels is None else (labels["label"], labels["start"], labels["end"]),
            holds=holds,
        )
    return out


def frame_defaults(comparisons: Mapping[str, "TypeComparison"]) -> dict[str, int]:
    """Return each kernel type's `frames`, by `<name>@<major>`, for the types with a frames rule."""
    return {t: f for t, c in sorted(comparisons.items()) for f in {r.frames for _, r in c.fields if r.frames}}


def frames_of(thresholds: Thresholds, tag: str, comparisons: Mapping[str, "TypeComparison"] | None = None) -> int:
    """Return the frames type `tag` is judged within: `thresholds.frames`, else its comparison's `frames`.

    Raises:
        KeyError: `tag` has no frames rule.
    """
    if tag in thresholds.frames:
        return thresholds.frames[tag]
    return frame_defaults(COMPARISONS if comparisons is None else comparisons)[tag]


COMPARISONS: Mapping[str, TypeComparison] = parse_comparisons(
    resources.files("senselab_core.runtime").joinpath("data", "comparison.yaml").read_text("utf-8")
)
"""The packaged per-type comparisons, by `<name>@<major>`."""


class UndeclaredComparison(LookupError):
    """A kernel type, or a path of one, that declares no comparison; `tag` is its format tag, `path` the path if any."""

    def __init__(self, tag: str, path: str | None = None) -> None:
        """Name the format tag and the path."""
        what = (
            f"kernel type {tag!r} declares no comparison"
            if path is None
            else f"{tag!r} declares no comparison for {path!r}"
        )
        super().__init__(f"{what} in {COMPARISON_FORMAT}")
        self.tag = tag
        self.path = path


Comparisons = Mapping[str, TypeComparison]
"""Per-type comparisons by `<name>@<major>`, as `parse_comparisons` returns them."""


def _type_of(leaf: Value | None, comparisons: Comparisons) -> str | None:
    if not isinstance(leaf, str):
        return None
    try:
        tag = json.loads(leaf)
    except ValueError:
        return None
    if not isinstance(tag, str) or re.fullmatch(FORMAT_PATTERN, tag) is None:
        return None
    key = tag.split(".", 1)[0]
    if key in comparisons:
        return key
    if key in TYPE_TAGS:
        raise UndeclaredComparison(tag)
    return None


def _filled(leaf: Value) -> bool:
    return any(x is not None for x in leaf) if isinstance(leaf, list) else leaf not in ('""', "null")


ABSENT_TYPE = Absent.model_fields["format"].default.rpartition(".")[0]
"""The `<name>@<major>` of `Absent`, whose wire form holds no content."""


def holds_content(value: object, comparisons: Comparisons | None = None) -> bool:
    """Whether the wire form `value` holds content.

    An `Absent` in it holds none, and its leaves are set aside. Each other kernel value in it whose type declares
    `holds` must have a filled leaf (a non-empty text or a number) at a path below it matching that pattern. A value
    with no such kernel value needs any filled leaf other than a `format`.

    Raises:
        UndeclaredComparison: as `typed_values`.
    """
    table = COMPARISONS if comparisons is None else comparisons
    fields = flatten(value)
    typed = typed_values(fields, table)
    gaps = [p for p, t in typed.items() if t == ABSENT_TYPE]
    fields = {p: leaf for p, leaf in fields.items() if all(_below(p, gap) is None for gap in gaps)}
    held = {p: table[t].holds for p, t in typed.items() if p not in gaps and table[t].holds is not None}
    if not held:
        return any(_filled(leaf) for path, leaf in fields.items() if path.rpartition(".")[2] != "format")
    return all(
        any(
            _filled(leaf)
            and (relative := _below(path, prefix)) is not None
            and field_pattern(pattern).fullmatch(index_free(relative))
            for path, leaf in fields.items()
        )
        for prefix, pattern in held.items()
    )


def _below(path: str, prefix: str) -> str | None:
    """Return `path` relative to the kernel value at `prefix` (`""` the root), or None when it lies outside it."""
    if not prefix:
        return path
    return path.removeprefix(f"{prefix}.") if path.startswith(f"{prefix}.") else None


def typed_values(fields: Mapping[str, Value], comparisons: Comparisons | None = None) -> dict[str, str]:
    """Return the path prefixes holding a kernel value's wire form, each with its type's `<name>@<major>`.

    A kernel value is found by its `format` leaf under any path; the root's prefix is `""`. `comparisons` defaults to
    `COMPARISONS`.

    Raises:
        UndeclaredComparison: a kernel value's type has no entry in `comparisons`.
    """
    table = COMPARISONS if comparisons is None else comparisons
    out = {}
    for path, leaf in fields.items():
        prefix, _, name = path.rpartition(".")
        if name == "format" and (kind := _type_of(leaf, table)) is not None:
            out[prefix] = kind
    return out


def _owner(path: str, prefixes: Sequence[str]) -> str | None:
    """Return the longest prefix in `prefixes` that `path` lies under."""
    return next((p for p in prefixes if p == "" or path.startswith(f"{p}.")), None)


def best_assignment(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return the one-to-one (row, column) pairs of largest total weight, as many as the smaller side.

    With a tie it returns the optimum whose sorted `(row, column)` sequence is lexically smallest.
    """
    n, m = len(weights), len(weights[0]) if weights else 0
    wanted = min(n, m)
    best = _total(weights, _hungarian(weights))
    chosen: list[tuple[int, int]] = []
    for i in range(n):
        if len(chosen) == wanted:
            break
        used = {c for _, c in chosen}
        free = [j for j in range(m) if j not in used]
        for j in free:
            rest_rows = list(range(i + 1, n))
            rest_cols = [c for c in free if c != j]
            if min(len(rest_rows), len(rest_cols)) != wanted - len(chosen) - 1:
                continue
            sub = [[weights[r][c] for c in rest_cols] for r in rest_rows]
            total = _total(weights, chosen) + weights[i][j] + _total(sub, _hungarian(sub))
            if math.isclose(total, best, rel_tol=1e-12, abs_tol=1e-12):
                chosen.append((i, j))
                break
    if len(chosen) != wanted:
        raise ValueError(f"no optimal assignment of {wanted} pairs found in the weights")
    return chosen


def _total(weights: Sequence[Sequence[float]], pairs: Sequence[tuple[int, int]]) -> float:
    return math.fsum(weights[i][j] for i, j in pairs)


def _hungarian(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return one optimal assignment of `weights` (Hungarian method), as many pairs as the smaller side."""
    n, m = len(weights), len(weights[0]) if weights else 0
    size = max(n, m)
    top = max((w for row in weights for w in row), default=0.0)
    cost = [[top - (weights[i][j] if i < n and j < m else 0.0) for j in range(size)] for i in range(size)]
    u, v, match, way = [0.0] * (size + 1), [0.0] * (size + 1), [0] * (size + 1), [0] * (size + 1)
    for i in range(1, size + 1):
        match[0], column = i, 0
        least, used = [float("inf")] * (size + 1), [False] * (size + 1)
        while match[column]:
            used[column], row, delta, nxt = True, match[column], float("inf"), 0
            for j in range(1, size + 1):
                if not used[j]:
                    reduced = cost[row - 1][j - 1] - u[row] - v[j]
                    if reduced < least[j]:
                        least[j], way[j] = reduced, column
                    if least[j] < delta:
                        delta, nxt = least[j], j
            for j in range(size + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            column = nxt
        while column:
            previous = way[column]
            match[column] = match[previous]
            column = previous
    return sorted((match[j] - 1, j - 1) for j in range(1, size + 1) if match[j] - 1 < n and j - 1 < m)


def _relabel_one(
    expected: Mapping[str, Value], actual: Mapping[str, Value], prefix: str, columns: tuple[str, str, str]
) -> Fields:
    base = f"{prefix}." if prefix else ""
    label = re.compile(re.escape(f"{base}{columns[0]}") + r"\[(\d+)\]")
    times = (f"{base}{columns[1]}", f"{base}{columns[2]}")

    def keys(fields: Mapping[str, object]) -> list[str]:
        found = [(int(m.group(1)), k) for k in fields if (m := label.fullmatch(k))]
        return [k for _, k in sorted(found)]

    ek, ak = keys(expected), keys(actual)
    if not ek or not ak or any(t not in expected or t not in actual for t in times):
        return dict(actual)
    elabel = [json.loads(str(expected[k])) for k in ek]
    alabel = [json.loads(str(actual[k])) for k in ak]
    rows, cols = sorted(set(elabel)), sorted(set(alabel))
    overlap = [[0.0] * len(cols) for _ in rows]
    spans = [[list(f[t]) for t in times] for f in (expected, actual)]
    if any(len(s) != len(k) for s, k in ((spans[0][0], ek), (spans[1][0], ak))):
        return dict(actual)
    for i, (es, ee) in enumerate(zip(*spans[0], strict=True)):
        for j, (a_s, a_e) in enumerate(zip(*spans[1], strict=True)):
            if None not in (es, ee, a_s, a_e):
                overlap[rows.index(elabel[i])][cols.index(alabel[j])] += max(0.0, min(ee, a_e) - max(es, a_s))
    mapped = {cols[c]: rows[r] for r, c in best_assignment(overlap) if overlap[r][c] > 0}
    out = dict(actual)
    for k, name in zip(ak, alabel, strict=True):
        out[k] = json.dumps(mapped.get(name, f"<unmatched:{name}>"))
    return out


def relabel(
    expected: Mapping[str, Value], actual: Mapping[str, Value], comparisons: Comparisons | None = None
) -> Fields:
    """Return `actual` with the labels of each kernel value that declares `match_labels` renamed to `expected`'s.

    Labels are arbitrary per run, so they are mapped one to one by most shared time (the map DER scores under); a
    label with no counterpart (no shared time) is renamed to one no expected label equals. `actual` is unchanged
    where either side has no labelled spans.
    """
    table = COMPARISONS if comparisons is None else comparisons
    out = dict(actual)
    typed = typed_values(expected, table) | typed_values(actual, table)
    for prefix, kind in sorted(typed.items()):
        columns = table[kind].match_labels
        if columns is not None:
            out = _relabel_one(expected, out, prefix, columns)
    return out


class Difference(Frozen):
    """One leaf that differs: its path, the rule and threshold that judged it, both sides and how far apart they are.

    `expected` and `actual` are the values (a numeric leaf of more than `SUMMARY_VALUES` as its length and range, a
    text leaf cut at `SUMMARY_CHARS`). `absolute` and `relative` are the largest `|actual - expected|` and
    `|actual - expected| / |expected|` over a numeric leaf's paired values, None where undefined.
    """

    path: str
    rule: Literal["exact", "close", "optional", "missing"]
    threshold: str | None
    bound: Threshold | None
    expected: str
    actual: str
    absolute: FiniteFloat | None
    relative: FiniteFloat | None
    detail: str


@dataclass(frozen=True)
class Comparison:
    """Whether two outputs agree, the leaves that differ, and the thresholds that judged them.

    `thresholds` is their digest; `frames` the frames each kernel type with a frames rule in the outputs was judged
    within.
    """

    agree: bool
    differences: tuple[Difference, ...]
    thresholds: str
    frames: Mapping[str, int] = field(default_factory=dict)

    @property
    def paths(self) -> tuple[str, ...]:
        """The paths that differ."""
        return tuple(d.path for d in self.differences)


SUMMARY_VALUES = 4
"""A numeric leaf of at most this many values is summarised as its values, a longer one as its length."""
SUMMARY_CHARS = 80
"""A text leaf is summarised as its first this many characters."""


def _summary(leaf: Value | None) -> str:
    if leaf is None:
        return "absent"
    if isinstance(leaf, str):
        return leaf if len(leaf) <= SUMMARY_CHARS else f"{leaf[:SUMMARY_CHARS]}..."
    if len(leaf) <= SUMMARY_VALUES:
        return repr(leaf)
    present = [x for x in leaf if x is not None]
    return f"{len(leaf)} values in [{min(present):g}, {max(present):g}]" if present else f"{len(leaf)} absent values"


def _gap(a: Value, b: Value) -> tuple[float | None, float | None]:
    """Return the largest absolute and relative difference over the paired numbers of `a` and `b`, None if undefined."""
    if isinstance(a, str) or isinstance(b, str) or len(a) != len(b):
        return None, None
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return None, None
    want, got = (numpy.asarray(side, dtype=float) for side in zip(*pairs, strict=True))
    with numpy.errstate(invalid="ignore"):
        gap = numpy.abs(got - want)
        nonzero = want != 0
        absolute = float(gap.max())
        relative = float((gap[nonzero] / numpy.abs(want[nonzero])).max()) if nonzero.any() else None
    return tuple(x if x is not None and math.isfinite(x) else None for x in (absolute, relative))  # type: ignore[return-value]


def _exact(a: Value, b: Value) -> str | None:
    if a == b:
        return None
    if isinstance(a, str) or isinstance(b, str):
        return "not equal"
    if len(a) != len(b):
        return f"{len(a)} values against {len(b)}"
    unequal = [n for n, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return f"{len(unequal)} of {len(a)} values not equal, first at [{unequal[0]}]"


def _close(a: Value, b: Value, bound: Threshold) -> str | None:
    if isinstance(a, str) or isinstance(b, str):
        return None if a == b else "not equal"
    if len(a) != len(b):
        return f"{len(a)} values against {len(b)}"
    if any((x is None) != (y is None) for x, y in zip(a, b, strict=True)):
        return "an absent value against a number"
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return None
    want, got = (numpy.asarray(side, dtype=float) for side in zip(*pairs, strict=True))
    close = numpy.isclose(got, want, rtol=bound.rtol, atol=bound.atol)
    if close.all():
        return None
    gap = numpy.nan_to_num(numpy.abs(got - want), nan=numpy.inf)
    largest = float(numpy.where(close, 0.0, gap).max())
    return (
        f"{int((~close).sum())} of {len(pairs)} values beyond rtol {bound.rtol:g} atol {bound.atol:g},"
        f" largest |difference| {largest:g}"
    )


def _bound(  # noqa: PLR0913 - the rule, where its value lies and is of what type, both sides, the thresholds
    rule: Rule,
    owner: str | None,
    tag: str | None,
    expected: Mapping[str, Value],
    actual: Mapping[str, Value],
    thresholds: Thresholds,
) -> Threshold | None:
    """Return the bound a rule judges by: its named threshold, or `frames_of` steps of its value's `time_step_ns`.

    A frame rule reads the expected side's step, else the actual side's; two steps differ as their own exact leaf.

    Raises:
        ValueError: a frame rule whose value holds no `time_step_ns`.
    """
    if rule.frames is None:
        return thresholds.by_name[rule.threshold] if rule.threshold is not None else None
    where = f"{owner}.{TIME_STEP_FIELD}" if owner else TIME_STEP_FIELD
    step = expected.get(where) or actual.get(where)
    if not isinstance(step, list) or len(step) != 1 or step[0] is None:
        raise ValueError(f"a {FRAMES} rule reads {where!r}, which the value does not hold as one number")
    return Threshold(rtol=0.0, atol=frames_of(thresholds, str(tag)) * step[0])


def _judge(path: str, a: Value | None, b: Value | None, rule: Rule, bound: Threshold | None) -> Difference | None:
    if a is None or b is None:
        return Difference(
            path=path,
            rule="missing",
            threshold=None,
            bound=None,
            expected=_summary(a),
            actual=_summary(b),
            absolute=None,
            relative=None,
            detail="present on one side only",
        )
    why = _close(a, b, bound) if bound is not None else _exact(a, b)
    if why is None:
        return None
    absolute, relative = _gap(a, b)
    return Difference(
        path=path,
        rule=rule.kind,
        threshold=rule.threshold,
        bound=bound,
        expected=_summary(a),
        actual=_summary(b),
        absolute=absolute,
        relative=relative,
        detail=why,
    )


def _optional_gaps(
    expected: Mapping[str, Value], actual: Mapping[str, Value], rules: Mapping[str, Rule]
) -> dict[str, Difference]:
    """Return a difference per `optional` parent that is a `[None]` leaf on one side and nested leaves on the other."""
    out = {}
    for path, rule in rules.items():
        if rule.kind != "optional" or (path in expected) == (path in actual):
            continue
        absent, present = (expected, actual) if path in expected else (actual, expected)
        if absent[path] != [None] or not any(k.startswith(f"{path}.") for k in present):
            continue
        out[path] = Difference(
            path=path,
            rule="optional",
            threshold=None,
            bound=None,
            expected="absent" if absent is expected else "present",
            actual="absent" if absent is actual else "present",
            absolute=None,
            relative=None,
            detail="absent on one side, present on the other",
        )
    return out


def compare_fields(
    expected: Mapping[str, Value],
    actual: Mapping[str, Value],
    thresholds: Thresholds,
    comparisons: Comparisons | None = None,
) -> Comparison:
    """Return whether flattened outputs agree, leaf by leaf under each kernel type's declared comparison.

    A leaf under a kernel value (found by its `format` leaf) is judged by its type's first matching rule in
    `comparisons` (default `COMPARISONS`); any other leaf is exact. Labels a type matches are mapped first
    (`relabel`). Equal leaves agree before any rule is looked up. A leaf on one side only is a difference; an
    `optional` parent absent on one side and present on the other is one difference at the parent.

    Raises:
        UndeclaredComparison: a kernel value's type has no entry in `comparisons`, or a leaf that differs lies under
            a type that declares no rule for its path.
        KeyError: a rule names a threshold `thresholds` lacks.
        ValueError: a frame rule's value holds no `time_step_ns`.
    """
    table = COMPARISONS if comparisons is None else comparisons
    digest = thresholds.canonical_digest()
    typed = typed_values(expected, table) | typed_values(actual, table)
    framed = frame_defaults(table)
    frames = {t: frames_of(thresholds, t, table) for t in sorted(set(typed.values())) if t in framed}
    if expected == actual:
        return Comparison(agree=True, differences=(), thresholds=digest, frames=frames)
    actual = relabel(expected, actual, table)
    prefixes = sorted(typed, key=len, reverse=True)
    paths = sorted(expected.keys() | actual.keys())
    owners = {p: _owner(p, prefixes) for p in paths}
    rules: dict[str, Rule] = {}
    for path in paths:
        owner = owners[path]
        found_rule = (
            Rule("exact") if owner is None else table[typed[owner]].rule(path[len(owner) + 1 :] if owner else path)
        )
        if found_rule is None:
            if expected.get(path) == actual.get(path):
                continue
            raise UndeclaredComparison(typed[owner or ""], path)
        rules[path] = found_rule
    gaps = _optional_gaps(expected, actual, rules)
    found = list(gaps.values())
    for path in paths:
        if (
            path not in rules
            or rules[path].kind == "ignored"
            or path in gaps
            or any(path.startswith(f"{p}.") for p in gaps)
        ):
            continue
        a, b = expected.get(path), actual.get(path)
        if a is not None and a == b:
            continue
        bound = _bound(rules[path], owners[path], typed.get(owners[path] or ""), expected, actual, thresholds)
        if (difference := _judge(path, a, b, rules[path], bound)) is not None:
            found.append(difference)
    found.sort(key=lambda d: d.path)
    return Comparison(agree=not found, differences=tuple(found), thresholds=digest, frames=frames)


def compare(
    expected: Mapping[str, object],
    actual: Mapping[str, object],
    thresholds: Thresholds,
    comparisons: Comparisons | None = None,
) -> Comparison:
    """Return whether two outputs agree: equal hashes agree at once; otherwise `compare_fields` of their leaves.

    Every kernel value in either output must have a comparison in `comparisons`, equal hashes or not.

    Raises:
        NotWireForm: either output holds a value that is not a wire form (`flatten`).
        UndeclaredComparison: a kernel value's type has no entry in `comparisons` (default `COMPARISONS`).
        KeyError: a rule names a threshold `thresholds` lacks.
    """
    leaves = flatten(expected), flatten(actual)
    for side in leaves:
        typed_values(side, comparisons)
    try:
        if value_digest("output", dict(expected)) == value_digest("output", dict(actual)):
            return compare_fields(leaves[0], leaves[0], thresholds, comparisons)
    except ValueError:
        pass
    return compare_fields(*leaves, thresholds, comparisons)
