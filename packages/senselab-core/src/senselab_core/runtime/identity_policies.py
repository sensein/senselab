"""Identity policies: the packaged `bytes` and `close`, and the registry of user policies.

`runtime/data/identity_policies.yaml` (`identity-policies@2.0`) lists, per policy and kernel type, whether the type's
hasher is `exact` or `quantised`, and under `environment` where each backend's env lock goes (`context` or `keyed`,
by backend name or `*`); a run config's `identity` section chooses one, may define more and may set `environment`
over the chosen policy's (`config_policy`). A `quantised` type takes its precision from that type's `close` fields in
`runtime/data/comparison.yaml` at the run config's thresholds: a field's `atol` is the grid's `step` and its `rtol`
the grid's `relative`; a field whose `atol` is 0 is kept exact; a `frames` field is a `FrameGrid` of the type's
`frames_of`, kept exact at 0. A policy is built when it is asked for, so one that cannot be built blocks no other.
`register_identity_policy` adds a user's policy, user types included.
"""

import functools
from collections.abc import Mapping
from importlib import resources
from typing import Any

from senselab_core.kernel.formats import IDENTITY_POLICIES_FORMAT
from senselab_core.kernel.identity import ANY_BACKEND, FrameGrid, Grid, IdentityPolicy, ReusePolicy, TypeHasher
from senselab_core.kernel.wire import TYPE_TAGS
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile, Thresholds, TypeComparison, frames_of
from senselab_core.runtime.config import load_yaml

_ENTRY_KEYS = frozenset({"canonical"})
ENVIRONMENT = "environment"
"""The key of a policy body, and of a run config's `identity` section, mapping backends to environment modes."""
_MODES = frozenset({"context", "keyed"})
_USER: dict[str, IdentityPolicy] = {}


class IdentityPolicyError(ValueError):
    """An identity policy table that is malformed, or a policy that cannot be registered or found."""


def _precision(
    tag: str, comparison: TypeComparison, comparisons: Mapping[str, TypeComparison], thresholds: Thresholds
) -> dict[str, Grid | FrameGrid]:
    found: dict[str, Grid | FrameGrid] = {}
    for pattern, rule in comparison.fields:
        if rule.kind != "close":
            continue
        if rule.frames is not None:
            if frames := frames_of(thresholds, tag, comparisons):
                found[pattern] = FrameGrid(frames=frames)
        elif (bound := thresholds.by_name[str(rule.threshold)]).atol > 0:
            found[pattern] = Grid(step=bound.atol, relative=bound.rtol)
    return found


def _hasher(
    where: str, tag: str, entry: object, comparisons: Mapping[str, TypeComparison], t: Thresholds
) -> TypeHasher:
    if not isinstance(entry, Mapping) or set(entry) - _ENTRY_KEYS:
        raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} {where}: a mapping of {sorted(_ENTRY_KEYS)}")
    canonical = entry.get("canonical", "exact")
    if canonical == "exact":
        return TypeHasher()
    if canonical != "quantised":
        raise IdentityPolicyError(
            f"{IDENTITY_POLICIES_FORMAT} {where}: canonical is 'exact' or 'quantised', got {canonical!r}"
        )
    comparison = comparisons.get(tag)
    if comparison is None or not any(r.kind == "close" for _, r in comparison.fields):
        raise IdentityPolicyError(
            f"{IDENTITY_POLICIES_FORMAT} {where}: {tag} has no close field in the comparison table"
        )
    precision = _precision(tag, comparison, comparisons, t)
    return TypeHasher(canonical="quantised", precision=precision) if precision else TypeHasher()


def _environment(where: str, modes: object) -> dict[str, str]:
    if not isinstance(modes, Mapping) or any(m not in _MODES for m in modes.values()):
        raise IdentityPolicyError(f"{where}: a mapping of backend name or {ANY_BACKEND!r} to {sorted(_MODES)}")
    return {str(b): str(m) for b, m in modes.items()}


def _bodies(policies: Mapping[str, Any]) -> dict[str, dict[str, object]]:
    for name, types in policies.items():
        if not isinstance(types, Mapping):
            raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} policy {name}: a mapping of kernel types")
        if unknown := sorted(str(t) for t in types if t not in TYPE_TAGS and t != ENVIRONMENT):
            raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} policy {name}: unknown kernel types {unknown}")
        if ENVIRONMENT in types:
            _environment(f"{IDENTITY_POLICIES_FORMAT} policy {name} {ENVIRONMENT}", types[ENVIRONMENT])
    return {str(n): dict(t) for n, t in policies.items()}


def _table(text: str) -> dict[str, dict[str, object]]:
    raw: dict[str, Any] = load_yaml(text, "identity policies")
    policies = raw.get("policies")
    if (
        raw.get("format") != IDENTITY_POLICIES_FORMAT
        or not isinstance(policies, dict)
        or set(raw) != {"format", "policies"}
    ):
        raise IdentityPolicyError(
            f"identity policies are a mapping of format {IDENTITY_POLICIES_FORMAT!r} and 'policies'"
        )
    return _bodies(policies)


def parse_policies(
    text: str, comparisons: Mapping[str, TypeComparison], thresholds: Thresholds, names: list[str] | None = None
) -> Mapping[str, IdentityPolicy]:
    """Return the policies `names` (default all) of an `identity-policies@2.0` document, `quantised` types resolved.

    The whole document's shape is checked; only the policies asked for are built.

    Raises:
        IdentityPolicyError: the document is not of that format and form, names a type that is not a kernel type, asks
            for a policy it lacks, or a `quantised` type has no close field.
        ConfigError: the text is not a YAML mapping.
    """
    table = _table(text)
    if missing := sorted(set(names or ()) - set(table)):
        raise IdentityPolicyError(f"no packaged identity policy {missing}; known: {sorted(table)}")
    return _built(table, names if names is not None else list(table), comparisons, thresholds)


def _built(
    table: Mapping[str, Mapping[str, object]],
    names: list[str],
    comparisons: Mapping[str, TypeComparison],
    thresholds: Thresholds,
) -> dict[str, IdentityPolicy]:
    found = {}
    for name in names:
        body = dict(table[name])
        modes = body.pop(ENVIRONMENT, None)
        found[name] = IdentityPolicy(
            name=name,
            types={tag: _hasher(f"{name}.{tag}", tag, e, comparisons, thresholds) for tag, e in body.items()},
            **({} if modes is None else {ENVIRONMENT: modes}),
        )
    return found


@functools.cache
def _packaged_text() -> str:
    return resources.files("senselab_core.runtime").joinpath("data", "identity_policies.yaml").read_text("utf-8")


@functools.cache
def _packaged(name: str, thresholds: Thresholds) -> IdentityPolicy:
    return parse_policies(_packaged_text(), COMPARISONS, thresholds, [name])[name]


@functools.cache
def _packaged_names() -> tuple[str, ...]:
    return tuple(sorted(_table(_packaged_text())))


def packaged_policies(thresholds: Thresholds | None = None) -> Mapping[str, IdentityPolicy]:
    """Return every packaged policy at `thresholds`, by default the packaged run config's."""
    t = RunConfigFile.load().thresholds if thresholds is None else thresholds
    return {name: _packaged(name, t) for name in _packaged_names()}


def identity_policy_names() -> list[str]:
    """Return the name of every packaged and registered policy, sorted."""
    return sorted({*_packaged_names(), *_USER})


def identity_policy(name: str, thresholds: Thresholds | None = None) -> IdentityPolicy:
    """Return the policy called `name`: a packaged one at `thresholds`, or a registered one.

    Raises:
        IdentityPolicyError: no policy has that name, or the packaged one cannot be built at `thresholds`.
    """
    if name in _packaged_names():
        return _packaged(name, RunConfigFile.load().thresholds if thresholds is None else thresholds)
    found = _USER.get(name)
    if found is None:
        raise IdentityPolicyError(f"no identity policy {name!r}; known: {identity_policy_names()}")
    return found


def register_identity_policy(policy: IdentityPolicy) -> None:
    """Make `policy` available by its name; registering the same policy again is a no-op.

    Raises:
        IdentityPolicyError: the name is a reuse policy's or a packaged policy's, or another policy holds it.
    """
    taken = {p.value for p in ReusePolicy} | set(_packaged_names())
    if policy.name in taken:
        raise IdentityPolicyError(
            f"{policy.name!r} is a reuse policy or a packaged identity policy; choose another name"
        )
    if _USER.setdefault(policy.name, policy) != policy:
        raise IdentityPolicyError(f"an identity policy named {policy.name!r} is already registered, and differs")


def unregister_identity_policy(name: str) -> None:
    """Remove the registered policy `name`; a packaged policy cannot be removed.

    Raises:
        IdentityPolicyError: no registered policy has that name.
    """
    if _USER.pop(name, None) is None:
        raise IdentityPolicyError(f"no registered identity policy {name!r}")


def config_policy(config: RunConfigFile) -> IdentityPolicy:
    """Return the policy a run config's `identity` section chooses, its `environment` merged over the policy's.

    The name is one of the section's own `policies`, a packaged policy or a registered one; the section's policies are
    built at the config's thresholds.

    Raises:
        IdentityPolicyError: a policy of the section is malformed or has the name of a reuse, packaged or registered
            policy, the chosen name is none of them, or `environment` maps a backend to no environment mode.
    """
    own = _bodies(config.identity.policies)
    if taken := sorted(set(own) & ({p.value for p in ReusePolicy} | set(identity_policy_names()))):
        raise IdentityPolicyError(f"identity policies {taken} are reuse, packaged or registered names; choose others")
    name = config.identity.policy
    chosen = (
        identity_policy(name, config.thresholds)
        if name not in own
        else _built(own, [name], COMPARISONS, config.thresholds)[name]
    )
    if not config.identity.environment:
        return chosen
    modes = _environment(f"identity {ENVIRONMENT}", config.identity.environment)
    return chosen.model_copy(update={ENVIRONMENT: {**chosen.environment, **modes}})
