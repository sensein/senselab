"""Identity policies: the packaged `bytes` and `close`, and the registry of user policies.

`runtime/data/identity_policies.yaml` (`identity-policies@1.0`) lists, per policy and kernel type, whether the type's
hasher is `exact` or `quantised`; a run config's `identity` section chooses one and may define more
(`config_policy`). A `quantised` type takes its precision from that type's `close` fields in
`runtime/data/comparison.yaml` at the run config's thresholds: a field's `atol` is the grid's `step` and its `rtol`
the grid's `relative`; a field whose `atol` is 0 is kept exact. A policy is built when it is asked for, so one that
cannot be built blocks no other. `register_identity_policy` adds a user's policy, user types included.
"""

import functools
from collections.abc import Mapping
from importlib import resources
from typing import Any

from senselab_core.kernel.formats import IDENTITY_POLICIES_FORMAT
from senselab_core.kernel.identity import Grid, IdentityPolicy, ReusePolicy, TypeHasher
from senselab_core.kernel.wire import WIRE_FORMATS
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile, Thresholds, TypeComparison
from senselab_core.runtime.config import load_yaml

_ENTRY_KEYS = frozenset({"canonical"})
_KERNEL_TYPES = frozenset(t.split(".", 1)[0] for t in WIRE_FORMATS)
_USER: dict[str, IdentityPolicy] = {}


class IdentityPolicyError(ValueError):
    """An identity policy table that is malformed, or a policy that cannot be registered or found."""


def _precision(comparison: TypeComparison, thresholds: Thresholds) -> dict[str, Grid]:
    rules = [(p, thresholds.by_name[str(r.threshold)]) for p, r in comparison.fields if r.kind == "close"]
    return {p: Grid(step=bound.atol, relative=bound.rtol) for p, bound in rules if bound.atol > 0}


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
    precision = _precision(comparison, t)
    return TypeHasher(canonical="quantised", precision=precision) if precision else TypeHasher()


def _bodies(policies: Mapping[str, Any]) -> dict[str, dict[str, object]]:
    for name, types in policies.items():
        if not isinstance(types, Mapping):
            raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} policy {name}: a mapping of kernel types")
        if unknown := sorted(str(t) for t in types if t not in _KERNEL_TYPES):
            raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} policy {name}: unknown kernel types {unknown}")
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
    """Return the policies `names` (default all) of an `identity-policies@1.0` document, `quantised` types resolved.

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
    return {
        name: IdentityPolicy(
            name=name,
            types={tag: _hasher(f"{name}.{tag}", tag, e, comparisons, thresholds) for tag, e in table[name].items()},
        )
        for name in names
    }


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
    """Return the policy a run config's `identity` section chooses.

    The name is one of the section's own `policies`, a packaged policy or a registered one; the section's policies are
    built at the config's thresholds.

    Raises:
        IdentityPolicyError: a policy of the section is malformed or has the name of a reuse, packaged or registered
            policy, or the chosen name is none of them.
    """
    own = _bodies(config.identity.policies)
    if taken := sorted(set(own) & ({p.value for p in ReusePolicy} | set(identity_policy_names()))):
        raise IdentityPolicyError(f"identity policies {taken} are reuse, packaged or registered names; choose others")
    name = config.identity.policy
    if name not in own:
        return identity_policy(name, config.thresholds)
    return _built(own, [name], COMPARISONS, config.thresholds)[name]
