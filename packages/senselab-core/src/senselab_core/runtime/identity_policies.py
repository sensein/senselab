"""Identity policies: the packaged `bytes` and `close`, and the registry of user policies.

`runtime/data/identity_policies.yaml` (`identity-policies@1.0`) lists, per policy and kernel type, what a type's
hasher ignores and whether it is `exact` or `close`. A `close` type takes its precision from that type's `close`
fields in `runtime/data/comparison.yaml` at the run config's thresholds: each field's `atol` is the grid's `step` and
its `rtol` the grid's `relative`. `register_identity_policy` adds a user's policy, user types included.
"""

import functools
from collections.abc import Mapping
from importlib import resources
from typing import Any

from senselab_core.kernel.formats import IDENTITY_POLICIES_FORMAT
from senselab_core.kernel.identity import Grid, IdentityPolicy, ReusePolicy, TypeHasher
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile, Thresholds, TypeComparison
from senselab_core.runtime.config import load_yaml

DEFAULT_IDENTITY_POLICY = "bytes"
"""The packaged policy a call uses when none is chosen."""

_ENTRY_KEYS = frozenset({"canonical", "ignore"})
_USER: dict[str, IdentityPolicy] = {}


class IdentityPolicyError(ValueError):
    """An identity policy table that is malformed, or a policy that cannot be registered or found."""


def _grids(tag: str, comparison: TypeComparison | None, thresholds: Thresholds) -> dict[str, Grid]:
    rules = [] if comparison is None else [(p, r.threshold) for p, r in comparison.fields if r.kind == "close"]
    try:
        return {
            p: Grid(step=thresholds.by_name[str(n)].atol, relative=thresholds.by_name[str(n)].rtol) for p, n in rules
        }
    except ValueError as err:
        raise IdentityPolicyError(f"{tag}: a close field's threshold is not a usable precision: {err}") from err


def _hasher(
    where: str, tag: str, entry: object, comparisons: Mapping[str, TypeComparison], t: Thresholds
) -> TypeHasher:
    if not isinstance(entry, Mapping) or set(entry) - _ENTRY_KEYS:
        raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} {where}: a mapping of {sorted(_ENTRY_KEYS)}")
    ignore, canonical = entry.get("ignore", []), entry.get("canonical", "exact")
    if not isinstance(ignore, list) or not all(isinstance(p, str) for p in ignore):
        raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} {where}: ignore is a list of field patterns")
    if canonical == "exact":
        return TypeHasher(ignore=tuple(ignore))
    if canonical != "close":
        raise IdentityPolicyError(
            f"{IDENTITY_POLICIES_FORMAT} {where}: canonical is 'exact' or 'close', got {canonical!r}"
        )
    precision = _grids(tag, comparisons.get(tag), t)
    if not precision:
        raise IdentityPolicyError(
            f"{IDENTITY_POLICIES_FORMAT} {where}: {tag} has no close field in the comparison table"
        )
    return TypeHasher(canonical="quantised", precision=precision, ignore=tuple(ignore))


def parse_policies(
    text: str, comparisons: Mapping[str, TypeComparison], thresholds: Thresholds
) -> Mapping[str, IdentityPolicy]:
    """Return the policies an `identity-policies@1.0` document declares, by name, `close` types resolved.

    Raises:
        IdentityPolicyError: the document is not of that format and form, or a `close` type has no close field.
        ConfigError: the text is not a YAML mapping.
    """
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
    out = {}
    for name, types in policies.items():
        if not isinstance(types, dict):
            raise IdentityPolicyError(f"{IDENTITY_POLICIES_FORMAT} policy {name}: a mapping of kernel types")
        hashers = {str(t): _hasher(f"{name}.{t}", str(t), e, comparisons, thresholds) for t, e in types.items()}
        out[str(name)] = IdentityPolicy(name=str(name), types=hashers)
    return out


@functools.cache
def _packaged(thresholds: Thresholds) -> Mapping[str, IdentityPolicy]:
    text = resources.files("senselab_core.runtime").joinpath("data", "identity_policies.yaml").read_text("utf-8")
    return parse_policies(text, COMPARISONS, thresholds)


def packaged_policies(thresholds: Thresholds | None = None) -> Mapping[str, IdentityPolicy]:
    """Return the packaged policies at `thresholds`, by default the packaged run config's."""
    return _packaged(RunConfigFile.load().thresholds if thresholds is None else thresholds)


def identity_policy_names() -> list[str]:
    """Return the name of every packaged and registered policy, sorted."""
    return sorted({*packaged_policies(), *_USER})


def identity_policy(name: str, thresholds: Thresholds | None = None) -> IdentityPolicy:
    """Return the policy called `name`: a packaged one at `thresholds`, or a registered one.

    Raises:
        IdentityPolicyError: no policy has that name; the message lists those that do.
    """
    found = packaged_policies(thresholds).get(name) or _USER.get(name)
    if found is None:
        raise IdentityPolicyError(f"no identity policy {name!r}; known: {identity_policy_names()}")
    return found


def register_identity_policy(policy: IdentityPolicy) -> None:
    """Make `policy` available by its name; registering the same policy again is a no-op.

    Raises:
        IdentityPolicyError: the name is a reuse policy's or a packaged policy's, or another policy holds it.
    """
    taken = {p.value for p in ReusePolicy} | set(packaged_policies())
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
