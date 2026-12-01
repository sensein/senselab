"""Identity policies: the packaged `bytes` and `close`, user registration, and what `close` derives from."""

from collections.abc import Iterator
from pathlib import Path

import numpy
import pytest
from senselab_core.kernel.identity import EXACT, Grid, IdentityPolicy, ReusePolicy, TypeHasher, content_identity
from senselab_core.kernel.signals import Audio, Recording
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import identity_policies
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile
from senselab_core.runtime.config import ConfigError, load_yaml
from senselab_core.runtime.identity_policies import (
    IdentityPolicyError,
    identity_policy,
    identity_policy_names,
    packaged_policies,
    parse_policies,
    register_identity_policy,
    unregister_identity_policy,
)

pytestmark = pytest.mark.logic

THRESHOLDS = RunConfigFile.load().thresholds


def _audio(samples: numpy.ndarray, clock: str | None = None) -> Audio:
    held = Audio.from_array(samples.astype(numpy.float32), 8000)
    if clock is None:
        return held
    return Audio(groups=held.groups, anchor=TimeAnchor(clock_id=clock, absolute_start_ns=None))


def _centres(n: int = 64) -> numpy.ndarray:
    atol = THRESHOLDS.by_name["samples"].atol
    return (numpy.arange(1, n + 1) + 0.5) * atol


@pytest.fixture
def user_policies() -> Iterator[list[str]]:
    """The names a test registered, unregistered afterwards."""
    names: list[str] = []
    yield names
    for name in names:
        unregister_identity_policy(name)


def _register(names: list[str], policy: IdentityPolicy) -> None:
    register_identity_policy(policy)
    names.append(policy.name)


def test_bind_input_identity_is_the_kernel_rule() -> None:
    """`bind_input` names an input by `content_identity`, for a recording and a text."""
    for kind, value in [("Audio", _audio(_centres())), ("Text", "hello")]:
        identity, held, _ = bind_input("x", kind, value)
        assert identity == content_identity(held)


def test_packaged_policy_names_are_not_reuse_policies() -> None:
    """Identity policies and reuse policies are different choices and share no name."""
    assert set(packaged_policies(THRESHOLDS)) == {"bytes", "close"}
    assert not set(identity_policy_names()) & {p.value for p in ReusePolicy}


def test_bytes_hashes_every_type_exact() -> None:
    """`bytes` quantises no type."""
    assert all(
        h.canonical == "exact" and not h.precision for h in packaged_policies(THRESHOLDS)["bytes"].types.values()
    )


def test_close_takes_each_precision_from_the_comparison_of_its_type() -> None:
    """Each `close` field of a type's comparison is a precision of its `close` hasher: step `atol`, relative `rtol`."""
    close = packaged_policies(THRESHOLDS)["close"]
    for tag, comparison in COMPARISONS.items():
        wanted = {p: r.threshold for p, r in comparison.fields if r.kind == "close"}
        hasher = close.hasher(tag)
        if not wanted:
            assert hasher.canonical == "exact"
            continue
        assert hasher.canonical == "quantised", tag
        assert set(hasher.precision) == set(wanted), tag
        for pattern, name in wanted.items():
            bound = THRESHOLDS.by_name[str(name)]
            assert hasher.precision[pattern] == Grid(step=bound.atol, relative=bound.rtol), (tag, pattern)


def test_close_agrees_with_the_comparison_on_every_path_it_names() -> None:
    """On a concrete path of each `close` pattern the comparison's rule is `close` and the hasher has that grid."""
    close = packaged_policies(THRESHOLDS)["close"]
    for tag, comparison in COMPARISONS.items():
        for pattern, rule in comparison.fields:
            if rule.kind != "close":
                continue
            path = pattern.replace("*", "x")
            assert comparison.rule(path) == rule, (tag, pattern)
            bound = THRESHOLDS.by_name[str(rule.threshold)]
            assert close.hasher(tag).grid(path) == Grid(step=bound.atol, relative=bound.rtol), (tag, pattern)


def test_close_audio_identity_ignores_bytes_identity_field() -> None:
    """Audio within the sample tolerance shares an identity under `close` though its bytes differ; not under `bytes`."""
    policies = packaged_policies(THRESHOLDS)
    samples = _centres()
    nudged = samples + THRESHOLDS.by_name["samples"].atol / 1000
    a, b = _audio(samples), _audio(nudged)
    assert a.identity != b.identity
    assert content_identity(a, policies["close"].hasher("audio@3")) == content_identity(
        b, policies["close"].hasher("audio@3")
    )
    assert content_identity(a, policies["bytes"].hasher("audio@3")) != content_identity(
        b, policies["bytes"].hasher("audio@3")
    )


def test_a_recording_is_its_samples_not_its_place() -> None:
    """Equal samples on two clocks have one identity under every packaged policy."""
    samples = _centres()
    for policy in packaged_policies(THRESHOLDS).values():
        for tag, kind in (("audio@3", _audio), ("recording@3", _audio)):
            hasher = policy.hasher(tag)
            assert content_identity(kind(samples, "clock-a"), hasher) == content_identity(
                kind(samples, "clock-b"), hasher
            )


def test_a_type_without_an_entry_is_exact() -> None:
    """`absent@1` has no `close` field, so `close` hashes it as `bytes` does."""
    assert packaged_policies(THRESHOLDS)["close"].hasher("absent@1") == EXACT


def test_a_user_policy_registers_and_resolves(user_policies: list[str]) -> None:
    """A registered policy, user types included, is found by name; the same policy registers again."""
    mine = IdentityPolicy(name="mine", types={"my-type@1": TypeHasher()})
    _register(user_policies, mine)
    register_identity_policy(mine)
    assert identity_policy("mine") == mine
    assert "mine" in identity_policy_names()


@pytest.mark.parametrize("name", ["exact", "equivalent", "tolerant", "bytes", "close"])
def test_a_policy_cannot_take_a_name_in_use(name: str, user_policies: list[str]) -> None:
    """A reuse-policy name or a packaged policy's name is refused."""
    with pytest.raises(IdentityPolicyError, match=name):
        _register(user_policies, IdentityPolicy(name=name, types={"x@1": TypeHasher()}))
    assert not user_policies


def test_a_different_policy_cannot_replace_a_registered_one(user_policies: list[str]) -> None:
    """Two different policies under one name are refused: a name is one meaning."""
    _register(user_policies, IdentityPolicy(name="mine", types={}))
    with pytest.raises(IdentityPolicyError, match="mine"):
        register_identity_policy(IdentityPolicy(name="mine", types={"x@1": TypeHasher()}))


def test_an_unknown_policy_names_the_known_ones() -> None:
    """The error lists what is registered."""
    with pytest.raises(IdentityPolicyError, match="bytes"):
        identity_policy("nope")


def test_a_registered_policy_can_be_removed_and_a_packaged_one_cannot() -> None:
    """Unregistering frees the name; a packaged policy is not registered, so it is not removable."""
    register_identity_policy(IdentityPolicy(name="gone", types={}))
    unregister_identity_policy("gone")
    assert "gone" not in identity_policy_names()
    with pytest.raises(IdentityPolicyError, match="bytes"):
        unregister_identity_policy("bytes")


def _table(body: str) -> str:
    return f"format: identity-policies@1.0\npolicies:\n{body}"


@pytest.mark.parametrize(
    "text",
    [
        "format: identity-policies@2.0\npolicies: {}\n",
        _table("  close:\n    text@1: {canonical: close}\n"),
        _table("  close:\n    audio@3: {canonical: fuzzy}\n"),
        _table("  close:\n    audio@3: {ignore: identity}\n"),
        _table("  close:\n    audio@3: {extra: 1}\n"),
    ],
)
def test_a_malformed_table_is_refused(text: str) -> None:
    """A `close` type needs a `close` field, and every shape is checked."""
    with pytest.raises((IdentityPolicyError, ConfigError)):
        parse_policies(text, COMPARISONS, THRESHOLDS)


def test_the_packaged_table_is_the_one_loaded() -> None:
    """`packaged_policies` is `parse_policies` over the packaged file."""
    path = Path(identity_policies.__file__).parent / "data" / "identity_policies.yaml"
    assert parse_policies(path.read_text("utf-8"), COMPARISONS, THRESHOLDS) == packaged_policies(THRESHOLDS)
    assert load_yaml(path, "identity policies")["format"] == "identity-policies@1.0"


def test_a_recording_type_is_a_recording() -> None:
    """The recording and audio types are listed together, as they share an identity rule."""
    close = packaged_policies(THRESHOLDS)["close"]
    assert close.hasher("recording@3").ignore == close.hasher("audio@3").ignore
    assert issubclass(Audio, Recording)
