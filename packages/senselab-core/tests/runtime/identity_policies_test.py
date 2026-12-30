"""Identity policies: the packaged `bytes` and `close`, user registration, and what `close` derives from."""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy
import pytest
from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.identity import EXACT, FrameGrid, Grid, IdentityPolicy, ReusePolicy, TypeHasher
from senselab_core.kernel.results import Embedding, Metric, TextSpans
from senselab_core.kernel.signals import Audio, ChannelInfo, Recording, RegularGroup
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import identity_policies
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.compare import COMPARISONS, Rule, RunConfigFile, Threshold, Thresholds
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
FRAME_STEP_NS = 20_000_000  # invariant: any positive model step; one Whisper frame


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
    names.append(policy.name)
    register_identity_policy(policy)


def test_bind_input_identity_is_the_kernel_rule() -> None:
    """`bind_input` names an input by `input_identity`, for a recording and a text."""
    for kind, value in [("Audio", _audio(_centres())), ("Text", "hello")]:
        identity, held, _ = bind_input("x", kind, value)
        assert identity == input_identity(held)


def test_packaged_policy_names_are_not_reuse_policies() -> None:
    """Identity policies and reuse policies are different choices and share no name."""
    assert set(packaged_policies(THRESHOLDS)) == {"bytes", "close"}
    assert not set(identity_policy_names()) & {p.value for p in ReusePolicy}


def test_bytes_hashes_every_type_exact() -> None:
    """`bytes` quantises no type."""
    bytes_policy = packaged_policies(THRESHOLDS)["bytes"]
    assert all(bytes_policy.hasher(tag) == EXACT for tag in COMPARISONS)


def _grid_of(rule: Rule) -> Grid | FrameGrid:
    if rule.frames is not None:
        return FrameGrid(frames=rule.frames)
    bound = THRESHOLDS.by_name[str(rule.threshold)]
    return Grid(step=bound.atol, relative=bound.rtol)


EXACT_UNDER_CLOSE = {
    "embedding@1",
    "embedding-groups@2",
    "embedding-rows@1",
    "layer-embeddings@1",
    "trials@1",
    "metric@2",
    "recording@3",
    "regular-recording@1",
    "regular-group@3",
    "reduced-embeddings@1",
}
"""The types `close` hashes exact though their comparison has a tolerance: their values have no known scale."""


def test_close_takes_each_precision_from_the_comparison_of_its_type() -> None:
    """Each `close` field of a type's comparison is a precision of its `close` hasher: step `atol`, relative `rtol`.

    A `frames` field is a `FrameGrid` of its frames. A type of `EXACT_UNDER_CLOSE` is exact.
    """
    close = packaged_policies(THRESHOLDS)["close"]
    for tag, comparison in COMPARISONS.items():
        wanted = {p: r for p, r in comparison.fields if r.kind == "close"}
        hasher = close.hasher(tag)
        if not wanted or tag in EXACT_UNDER_CLOSE:
            assert hasher.canonical == "exact"
            continue
        assert hasher.canonical == "quantised", tag
        assert set(hasher.precision) == set(wanted), tag
        for pattern, rule in wanted.items():
            assert hasher.precision[pattern] == _grid_of(rule), (tag, pattern)


def test_close_agrees_with_the_comparison_on_every_path_it_names() -> None:
    """On a concrete path of each `close` pattern the comparison's rule is `close` and the hasher has that grid."""
    close = packaged_policies(THRESHOLDS)["close"]
    for tag, comparison in COMPARISONS.items():
        for pattern, rule in comparison.fields:
            if rule.kind != "close" or tag in EXACT_UNDER_CLOSE:
                continue
            path = pattern.replace("*", "x")
            assert comparison.rule(path) == rule, (tag, pattern)
            held = _grid_of(rule)
            at = FRAME_STEP_NS if isinstance(held, FrameGrid) else None
            want = held.at(FRAME_STEP_NS) if isinstance(held, FrameGrid) else held
            assert close.hasher(tag).grid(path, at) == want, (tag, pattern)


def test_close_audio_identity_ignores_bytes_identity_field() -> None:
    """Audio within the sample tolerance shares an identity under `close` though its bytes differ; not under `bytes`."""
    policies = packaged_policies(THRESHOLDS)
    samples = _centres()
    a, b = _audio(samples), _audio(samples + THRESHOLDS.by_name["samples"].atol / 1000)
    assert a.identity != b.identity
    close, exact = policies["close"].hasher("audio@5"), policies["bytes"].hasher("audio@5")
    assert input_identity(a, close) == input_identity(b, close)
    assert input_identity(a, exact) != input_identity(b, exact)


def test_a_recording_is_its_samples_not_its_place_under_every_packaged_policy() -> None:
    """Equal samples on two clocks have one identity under `bytes` and `close`, as audio and as a generic recording."""
    samples = _centres()
    channels = (ChannelInfo(name="e", type="ecg", units="mV"),)

    def recording(clock: str) -> Recording:
        group = RegularGroup(channels=channels, sampling_rate=100.0, data=samples.astype(numpy.float32).reshape(1, -1))
        return Recording(groups={"e": group}, anchor=TimeAnchor(clock_id=clock, absolute_start_ns=None))

    for policy in packaged_policies(THRESHOLDS).values():
        audio, generic = policy.hasher("audio@5"), policy.hasher("recording@3")
        assert input_identity(_audio(samples, "a"), audio) == input_identity(_audio(samples, "b"), audio)
        assert input_identity(recording("a"), generic) == input_identity(recording("b"), generic)


def test_signals_and_metrics_below_every_step_keep_their_identities_under_close() -> None:
    """Recordings, groups and metrics whose values are far below audio's step differ under `close`, as in `bytes`."""
    channels = (ChannelInfo(name="m", type="meg", units="T"),)

    def group(scale: float) -> RegularGroup:
        data = (numpy.arange(8, dtype=numpy.float32) * scale).reshape(1, -1)
        return RegularGroup(channels=channels, sampling_rate=100.0, data=data)

    def held(scale: float) -> tuple[object, ...]:
        recording = Recording(groups={"m": group(scale)}, anchor=TimeAnchor(clock_id="a", absolute_start_ns=None))
        return recording, group(scale), Metric(name="m", value=scale, unit="T", items=1)

    for policy in packaged_policies(THRESHOLDS).values():
        for one, other in zip(held(1e-13), held(2e-13), strict=True):
            assert content_identity(one, policy) != content_identity(other, policy), type(one)


def test_a_type_without_an_entry_is_exact() -> None:
    """`absent@1` has no `close` field, so `close` hashes it as `bytes` does."""
    assert packaged_policies(THRESHOLDS)["close"].hasher("absent@1") == EXACT


def test_a_zero_atol_keeps_the_field_exact_and_blocks_no_policy() -> None:
    """A threshold with `atol` 0 is an exact field, and `bytes` and `close` still build."""
    zero = Thresholds(by_name={**THRESHOLDS.by_name, "score": Threshold(rtol=1e-6, atol=0.0)})
    close = identity_policy("close", zero)
    assert close.hasher("text-spans@1") == EXACT
    assert close.hasher("annotation@1").grid("span.start_ns") is not None
    assert identity_policy("bytes", zero).hasher("audio@5") == EXACT


def test_a_policy_table_sets_environment_modes() -> None:
    """A policy's `environment` maps backends, or `*`, to their mode; a policy without one is `context` throughout."""
    text = _table("  keyed:\n    environment: {'*': keyed, b: context}\n  bytes: {}\n")
    built = parse_policies(text, COMPARISONS, THRESHOLDS)
    assert (built["keyed"].environment_mode("a"), built["keyed"].environment_mode("b")) == ("keyed", "context")
    assert built["keyed"].types == {} and built["bytes"].environment_mode("a") == "context"


def test_a_policy_that_cannot_be_built_blocks_no_other() -> None:
    """Only the policy asked for is built: a broken `close` leaves `bytes` available."""
    text = "format: identity-policies@2.0\npolicies:\n  bytes: {}\n  close:\n    text@1: {canonical: quantised}\n"
    assert parse_policies(text, COMPARISONS, THRESHOLDS, ["bytes"])["bytes"].types == {}
    with pytest.raises(IdentityPolicyError, match="text@1"):
        parse_policies(text, COMPARISONS, THRESHOLDS, ["close"])


def test_a_user_policy_registers_and_resolves(user_policies: list[str]) -> None:
    """A registered policy, user types included, is found by name; the same policy registers again."""
    mine = IdentityPolicy(name="mine", types={"my-type@1": TypeHasher()})
    _register(user_policies, mine)
    register_identity_policy(mine)
    assert identity_policy("mine") == mine
    assert "mine" in identity_policy_names()


def test_a_user_policy_cannot_unignore_what_a_type_ignores(user_policies: list[str]) -> None:
    """A user's hasher for `audio@5` still leaves out the identity leaf and the anchor."""
    mine = IdentityPolicy(name="mine", types={"audio@5": TypeHasher()})
    _register(user_policies, mine)
    hasher = identity_policy("mine").hasher("audio@5")
    assert input_identity(_audio(_centres(), "a"), hasher) == input_identity(_audio(_centres(), "b"), hasher)
    with pytest.raises(ValueError, match="ignore"):
        TypeHasher.model_validate({"ignore": []})


@pytest.mark.parametrize("name", ["exact", "equivalent", "tolerant", "bytes", "close"])
def test_a_policy_cannot_take_a_name_in_use(name: str, user_policies: list[str]) -> None:
    """A reuse-policy name or a packaged policy's name is refused."""
    with pytest.raises(IdentityPolicyError, match=name):
        register_identity_policy(IdentityPolicy(name=name, types={"x@1": TypeHasher()}))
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


def test_a_registered_policy_can_be_removed_and_a_packaged_one_cannot(user_policies: list[str]) -> None:
    """Unregistering frees the name; a packaged policy is not registered, so it is not removable."""
    _register(user_policies, IdentityPolicy(name="gone", types={}))
    unregister_identity_policy("gone")
    user_policies.clear()
    assert "gone" not in identity_policy_names()
    with pytest.raises(IdentityPolicyError, match="bytes"):
        unregister_identity_policy("bytes")


def _table(body: str) -> str:
    return f"format: identity-policies@2.0\npolicies:\n{body}"


@pytest.mark.parametrize(
    "text",
    [
        "format: identity-policies@3.0\npolicies: {}\n",
        "format: identity-policies@1.0\npolicies: {}\n",
        _table("  close:\n    text@1: {canonical: quantised}\n"),
        _table("  close:\n    audio@5: {canonical: fuzzy}\n"),
        _table("  close:\n    audio@5: {canonical: close}\n"),
        _table("  close:\n    audio@5: {ignore: [identity]}\n"),
        _table("  close:\n    audio@5: {extra: 1}\n"),
        _table("  close:\n    audio@55: {canonical: quantised}\n"),
        _table("  close: [audio@5]\n"),
        _table("  bytes:\n    audio@55: {}\n"),
        _table("  bytes:\n    environment: {'*': sometimes}\n"),
        _table("  bytes:\n    environment: [keyed]\n"),
    ],
)
def test_a_malformed_table_is_refused(text: str) -> None:
    """A `quantised` type needs a `close` field, a type must be a kernel type, and every shape is checked."""
    with pytest.raises((IdentityPolicyError, ConfigError)):
        parse_policies(text, COMPARISONS, THRESHOLDS)


def test_the_packaged_table_is_the_one_loaded() -> None:
    """`packaged_policies` is `parse_policies` over the packaged file."""
    path = Path(identity_policies.__file__).parent / "data" / "identity_policies.yaml"
    assert parse_policies(path.read_text("utf-8"), COMPARISONS, THRESHOLDS) == packaged_policies(THRESHOLDS)
    assert load_yaml(path, "identity policies")["format"] == "identity-policies@2.0"


GOLDEN_VALUES: dict[str, Callable[[], object]] = {
    "audio": lambda: Audio.from_array((numpy.arange(64, dtype=numpy.float32) - 32) / 64, 8000),
    "embedding": lambda: Embedding(vector=numpy.array([0.125, -2.5, 3.0]), space="golden"),
    "audio-between-steps": lambda: Audio.from_array(
        numpy.array([0.12345612, 0.12345687, -0.00000031, -0.00000077, 0.5000004, 0.5000008], numpy.float32), 8000
    ),
    "embedding-between-steps": lambda: Embedding(vector=numpy.array([0.17, -2.56, 3.08]), space="golden"),
    "metric-above-seam": lambda: Metric(
        name="m", value=0.731256, unit="u", items=3, numerator=2.193768, denominator=3.0
    ),
    "text-spans-above-seam": lambda: TextSpans(
        text="content:" + "0" * 64,
        length=4,
        start=numpy.array([0]),
        end=numpy.array([4]),
        label=numpy.array(["l"]),
        score=numpy.array([3.731256]),
    ),
}
"""Fixed values: on bucket points, between them on both sides of half a step, and in the relative (logarithmic) region
(a `text-spans@1` score above the seam `step / relative` of its `close` grid)."""

GOLDEN = {
    ("bytes", "audio"): "content:e64c575dbaf9641efc4d8ca297327a1bb3e2929c263727e9ff3f391f97bca59e",
    ("bytes", "embedding"): "content:026c392620fa588911fb14b98f216497c290acf465974c14fecb303c20a9be6f",
    ("close", "audio"): "content:20f7f59dd5fa6bdfcde67317ed17dca67c6aaf08e7a35f98694cce90218d0c81",
    ("close", "embedding"): "content:026c392620fa588911fb14b98f216497c290acf465974c14fecb303c20a9be6f",
    ("bytes", "audio-between-steps"): "content:35607a97848ed6c777b413927f31ad3bb9646ea08fc7109d26678f6e1914c869",
    ("close", "audio-between-steps"): "content:887ce5a5c9eb857697c9d6271af545392a3a0fb3d72f935fcb90faa6f53de8b3",
    ("bytes", "embedding-between-steps"): "content:7b8d6f4cc94a5f5b534e34068819c429edde794804ba656e7328faba020c10b4",
    ("close", "embedding-between-steps"): "content:7b8d6f4cc94a5f5b534e34068819c429edde794804ba656e7328faba020c10b4",
    ("bytes", "metric-above-seam"): "content:f40c8a36eac49be392fc4f02c710aa420cf5f143e238fa6b88d829cd407ce6c0",
    ("close", "metric-above-seam"): "content:f40c8a36eac49be392fc4f02c710aa420cf5f143e238fa6b88d829cd407ce6c0",
    ("bytes", "text-spans-above-seam"): "content:de685fcecc8cba3c260a38b835347174095ef7b4b84498b8508c871137b5c395",
    ("close", "text-spans-above-seam"): "content:a5d54e2cdaa2b73485306f1c91c0ffb0e8ea90c3c6716d757f30dfdb50644c00",
}
"""The content identity of a fixed value per packaged policy. Stored port identities are read without a form version,
so a change here goes with a bump of the store identity (`portable.IDENTITY`)."""


@pytest.mark.parametrize(("policy", "value"), sorted(GOLDEN))
def test_canonical_form_and_packaged_hashers_are_pinned(policy: str, value: str) -> None:
    """Each fixed value keeps its identity under each packaged policy."""
    assert content_identity(GOLDEN_VALUES[value](), identity_policy(policy)).identity == GOLDEN[(policy, value)]


def test_a_run_configs_frames_set_the_close_grid_and_zero_keeps_times_exact() -> None:
    """`thresholds.<type>.frames` is the `FrameGrid` of the type's frame fields; 0 leaves them exact."""
    for frames in (0, 2):
        thresholds = RunConfigFile.load({"thresholds": {"transcript@3": {"frames": frames}}}).thresholds
        hasher = identity_policies.identity_policy("close", thresholds).hasher("transcript@3")
        held = {p: g for p, g in hasher.precision.items() if isinstance(g, FrameGrid)}
        assert held == ({} if frames == 0 else {p: FrameGrid(frames=frames) for p in held}) and (frames == 0 or held)
