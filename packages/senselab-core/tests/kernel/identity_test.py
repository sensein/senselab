"""Identity v2: model references, logical keys, execution context and reuse policy (ADR-002, P-38)."""

import copy
import math
import pickle
import shutil
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy
import pytest
import soundfile
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab_core.kernel import identity
from senselab_core.kernel._base import Frozen, value_digest
from senselab_core.kernel.identity import (
    DEFAULT_REUSE_POLICY,
    EXACT,
    NAN_BUCKET,
    NEGATIVE_INFINITY_BUCKET,
    POSITIVE_INFINITY_BUCKET,
    ExecutionContext,
    Grid,
    IdentityPolicy,
    LogicalKey,
    ModelIdentity,
    ModelRef,
    ResolvedModel,
    ReusePolicy,
    TypeHasher,
    UnpinnedModel,
    acceptable,
    bucket,
    buckets,
    content_identity,
    member_key,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.signals import Audio, PlainText, Recording
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_io import open_audio
from senselab_worker.digest import identity_digest

COMMIT = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
CONTENT = "content:" + SHA256
OUTPUT = "output:" + SHA256
PROFILE = "profile:" + SHA256
MODEL = ModelIdentity(id="org/name", identity=COMMIT)

BASE: dict[str, object] = {
    "task": "t",
    "task_version": "1",
    "backend": "b",
    "backend_version": "1",
    "model": None,
    "params": {"x": 1},
    "backend_params": {},
    "inputs": {},
}


def _key(**overrides: object) -> LogicalKey:
    return LogicalKey.model_validate({**BASE, **overrides})


def _ctx(**overrides: object) -> ExecutionContext:
    fields: dict[str, object] = {
        "env_lock": "a" * 64,
        "platform": "linux-x86_64",
        "wheel_set": "b" * 64,
        "numerics": {"device": "cpu", "arch": "x86_64", "precision": "fp32"},
        "decoder": "soundfile-0.12.1",
        "driver": {},
        "host": "node1",
        "protocol": "worker-c0ffee/wire-1",
        "model_source": "hf",
        "env_license": None,
    }
    fields.update(overrides)
    return ExecutionContext.model_validate(fields)


# Logical key


@pytest.mark.contract
def test_key_ignores_param_order_and_unicode_form() -> None:
    """Params are canonical JSON: member order and Unicode normal form do not change the digest."""
    a = _key(params={"x": 1, "y": "é"})
    b = _key(params={"y": unicodedata.normalize("NFD", "é"), "x": 1})
    assert a.digest() == b.digest()


@pytest.mark.contract
@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "t2"),
        ("task_version", "2"),
        ("backend", "b2"),
        ("backend_version", "2"),
        ("model", MODEL),
        ("params", {"x": 2}),
        ("inputs", {"a": CONTENT}),
        ("profile_slices", {"p": PROFILE}),
        ("batch_formation", "bucket-1s"),
        ("chunk_grid", "30s"),
        ("schema_version", 2),
    ],
)
def test_key_changes_with_each_identity_field(field: str, value: object) -> None:
    """Every identity field reaches the digest."""
    assert _key(**{field: value}).digest() != _key().digest()


@pytest.mark.contract
def test_context_is_not_in_key() -> None:
    """The key holds the ADR-002 logical fields and nothing from the execution context."""
    assert set(LogicalKey.model_fields) == {
        "schema_version",
        "task",
        "task_version",
        "backend",
        "backend_version",
        "model",
        "params",
        "backend_params",
        "inputs",
        "profile_slices",
        "batch_formation",
        "chunk_grid",
        "service",
    }
    assert not set(LogicalKey.model_fields) & set(ExecutionContext.model_fields)


@pytest.mark.contract
def test_digest_is_the_tagged_digest_of_the_fields() -> None:
    """The digest is reproducible from the fields alone, by any implementation of JCS and sha256."""
    k = _key(model=MODEL, params={"beam": 5, "lang": "en", "t": [0.5, None]}, inputs={"audio": CONTENT})
    expected = {
        "schema_version": 1,
        "task": "t",
        "task_version": "1",
        "backend": "b",
        "backend_version": "1",
        "model": {"id": "org/name", "identity": COMMIT},
        "params": {"beam": 5, "lang": "en", "t": [0.5, None]},
        "backend_params": {},
        "inputs": {"audio": CONTENT},
        "profile_slices": {},
        "batch_formation": None,
        "chunk_grid": None,
        "service": None,
    }
    assert k.model_dump() == expected
    assert k.digest() == identity_digest("logical-key@7", expected)
    assert len(k.digest()) == 64


@pytest.mark.logic
@pytest.mark.parametrize(
    "params",
    [
        {"x": math.nan},
        {"x": math.inf},
        {"x": 2**53},
        {"x": object()},
        {"x": b"bytes"},
        {"x": {1: "int key"}},
        {"x": numpy.zeros(2)},
        {"é": 1, unicodedata.normalize("NFD", "é"): 2},
    ],
)
def test_key_refuses_params_that_are_not_canonical_json(params: dict[str, object]) -> None:
    """A non-JSON param fails at construction, not later at digest time."""
    with pytest.raises(ValidationError):
        _key(params=params)


@pytest.mark.logic
def test_key_is_deeply_immutable_and_pickles() -> None:
    """Fields, nested params and mappings cannot change; the key pickles with the same digest."""
    k = _key(params={"opts": {"n": [1, 2]}}, inputs={"a": CONTENT})
    with pytest.raises(ValidationError):
        k.task = "u"  # type: ignore[misc]
    with pytest.raises(TypeError):
        k.params["opts"]["n"] = 3
    with pytest.raises(TypeError):
        k.inputs["b"] = CONTENT  # type: ignore[index]
    assert isinstance(k.params["opts"]["n"], tuple)
    back = pickle.loads(pickle.dumps(k))
    assert back == k and back.digest() == k.digest()
    assert LogicalKey.model_validate_json(k.model_dump_json()).digest() == k.digest()
    assert copy.deepcopy(k).digest() == k.digest() and copy.copy(k).digest() == k.digest()


@pytest.mark.logic
def test_model_copy_revalidates_and_redigests() -> None:
    """A copy with an update is a new key: validated, and digested over its own fields."""
    k = _key()
    assert k.model_copy(update={"task": "u"}).digest() == _key(task="u").digest()
    with pytest.raises(ValidationError):
        k.model_copy(update={"model": "main"})


@pytest.mark.logic
@pytest.mark.parametrize(
    "bad",
    [
        {"model": "main"},
        {"model": COMMIT},
        {"model": {"id": "org/name", "identity": "main"}},
        {"model": {"id": None, "identity": COMMIT}},
        {"model": {"source": "hf", "id": "org/name", "identity": COMMIT}},
        {"inputs": {"a": "/home/user/a.wav"}},
        {"inputs": {"a": "f" * 64}},
        {"inputs": {"a": "content:" + "F" * 64}},
        {"inputs": {"a": "content:" + "f" * 63}},
        {"inputs": {"a": PROFILE}},
        {"profile_slices": {"p": "f" * 64}},
        {"profile_slices": {"p": CONTENT}},
    ],
)
def test_key_refuses_untyped_identities(bad: dict[str, object]) -> None:
    """A ref as the model, and a path or bare hex as an input, are refused; every identity field is typed."""
    with pytest.raises(ValidationError):
        LogicalKey(**{**BASE, **bad})


@pytest.mark.logic
@pytest.mark.parametrize("identity_", [CONTENT, OUTPUT])
def test_key_accepts_content_and_output_inputs(identity_: str) -> None:
    """An input is named by source content or by an upstream output."""
    assert _key(inputs={"a": identity_}).inputs["a"] == identity_


@pytest.mark.logic
def test_key_identity_requires_pinned_model() -> None:
    """Only a pinned model has a key identity; an unpinned one raises `UnpinnedModel`, a `ValueError`."""
    pinned = ResolvedModel(ref=ModelRef.parse("org/name@main"), identity=COMMIT)
    assert pinned.key_identity() == MODEL
    unpinned = ResolvedModel(
        ref=ModelRef.parse("url:https://x.org/m"), identity="https://x.org/m", unresolved_reason="no ETag"
    )
    with pytest.raises(UnpinnedModel):
        unpinned.key_identity()
    assert issubclass(UnpinnedModel, ValueError)


@pytest.mark.logic
def test_model_identity_applies_the_pinning_rule() -> None:
    """A model identity built directly is held to the rule `ResolvedModel` applies to a pinned model."""
    assert ModelIdentity(id=None, identity=SHA256).identity == SHA256
    for model_id, ident in [("org/name", "main"), ("org/name", SHA256), (None, COMMIT), (None, "x")]:
        with pytest.raises(ValidationError):
            ModelIdentity(id=model_id, identity=ident)


@pytest.mark.logic
def test_model_identity_names_a_hub_repo_and_never_a_source() -> None:
    """A hub identity carries its repo id; url and local weights carry only their digest, and one key for both."""
    with pytest.raises(ValidationError):
        ModelIdentity.model_validate({"source": "local", "id": None, "identity": SHA256})
    local = ResolvedModel(ref=ModelRef.parse("local:/home/user/m"), identity=SHA256)
    url = ResolvedModel(ref=ModelRef.parse(f"url:https://x.org/m#sha256={SHA256}"), identity=SHA256)
    assert local.key_identity() == url.key_identity() == ModelIdentity(id=None, identity=SHA256)


_PARAM_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.sampled_from([1e20, -1e300, 2.0**53, 2**53, 1e-7])
    | st.text(),
    lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=3), children, max_size=3),
    max_leaves=10,
)


@pytest.mark.logic
@given(params=st.dictionaries(st.text(max_size=3), _PARAM_VALUES, max_size=4))
def test_constructible_key_is_digestible(params: dict[str, object]) -> None:
    """Any params, large integral floats included: a key either fails validation or digests."""
    try:
        key = _key(params=params)
    except ValidationError:
        return
    assert len(key.digest()) == 64
    assert LogicalKey.model_validate_json(key.model_dump_json()).digest() == key.digest()


@pytest.mark.logic
def test_large_float_param_is_kept_and_digested() -> None:
    """`params={"x": 1e20}` validates and digests."""
    key = _key(params={"x": 1e20})
    assert key.params["x"] == 1e20 and len(key.digest()) == 64
    assert key.digest() == _key(params={"x": 10.0**20}).digest()


@pytest.mark.logic
def test_key_accepts_numpy_scalars_as_their_python_values() -> None:
    """A numpy scalar param keys like the Python number it holds."""
    assert _key(params={"x": numpy.int64(1)}).digest() == _key(params={"x": 1}).digest()


@pytest.mark.logic
@pytest.mark.parametrize("schema_version", [0, 1.0, True, "1"])
def test_key_schema_version_is_a_positive_integer(schema_version: object) -> None:
    """The schema version is a strict positive integer."""
    with pytest.raises(ValidationError):
        _key(schema_version=schema_version)


# Execution context and reuse policy


@pytest.mark.logic
def test_fingerprint_excludes_host_protocol_model_source_and_license() -> None:
    """The fingerprint skips host, protocol, model source and the license record, but not whether one is recorded."""
    base = _ctx()
    mit = {"expression": "MIT", "commercial_use": "yes", "copyleft": "none", "attribution": True, "gated": False}
    licensed = _ctx(env_license={**mit, "source": "lock", "verified": {"date": "2026-11-02", "how": "pep639"}})
    other = _ctx(env_license={**mit, "source": "another lock", "verified": {"date": "2026-11-03", "how": "manual"}})
    assert licensed.fingerprint() == other.fingerprint() != base.fingerprint() and licensed != other
    assert _ctx(host="node2").fingerprint() == base.fingerprint()
    assert _ctx(protocol="worker-beef/wire-2").fingerprint() == base.fingerprint()
    for source in ("url", "local", None):
        assert _ctx(model_source=source).fingerprint() == base.fingerprint()
    for field, value in [
        ("env_lock", "c" * 64),
        ("platform", "macosx-arm64"),
        ("wheel_set", "d" * 64),
        ("numerics", {"device": "cuda", "arch": "sm90", "precision": "bf16"}),
        ("decoder", None),
        ("driver", {"cuda": "12.9"}),
    ]:
        assert _ctx(**{field: value}).fingerprint() != base.fingerprint(), field


@pytest.mark.logic
def test_context_is_immutable_and_round_trips() -> None:
    """The context and its mappings cannot change; it pickles and survives JSON with its fingerprint."""
    c = _ctx(driver={"cuda": "12.9"})
    with pytest.raises(TypeError):
        c.driver["cuda"] = "13.0"  # type: ignore[index]
    assert pickle.loads(pickle.dumps(c)) == c
    assert ExecutionContext.model_validate_json(c.model_dump_json()).fingerprint() == c.fingerprint()


@pytest.mark.logic
def test_default_policy_is_equivalent() -> None:
    """The owner's default reuse policy is `equivalent`."""
    assert DEFAULT_REUSE_POLICY is ReusePolicy.EQUIVALENT
    assert [p.value for p in ReusePolicy] == ["exact", "equivalent", "tolerant"]


@pytest.mark.logic
def test_equivalent_without_measurement_is_exact() -> None:
    """With no measured equivalence class, `equivalent` reuses only the same context; `tolerant` any."""
    c1, c2 = _ctx(platform="linux"), _ctx(platform="macos")
    assert acceptable(c1, c1, ReusePolicy.EQUIVALENT, backend="b") and not acceptable(
        c1, c2, ReusePolicy.EQUIVALENT, backend="b"
    )
    assert acceptable(c1, c2, ReusePolicy.TOLERANT, backend="b")
    assert acceptable(c1, c1, ReusePolicy.EXACT, backend="b") and not acceptable(c1, c2, ReusePolicy.EXACT, backend="b")


@pytest.mark.logic
@pytest.mark.parametrize("policy", ["exact", "bogus", "EXACT", "", 1, None, True])
def test_acceptable_coerces_policy(policy: object) -> None:
    """A policy value is coerced with `ReusePolicy(policy)`: `"exact"` is exact, anything else raises."""
    c1, c2 = _ctx(platform="linux"), _ctx(platform="macos")
    if policy == "exact":
        assert acceptable(c1, c1, "exact", backend="b") and not acceptable(c1, c2, "exact", backend="b")
        return
    with pytest.raises(ValueError):
        acceptable(c1, c2, policy, backend="b")  # type: ignore[arg-type]


@pytest.mark.logic
@pytest.mark.parametrize("policy", list(ReusePolicy))
def test_every_policy_member_is_dispatched(policy: ReusePolicy) -> None:
    """Each member and its value give the same answer for the same and for different contexts."""
    c1, c2 = _ctx(platform="linux"), _ctx(platform="macos")
    for a, b in [(c1, c1), (c1, c2)]:
        assert acceptable(a, b, policy, backend="b") == acceptable(a, b, policy.value, backend="b")
    assert acceptable(c1, c1, policy, backend="b")


@pytest.mark.logic
def test_fingerprint_is_the_context_tagged_digest() -> None:
    """The fingerprint is `identity_digest("context@5", ...)` over all but the recorded-only fields, plus `licensed`."""
    c = _ctx()
    recorded_only = {"host", "protocol", "model_source", "env_license"}
    fields = {**c.model_dump(exclude=recorded_only), "licensed": c.env_license is not None}
    assert c.fingerprint() == identity_digest("context@5", fields)


@pytest.mark.logic
def test_another_host_is_the_same_context() -> None:
    """A result from another host with an identical context is reused even under `exact`."""
    assert acceptable(_ctx(host="laptop"), _ctx(host="node7"), ReusePolicy.EXACT, backend="b")


@pytest.mark.logic
def test_another_protocol_is_the_same_context() -> None:
    """A result recorded under another worker protocol with an identical context is reused under `exact`."""
    stored, current = _ctx(protocol="worker-c0ffee/wire-1"), _ctx(protocol="worker-beef/wire-2")
    assert acceptable(stored, current, ReusePolicy.EXACT, backend="b")
    assert stored.protocol != current.protocol


def _cpu(device: str) -> ExecutionContext:
    return _ctx(numerics={"device": device, "precision": "fp32"})


@pytest.mark.logic
def test_equivalent_reuses_within_a_measured_class() -> None:
    """Two contexts whose numerics classes are in one of the backend's classes are equivalent; `exact` refuses them."""
    c1, c2, c3 = _cpu("cpu"), _cpu("cuda"), _cpu("mps")
    table = {"b": {"c": frozenset({member_key(c1.numerics, c1.env_lock), member_key(c2.numerics, c2.env_lock)})}}
    assert acceptable(c1, c2, ReusePolicy.EQUIVALENT, backend="b", equivalence=table) and acceptable(
        c2, c1, ReusePolicy.EQUIVALENT, backend="b", equivalence=table
    )
    assert not acceptable(c1, c3, ReusePolicy.EQUIVALENT, backend="b", equivalence=table)
    assert not acceptable(c1, c2, ReusePolicy.EXACT, backend="b", equivalence=table)
    assert not acceptable(c1, c2, ReusePolicy.EQUIVALENT, backend="b")


@pytest.mark.logic
def test_equivalence_is_scoped_to_its_backend() -> None:
    """A class measured for backend A does not make the same contexts equivalent for backend B."""
    c1, c2 = _cpu("cpu"), _cpu("cuda")
    table = {"A": {"c": frozenset({member_key(c1.numerics, c1.env_lock), member_key(c2.numerics, c2.env_lock)})}}
    assert acceptable(c1, c2, ReusePolicy.EQUIVALENT, backend="A", equivalence=table)
    assert not acceptable(c1, c2, ReusePolicy.EQUIVALENT, backend="B", equivalence=table)


@pytest.mark.logic
def test_the_kernel_default_equivalence_is_empty() -> None:
    """`acceptable` with no table admits only equal fingerprints: the kernel reads no packaged data."""
    assert dict(identity.NO_EQUIVALENCE) == {}
    c1, c2 = _ctx(platform="linux"), _ctx(platform="macos")
    assert not acceptable(c1, c2, ReusePolicy.EQUIVALENT, backend="b")


@pytest.mark.logic
def test_member_key_is_order_free() -> None:
    """A member, a numerics class in an env lock, is one string whatever the order of its mapping."""
    expected = '{"env_lock":"l","numerics":{"a":"1","b":"2"}}'
    assert member_key({"a": "1", "b": "2"}, "l") == member_key({"b": "2", "a": "1"}, "l") == expected


# Model references


@pytest.mark.logic
def test_modelref_parse() -> None:
    """`org/name@rev` is a hub reference."""
    assert ModelRef.parse("openai/whisper-large-v3-turbo@main") == ModelRef(
        source="hf", id="openai/whisper-large-v3-turbo", ref="main"
    )


@pytest.mark.logic
@pytest.mark.parametrize(
    "text,expected",
    [
        ("gpt2@" + COMMIT, ModelRef(source="hf", id="gpt2", ref=COMMIT)),
        ("org/name@refs/pr/1", ModelRef(source="hf", id="org/name", ref="refs/pr/1")),
        (
            "url:https://example.org/w/model.onnx",
            ModelRef(source="url", id="https://example.org/w/model.onnx", ref=""),
        ),
        (
            "url:https://user@example.org/model.onnx",
            ModelRef(source="url", id="https://user@example.org/model.onnx", ref=""),
        ),
        ("local:/models/yunet", ModelRef(source="local", id="/models/yunet", ref="")),
        ("local:weights/v1@x", ModelRef(source="local", id="weights/v1@x", ref="")),
    ],
)
def test_modelref_parse_sources(text: str, expected: ModelRef) -> None:
    """`url:` and `local:` take the rest of the string verbatim as the id and have no ref; `str` inverts parse."""
    assert ModelRef.parse(text) == expected
    assert str(expected) == text


@pytest.mark.logic
@pytest.mark.parametrize(
    "text",
    [
        "openai/whisper",
        "openai/whisper@",
        "@main",
        "a/b/c@main",
        "org/na me@main",
        "org/name@ma in",
        "org/name@../../victim",
        "org/name@..",
        "org/name@.",
        "org/name@refs/../x",
        "org/name@a..b",
        "org/name@/abs",
        "org/name@a/",
        "org/name@a//b",
        "org/name@a\\b",
        "org/name@a/.hidden",
        "url:",
        "url:example.org/model",
        "url:https://",
        "local:",
        "s3:bucket/model@main",
        "",
    ],
)
def test_modelref_parse_refuses_malformed(text: str) -> None:
    """A hub reference needs an explicit `@ref`; `url:` needs an absolute URL; `local:` needs a path."""
    with pytest.raises(ValueError):
        ModelRef.parse(text)


@pytest.mark.logic
def test_modelref_validates_direct_construction() -> None:
    """The same rules hold when the fields are given directly."""
    with pytest.raises(ValidationError):
        ModelRef(source="hf", id="org/name", ref="")
    with pytest.raises(ValidationError):
        ModelRef(source="local", id="/m", ref="main")


# Resolved models


@pytest.mark.logic
def test_resolved_model_pins_by_source() -> None:
    """A pinned hub model's identity is a 40-hex commit; a pinned url or local model's is a sha256."""
    hf = ModelRef.parse("org/name@main")
    local = ModelRef.parse("local:/m")
    assert ResolvedModel(ref=hf, identity=COMMIT).pinned
    assert ResolvedModel(ref=local, identity=SHA256).pinned
    with pytest.raises(ValidationError):
        ResolvedModel(ref=hf, identity="main")
    with pytest.raises(ValidationError):
        ResolvedModel(ref=local, identity=COMMIT)


@pytest.mark.logic
def test_unresolved_model_carries_its_reason() -> None:
    """An unpinnable source resolves with a reason and is not pinned; an empty reason is refused."""
    unresolved = ResolvedModel(
        ref=ModelRef.parse("url:https://x.org/m"), identity="https://x.org/m", unresolved_reason="no ETag"
    )
    assert not unresolved.pinned
    with pytest.raises(ValidationError):
        ResolvedModel(ref=ModelRef.parse("url:https://x.org/m"), identity="x", unresolved_reason="")


@pytest.mark.logic
def test_resolved_model_carries_license_and_pickles() -> None:
    """A resolved model may carry its license record; the whole pickles and round-trips through JSON."""
    lic = License(
        expression="MIT",
        commercial_use="yes",
        copyleft="none",
        attribution=True,
        gated=False,
        source="org/name LICENSE at " + COMMIT,
        verified={"date": "2026-10-30", "how": "hf-card"},
    )
    m = ResolvedModel(ref=ModelRef.parse("org/name@main"), identity=COMMIT, license=lic)
    assert pickle.loads(pickle.dumps(m)) == m
    assert ResolvedModel.model_validate_json(m.model_dump_json()) == m


@pytest.mark.logic
def test_a_key_without_backend_params_is_refused() -> None:
    """A `logical-key@5` record, which has no `backend_params`, does not parse."""
    with pytest.raises(ValidationError, match="backend_params"):
        LogicalKey.model_validate({k: v for k, v in BASE.items() if k != "backend_params"})


# Content identity under a type hasher


def _independent_rule(value: object) -> str:
    """The rule `bind_input` applied before it moved to the kernel, restated."""
    if isinstance(value, Recording | PlainText):
        return value.identity
    if isinstance(value, Frozen):
        return "content:" + value.canonical_digest()
    return "content:" + value_digest("json", {"value": value})


def _audio(samples: numpy.ndarray, anchor: TimeAnchor | None = None) -> Audio:
    held = Audio.from_array(samples.astype(numpy.float32), 8000)
    if anchor is None:
        return held
    return Audio(groups=held.groups, anchor=anchor)


def _centres(n: int = 64, step: float = 1e-6) -> numpy.ndarray:
    """Samples at bucket centres of a `step` grid, so a perturbation far below `step` cannot cross an edge."""
    return (numpy.arange(1, n + 1) + 0.5) * step


SAMPLES = Grid(step=1e-6, relative=0.0)
AUDIO_HASHER = TypeHasher(canonical="quantised", precision={"groups.*.data": SAMPLES}, ignore=("identity", "anchor.*"))
EXACT_AUDIO = TypeHasher(ignore=("identity", "anchor.*"))


@pytest.mark.logic
@pytest.mark.parametrize(
    "value",
    [
        PlainText(content="hello"),
        Audio.from_array(numpy.linspace(-1, 1, 16, dtype=numpy.float32), 8000),
        Embedding(vector=numpy.arange(4, dtype=numpy.float32), space="s"),
        {"a": [1, 2.5, "x"]},
        7,
    ],
)
def test_content_identity_equals_bind_input_rule(value: object) -> None:
    """Without a hasher, a value's identity is the rule `bind_input` has always applied."""
    assert content_identity(value) == _independent_rule(value)


@pytest.mark.logic
def test_file_backed_identity_ignores_path(tmp_path: Path) -> None:
    """Two copies of one file at two paths have one identity, under no hasher and under a tolerance."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    soundfile.write(a, numpy.sin(numpy.arange(800) / 10).astype(numpy.float32), 8000, subtype="FLOAT")
    shutil.copy(a, b)
    first, second = open_audio(a), open_audio(b)
    assert content_identity(first) == content_identity(second)
    assert content_identity(first, AUDIO_HASHER) == content_identity(second, AUDIO_HASHER)


@pytest.mark.logic
@pytest.mark.parametrize("hasher", [EXACT_AUDIO, AUDIO_HASHER])
def test_source_identity_is_bytes_under_every_policy(tmp_path: Path, hasher: TypeHasher) -> None:
    """A recording read from a file keeps the identity of its source's bytes whatever the hasher."""
    path = tmp_path / "s.wav"
    soundfile.write(path, numpy.sin(numpy.arange(800) / 10).astype(numpy.float32), 8000, subtype="FLOAT")
    source = open_audio(path)
    assert content_identity(source, hasher) == source.identity


@pytest.mark.logic
def test_mixed_tolerance_uses_relative_grid_above_the_seam() -> None:
    """Above `step / relative` a bucket is a relative width; below it a bucket is `step` wide."""
    grid = Grid(step=1e-9, relative=1e-6)
    assert bucket(1e3, grid) == bucket(1e3 * (1 + 1e-7), grid)
    assert bucket(1e3, grid) != bucket(1e3 * (1 + 1e-5), grid)
    assert bucket(1e-4, grid) != bucket(1e-4 + 3e-9, grid)
    values = numpy.geomspace(1e-12, 1e12, 4001)
    assert (numpy.diff(buckets(values, grid)) >= 0).all()


@pytest.mark.logic
def test_bucket_edges_not_on_frame_multiples() -> None:
    """Integer nanoseconds bucket about each multiple of the step, so frame boundaries sit mid-bucket."""
    grid = Grid(step=20_000_000.0, relative=0.0)
    for k in (-3, 0, 1, 7):
        assert bucket(k * 20_000_000, grid) == k
        edge = k * 20_000_000 + 10_000_000
        assert buckets(numpy.array([edge - 1, edge]), grid).tolist() == [k, k + 1]
    extremes = numpy.array([2**63 - 1, -(2**63)], dtype=numpy.int64)
    assert buckets(extremes, grid).dtype == numpy.int64


@pytest.mark.logic
def test_nan_and_negative_zero_canonical() -> None:
    """NaN is one bucket of its own whatever its payload; `-0.0` is `0.0`; infinities are their own buckets."""
    grid = Grid(step=0.5, relative=0.0)
    bits = numpy.array([0x7FF8_0000_0000_0123], dtype=numpy.uint64)
    other_nan = float(bits.view(numpy.float64)[0])
    a = buckets(numpy.array([numpy.nan, other_nan, -0.0, 0.0, numpy.inf, -numpy.inf]), grid).tolist()
    assert a[0] == a[1] == NAN_BUCKET
    assert a[2] == a[3] == 0
    assert len({a[0], a[4], a[5], 0}) == 4
    assert bucket(-0.0, grid) == bucket(0.0, grid) == 0


@pytest.mark.logic
@pytest.mark.parametrize("relative", [0.0, 1e-6, 1.0])
def test_large_value_bucket_no_overflow(relative: float) -> None:
    """The largest and smallest floats under the smallest step give distinct in-range indices and raise nothing."""
    grid = Grid(step=sys.float_info.min, relative=relative)
    top, bottom = sys.float_info.max, -sys.float_info.max
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        high, low, tiny = (bucket(v, grid) for v in (top, bottom, sys.float_info.min))
    special = {NAN_BUCKET, POSITIVE_INFINITY_BUCKET, NEGATIVE_INFINITY_BUCKET}
    assert high > tiny > 0 > low
    assert high not in special and low not in special and abs(high) < 2**53
    assert bucket(top / 4, grid) < high


@pytest.mark.logic
def test_identity_ignores_anchor() -> None:
    """Two recordings of equal samples at two places hash equal; with no `ignore` they do not."""
    samples = _centres()
    here = _audio(samples, TimeAnchor(clock_id="clock-a", absolute_start_ns=0))
    there = _audio(samples, TimeAnchor(clock_id="clock-b", absolute_start_ns=5_000_000_000))
    assert content_identity(here, EXACT_AUDIO) == content_identity(there, EXACT_AUDIO)
    assert content_identity(here, AUDIO_HASHER) == content_identity(there, AUDIO_HASHER)
    assert content_identity(here, TypeHasher()) != content_identity(there, TypeHasher())


@pytest.mark.logic
def test_type_without_hasher_uses_exact_bytes() -> None:
    """A policy that names no hasher for a type hashes its exact canonical form: any change in a value is a change."""
    policy = IdentityPolicy(name="p", types={"audio@3": AUDIO_HASHER})
    assert policy.hasher("embedding@1") == EXACT
    one = Embedding(vector=numpy.array([1.0, 2.0], dtype=numpy.float64), space="s")
    two = Embedding(vector=numpy.array([1.0, 2.0 + 1e-12], dtype=numpy.float64), space="s")
    exact = policy.hasher("embedding@1")
    assert content_identity(one, exact) != content_identity(two, exact)
    assert content_identity(one, exact) == content_identity(one.model_copy(), exact)


@pytest.mark.logic
def test_values_differing_far_below_precision_hash_equal() -> None:
    """Samples that differ by a thousandth of the step, as one process on two platforms differs, hash equal."""
    samples = _centres()
    nudged = samples + 1e-9 * numpy.where(numpy.arange(samples.size) % 2 == 0, 1, -1)
    assert content_identity(_audio(samples), AUDIO_HASHER) == content_identity(_audio(nudged), AUDIO_HASHER)
    assert content_identity(_audio(samples), EXACT_AUDIO) != content_identity(_audio(nudged), EXACT_AUDIO)


@pytest.mark.logic
def test_values_differing_beyond_precision_hash_apart() -> None:
    """Samples that differ by two steps hash apart."""
    samples = _centres()
    assert content_identity(_audio(samples), AUDIO_HASHER) != content_identity(_audio(samples + 2e-6), AUDIO_HASHER)


@pytest.mark.logic
def test_all_exact_slice_is_one_constant() -> None:
    """A slice of exact hashers names no policy, so two exact policies share it; a tolerance changes it."""
    types = ["audio@3", "embedding@1"]
    one = IdentityPolicy(name="one", types={"audio@3": EXACT_AUDIO})
    two = IdentityPolicy(name="two", types={"audio@3": EXACT_AUDIO, "embedding@1": TypeHasher()})
    assert one.slice(types) == two.slice(types) == one.slice(reversed(types))
    close = IdentityPolicy(name="one", types={"audio@3": AUDIO_HASHER})
    assert close.slice(types) != one.slice(types)
    assert close.digest() != IdentityPolicy(name="other", types={"audio@3": AUDIO_HASHER}).digest()


@pytest.mark.logic
def test_hasher_refuses_a_precision_that_contradicts_its_canonical_form() -> None:
    """`exact` holds no precision and `quantised` needs one."""
    with pytest.raises(ValidationError):
        TypeHasher(canonical="exact", precision={"x": SAMPLES})
    with pytest.raises(ValidationError):
        TypeHasher(canonical="quantised")
    with pytest.raises(ValidationError):
        Grid(step=0.0, relative=0.0)


@pytest.mark.logic
def test_the_most_specific_precision_pattern_wins_whatever_the_order() -> None:
    """Overlapping patterns resolve by literal length, so the order a policy lists them in carries no meaning."""
    fine, coarse = Grid(step=1e-3, relative=0.0), Grid(step=1.0, relative=0.0)
    a = TypeHasher(canonical="quantised", precision={"*": coarse, "a.b": fine})
    b = TypeHasher(canonical="quantised", precision={"a.b": fine, "*": coarse})
    assert a.grid("a.b") == b.grid("a.b") == fine
    assert a.grid("c") == b.grid("c") == coarse
    assert a == b
