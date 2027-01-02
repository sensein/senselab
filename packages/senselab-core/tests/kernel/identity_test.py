"""Identity v2: model references, logical keys, execution context and reuse policy (ADR-002, P-38)."""

import copy
import math
import pickle
import random
import sys
import tracemalloc
import unicodedata
import warnings

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab_core.kernel import identity
from senselab_core.kernel.identity import (
    BLOCK,
    DEFAULT_REUSE_POLICY,
    EXACT,
    NAN_BUCKET,
    NEGATIVE_INFINITY_BUCKET,
    POSITIVE_INFINITY_BUCKET,
    RELATIVE_FLOOR,
    CallIdentity,
    ExecutionContext,
    Grid,
    IdentityPolicy,
    ModelIdentity,
    ModelRef,
    ResolvedModel,
    ReusePolicy,
    TypeHasher,
    UnpinnedModel,
    acceptable,
    bucket,
    bucket_edge,
    buckets,
    member_key,
    policy_slice,
    quantised,
)
from senselab_core.kernel.license import License
from senselab_core.kernel.variations import MAY_DIFFER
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
}


def _key(**overrides: object) -> CallIdentity:
    return CallIdentity.model_validate({**BASE, **overrides})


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


# Call identity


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
    """The call identity holds the ADR-002 fields but the inputs, and nothing from the execution context."""
    assert set(CallIdentity.model_fields) == {
        "schema_version",
        "task",
        "task_version",
        "backend",
        "backend_version",
        "model",
        "params",
        "backend_params",
        "profile_slices",
        "batch_formation",
        "chunk_grid",
        "service",
        "companion_models",
    }
    assert not set(CallIdentity.model_fields) & set(ExecutionContext.model_fields)


@pytest.mark.contract
def test_digest_is_the_tagged_digest_of_the_fields() -> None:
    """The digest is reproducible from the fields alone, by any implementation of JCS and sha256.

    The companion models are one of them when there are any.
    """
    k = _key(model=MODEL, params={"beam": 5, "lang": "en", "t": [0.5, None]})
    expected = {
        "schema_version": 1,
        "task": "t",
        "task_version": "1",
        "backend": "b",
        "backend_version": "1",
        "model": {"id": "org/name", "identity": COMMIT},
        "params": {"beam": 5, "lang": "en", "t": [0.5, None]},
        "backend_params": {},
        "profile_slices": {},
        "batch_formation": None,
        "chunk_grid": None,
        "service": None,
    }
    assert k.model_dump() == {**expected, "companion_models": {}}
    assert k.digest() == identity_digest("senselab_call@1", expected)
    companions = {"aligner": {"id": "org/a", "identity": COMMIT}, "encoder": {"id": None, "identity": SHA256}}
    held = k.model_validate({**expected, "companion_models": companions})
    assert held.digest() == identity_digest("senselab_call@1", {**expected, "companion_models": companions})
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
    k = _key(params={"opts": {"n": [1, 2]}}, profile_slices={"p": PROFILE})
    with pytest.raises(ValidationError):
        k.task = "u"  # type: ignore[misc]
    with pytest.raises(TypeError):
        k.params["opts"]["n"] = 3
    with pytest.raises(TypeError):
        k.profile_slices["q"] = PROFILE  # type: ignore[index]
    assert isinstance(k.params["opts"]["n"], tuple)
    back = pickle.loads(pickle.dumps(k))
    assert back == k and back.digest() == k.digest()
    assert CallIdentity.model_validate_json(k.model_dump_json()).digest() == k.digest()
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
        {"profile_slices": {"p": "f" * 64}},
        {"profile_slices": {"p": CONTENT}},
    ],
)
def test_key_refuses_untyped_identities(bad: dict[str, object]) -> None:
    """A ref as the model, and bare hex or a content identity as a slice, are refused; every identity is typed."""
    with pytest.raises(ValidationError):
        CallIdentity(**{**BASE, **bad})


@pytest.mark.logic
def test_key_refuses_inputs() -> None:
    """A call identity names no input: an `inputs` field is refused."""
    with pytest.raises(ValidationError):
        _key(inputs={"a": CONTENT})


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
    assert CallIdentity.model_validate_json(key.model_dump_json()).digest() == key.digest()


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
    recorded_only = {"host", "protocol", "model_source", "env_license", "companions", "accepted_licenses", "cpu"}
    recorded_only |= {"reproducibility", "model_terms"}
    fields = {**c.model_dump(exclude=recorded_only), "licensed": c.env_license is not None}
    assert c.fingerprint() == identity_digest("context@5", fields)
    assert c.model_copy(update={"accepted_licenses": {"o/m": "unknown"}}).fingerprint() == c.fingerprint()
    assert c.model_copy(update={"reproducibility": MAY_DIFFER}).fingerprint() == c.fingerprint()
    assert c.model_copy(update={"model_terms": {"o/m": "MIT"}}).fingerprint() == c.fingerprint()


@pytest.mark.logic
def test_another_host_is_the_same_context() -> None:
    """A result from another host with an identical context is reused even under `exact`."""
    assert acceptable(_ctx(host="laptop"), _ctx(host="node7"), ReusePolicy.EXACT, backend="b")


@pytest.mark.logic
def test_another_processor_is_the_same_context() -> None:
    """A result made on another processor, or whose record names none, is reused even under `exact`."""
    intel, amd = _ctx(cpu={"vendor": "GenuineIntel", "model": "x"}), _ctx(cpu={"vendor": "AuthenticAMD", "model": "y"})
    for stored in (amd, _ctx(cpu=None)):
        assert acceptable(stored, intel, ReusePolicy.EXACT, backend="b")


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
def test_a_references_origin_is_who_its_weights_are_fetched_from() -> None:
    """A hub organisation or a URL's host; nothing is fetched for a path or a file of an installed package."""
    package = f"package:torchx==1.0/w.pt#sha256={SHA256}"
    origins = [
        ModelRef.parse(t).origin
        for t in ("org/m@main", "gpt2@main", "url:https://user:pw@Example.org:8443/w.pt", "local:/w.pt", package)
    ]
    assert origins == ["org", "", "example.org", None, None]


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
        (
            f"package:torch-x==0.0.4+cu1/torchx/assets/w.pt#sha256={SHA256}",
            ModelRef(source="package", id="torch-x==0.0.4+cu1/torchx/assets/w.pt", ref=SHA256),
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
        f"package:torchx/w.pt#sha256={SHA256}",
        f"package:torchx==1.0#sha256={SHA256}",
        f"package:torchx==1.0/../w.pt#sha256={SHA256}",
        f"package:torchx==1.0//w.pt#sha256={SHA256}",
        "package:torchx==1.0/w.pt",
        "package:torchx==1.0/w.pt#sha256=main",
        "s3:bucket/model@main",
        "",
    ],
)
def test_modelref_parse_refuses_malformed(text: str) -> None:
    """A hub reference needs an explicit `@ref`; `url:` needs an absolute URL; `local:` needs a path.

    `package:` needs a version, a file under it and the file's sha256.
    """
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
    """A call identity record without `backend_params` does not parse."""
    with pytest.raises(ValidationError, match="backend_params"):
        CallIdentity.model_validate({k: v for k, v in BASE.items() if k != "backend_params"})


# Buckets, hashers and the policy slice


@pytest.mark.logic
def test_mixed_tolerance_uses_relative_grid_above_the_seam() -> None:
    """Above `step / relative` a bucket is a relative width; below it a bucket is `step` wide."""
    grid = Grid(step=1e-9, relative=1e-6)
    assert bucket(1e3, grid) == bucket(1e3 * (1 + 1e-7), grid)
    assert bucket(1e3, grid) != bucket(1e3 * (1 + 1e-5), grid)
    assert bucket(1e-4, grid) != bucket(1e-4 + 3e-9, grid)
    values = numpy.geomspace(1e-12, 1e12, 4001)
    assert (numpy.diff(buckets(values, grid)) >= 0).all()


RELATIVE_GRIDS = [Grid(step=1e-9, relative=1e-6), Grid(step=1e-6, relative=1e-6), Grid(step=1e-3, relative=0.5)]
EDGE_SEED = 3  # invariant: any seed; the edges only have to spread over many octaves of the relative region
EDGES_PER_GRID = 200  # invariant: enough edges that a log rounding difference at one of them is all but certain


def _relative_edges(grid: Grid) -> list[float]:
    """Return the floats either side of `EDGES_PER_GRID` relative-region bucket edges of `grid`, seeded."""
    seam = grid.step / grid.relative
    rng = random.Random(EDGE_SEED)
    found: list[float] = []
    for _ in range(EDGES_PER_GRID):
        found += bucket_edge(grid, seam * 10 ** rng.uniform(0.01, 12))
    return found


@pytest.mark.logic
@pytest.mark.parametrize("grid", RELATIVE_GRIDS, ids=str)
@pytest.mark.parametrize("ulps", [1, -1])
def test_relative_buckets_do_not_depend_on_how_log_rounds(
    grid: Grid, ulps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `log` or `log1p` one ulp off, as another host's may be, moves no bucket, at the relative-region edges too."""
    values = numpy.array(_relative_edges(grid))
    expected = buckets(values, grid)
    log, log1p, mathlog = numpy.log, math.log1p, math.log
    direction = math.inf if ulps > 0 else -math.inf
    monkeypatch.setattr(numpy, "log", lambda x, *a, **k: numpy.nextafter(log(x, *a, **k), direction))
    monkeypatch.setattr(math, "log1p", lambda x: math.nextafter(log1p(x), direction))
    monkeypatch.setattr(math, "log", lambda *x: math.nextafter(mathlog(*x), direction))
    assert (buckets(values, grid) == expected).all()


@pytest.mark.logic
def test_a_bucket_is_never_wider_than_the_tolerance() -> None:
    """Values farther apart than `atol + rtol * |x|` never share a quantised form, above the seam of no `relative`."""
    below_floor = (Grid(step=1e-9, relative=1e-15), Grid(step=1e-6, relative=RELATIVE_FLOOR / 2))
    for grid in (Grid(step=1e-6, relative=0.0), Grid(step=0.1, relative=0.0), *below_floor, *RELATIVE_GRIDS):
        rng = random.Random(EDGE_SEED)
        for _ in range(2000):
            a = rng.choice((-1, 1)) * 10 ** rng.uniform(-12, 300)
            tolerance = grid.step + grid.relative * abs(a)
            b = a + rng.choice((-1, 1)) * tolerance * rng.uniform(1.01, 8.0)
            if abs(b - a) > tolerance:
                assert quantised(a, grid) != quantised(b, grid), (grid, a, b)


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
def test_a_python_int_takes_the_integer_rule() -> None:
    """A scalar integer is bucketed as an array of integers is, not as a float."""
    grid = Grid(step=1_000_000.0, relative=0.0)
    assert bucket(999_999, grid) == bucket(1_000_000, grid) == 1
    assert bucket(numpy.int64(999_999), grid) == 1
    assert bucket(499_999, grid) == 0 and bucket(500_000, grid) == 1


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
def test_buckets_do_not_depend_on_where_a_block_ends() -> None:
    """Elements either side of a block boundary have the buckets the single-number rule gives them."""
    grid = Grid(step=1e-3, relative=1e-6)
    values = numpy.linspace(-5.0, 5.0, 2 * BLOCK + 8)
    got = buckets(values, grid)
    for i in (0, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK - 1, 2 * BLOCK, len(values) - 1):
        assert got[i] == bucket(float(values[i]), grid)
    assert buckets(values.reshape(2, -1)[:, :5], grid).shape == (2, 5)


@pytest.mark.logic
def test_bucket_temporaries_are_bounded_by_the_block_not_the_length() -> None:
    """Peak memory above the result is a fixed multiple of `BLOCK`, however long the array."""
    grid = Grid(step=1e-6, relative=0.0)
    values = numpy.full(16 * BLOCK, 0.25, dtype=numpy.float32)
    out_bytes = values.size * numpy.dtype(numpy.int64).itemsize
    tracemalloc.start()
    try:
        buckets(values, grid)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= out_bytes + 32 * BLOCK * numpy.dtype(numpy.float64).itemsize


@pytest.mark.logic
def test_hasher_refuses_a_precision_that_contradicts_its_canonical_form() -> None:
    """`exact` holds no precision and `quantised` needs one; a hasher has no way to unignore what a type ignores."""
    with pytest.raises(ValidationError):
        TypeHasher(canonical="exact", precision={"x": Grid(step=1.0, relative=0.0)})
    with pytest.raises(ValidationError):
        TypeHasher(canonical="quantised")
    with pytest.raises(ValidationError):
        TypeHasher.model_validate({"ignore": []})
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


QUANTISED = TypeHasher(canonical="quantised", precision={"x": Grid(step=1e-6, relative=0.0)})
OTHER = TypeHasher(canonical="quantised", precision={"x": Grid(step=1e-3, relative=0.0)})


@pytest.mark.logic
def test_all_exact_slice_is_one_constant() -> None:
    """Exact hashers contribute nothing, so any set of them, from any policy, is one slice."""
    constant = policy_slice({})
    assert policy_slice({"audio@5": EXACT}) == policy_slice({"a@1": EXACT, "b@1": TypeHasher()}) == constant
    assert IdentityPolicy(name="one", types={"a@1": EXACT}).digest() != IdentityPolicy(name="two", types={}).digest()


@pytest.mark.logic
def test_the_slice_follows_the_hashers_applied_by_type() -> None:
    """A tolerance changes the slice, and so does applying it to another type."""
    assert policy_slice({"a@1": QUANTISED}) != policy_slice({})
    assert policy_slice({"a@1": QUANTISED}) != policy_slice({"a@1": OTHER})
    assert policy_slice({"a@1": QUANTISED}) != policy_slice({"b@1": QUANTISED})
    assert policy_slice({"a@1": QUANTISED, "b@1": EXACT}) == policy_slice({"b@1": EXACT, "a@1": QUANTISED})
    assert policy_slice({"a@1": QUANTISED, "b@1": EXACT}) == policy_slice({"a@1": QUANTISED})


@pytest.mark.logic
def test_a_policy_names_a_hasher_or_falls_back_to_exact() -> None:
    """A type a policy does not name is hashed exact."""
    policy = IdentityPolicy(name="p", types={"a@1": QUANTISED})
    assert policy.hasher("a@1") == QUANTISED
    assert policy.hasher("b@1") == EXACT
