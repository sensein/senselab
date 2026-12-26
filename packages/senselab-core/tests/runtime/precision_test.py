"""The precision a call records: what its backend declares for the device, or the catalogue records for the model."""

import pytest
from pydantic import ValidationError
from senselab_core.kernel.declare import BackendSpec, Env
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.precision import NO_MODEL, PrecisionUnknown, dtype_of, precision_of

pytestmark = pytest.mark.logic

PLAIN, PACKED = "a" * 40, "b" * 40
SOURCE = "source: [{file: config.json, key: quantization_config}]"


def _catalogue(precision: str = f"{{value: w4a16, {SOURCE}}}", fmt: str = "catalogue@2.3") -> Catalogue:
    entry = """
- id: org/{name}
  revision: {revision}
  tasks: [t]
  backends: [b]
  stacks: [s]
  license: {{expression: MIT, source: card, verified: {{date: 2026-12-26, how: hf-card}}, gated: false}}
"""
    plain, packed = entry.format(name="plain", revision=PLAIN), entry.format(name="packed", revision=PACKED)
    return Catalogue.load(f"format: {fmt}\nentries:{plain}{packed}  precision: {precision}\n")


def _model(name: str, revision: str) -> ResolvedModel:
    return ResolvedModel(ref=ModelRef.parse(f"org/{name}@{revision}"), identity=revision)


def _backend(**fields: object) -> BackendSpec:
    given: dict[str, object] = {
        "task": "t",
        "name": "b",
        "version": "1",
        "stack": "s",
        "env": Env.host(),
        "devices": ("cuda", "cpu"),
        "batch_invariant": True,
        "worker": "w",
        "load_stub": {},
        "precision": {"cuda": "bfloat16", "cpu": "float32"},
    }
    return BackendSpec.model_validate({**given, **fields})


def test_a_backend_declares_its_precision_per_device_kind() -> None:
    """The dtype is that of the device's kind, whichever card; a call without a model records `none`."""
    backend, catalogue = _backend(), _catalogue()
    plain = _model("plain", PLAIN)
    assert [precision_of(backend, plain, d, catalogue) for d in ("cuda:1", "cpu")] == ["bfloat16", "float32"]
    assert [dtype_of(backend, d) for d in ("cuda", "cpu")] == ["bfloat16", "float32"]
    assert precision_of(backend, None, "cpu", catalogue) == NO_MODEL == "none"
    assert precision_of(_backend(precision={}), None, "cpu", catalogue) == "none"


def test_a_model_on_a_backend_that_declares_none_is_refused() -> None:
    """A backend that declares no precision runs no model: what it would record is not known."""
    with pytest.raises(PrecisionUnknown, match="declares no precision"):
        precision_of(_backend(precision={}), _model("plain", PLAIN), "cpu", _catalogue())


def test_a_recorded_precision_is_the_catalogues_for_that_revision() -> None:
    """A backend of quantized checkpoints records what the catalogue does; one it does not record is refused."""
    backend, catalogue = _backend(recorded_precision=True), _catalogue()
    assert precision_of(backend, _model("packed", PACKED), "cuda", catalogue) == "w4a16"
    assert dtype_of(backend, "cuda") == "bfloat16"
    for name, revision in (("packed", "c" * 40), ("plain", PLAIN)):
        with pytest.raises(PrecisionUnknown, match="records no precision"):
            precision_of(backend, _model(name, revision), "cuda", catalogue)


def test_a_quantized_checkpoint_is_refused_by_a_backend_that_does_not_record_it() -> None:
    """A backend whose own dtype is its precision does not take a checkpoint that fixes another."""
    with pytest.raises(PrecisionUnknown, match="w4a16"):
        precision_of(_backend(), _model("packed", PACKED), "cuda", _catalogue())


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"precision": {"cuda": "bfloat16"}}, "cpu"),
        ({"precision": {"cuda": "auto", "cpu": "float32"}}, "auto"),
        ({"precision": {"cuda": "bfloat16", "cpu": "float32", "mps": "float16"}}, "mps"),
        ({"precision": {}, "models": ("org/plain",)}, "precision"),
        ({"precision": {}, "recorded_precision": True}, "recorded_precision"),
    ],
)
def test_a_declaration_names_a_dtype_for_each_device_and_never_auto(fields: dict[str, object], match: str) -> None:
    """A backend that serves models names a torch dtype for exactly its devices."""
    with pytest.raises(ValidationError, match=match):
        _backend(**fields)


def test_a_precision_is_a_catalogue_2_3_field_with_its_sources() -> None:
    """An entry's precision names the files and keys it was read from; an older format does not hold one."""
    entry = _catalogue().entry("org/packed")
    assert entry.precision is not None and entry.precision.source[0].key == "quantization_config"
    with pytest.raises(ValueError, match="source"):
        _catalogue("{value: w4a16, source: []}")
    with pytest.raises(ValueError, match="catalogue@2.3"):
        _catalogue(fmt="catalogue@2.2")
