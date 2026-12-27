"""The companion models a backend declares: their form, the params that need them, and what is refused."""

import json
import re
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec

pytestmark = pytest.mark.logic

COMMIT, DIGEST = "a" * 40, "b" * 64
HUB, URL = f"org/aligner@{COMMIT}", f"url:https://example.org/w.pt#sha256={DIGEST}"


class _Params(TaskParams):
    times: str = "word"
    window: int = 3


def _backend(**fields: object) -> BackendSpec:
    given: dict[str, Any] = {
        "task": "t.words",
        "name": "b",
        "version": "1",
        "stack": "fake",
        "env": Env.host(),
        "devices": ("cpu",),
        "batch_invariant": True,
        "worker": "senselab_worker.fake",
        "load_stub": {},
        "models": ("org/main",),
        "precision": {"cpu": "float32"},
    }
    return BackendSpec.model_validate({**given, **fields})


def _registry() -> Registry:
    registry = Registry()
    registry.add_task(
        TaskSpec(
            name="t.words",
            version="1",
            kind="transform",
            inputs={"audio": "Audio"},
            outputs={"pitch": "Track"},
            params=_Params,
        )
    )
    return registry


def test_a_call_runs_the_companions_its_params_need() -> None:
    """A companion without `when` always runs; one with it runs when every param it names has a listed value."""
    encoder = Companion(role="encoder", model=URL)
    aligner = Companion(role="aligner", model=HUB, when={"times": ("word", "segment"), "window": (3,)})
    backend = _backend(companions=(encoder, aligner))
    _registry().add_backend(backend)
    assert backend.companions_for(_Params()) == (encoder, aligner)
    assert backend.companions_for(_Params(times="none")) == (encoder,)
    assert backend.companions_for(_Params(window=4)) == (encoder,)
    assert (str(aligner.model), encoder.model.ref) == (HUB, DIGEST)


def test_a_declaration_with_companions_reads_back_from_json() -> None:
    """A pool sends a backend's declaration to its host as JSON."""
    backend = _backend(companions=(Companion(role="aligner", model=HUB, when={"times": ("word",)}),))
    form = json.loads(json.dumps(backend.model_dump(mode="json", exclude={"params"})))
    assert BackendSpec.model_validate(form).companions == backend.companions


@pytest.mark.parametrize("model", ["org/aligner@main", "url:https://example.org/w.pt", "local:/weights", "org/aligner"])
def test_a_companion_is_pinned(model: str) -> None:
    """A branch, a URL without a digest, a path and a bare id are refused."""
    with pytest.raises(ValidationError):
        Companion(role="aligner", model=model)


@pytest.mark.parametrize(
    ("companions", "refusal"),
    [
        ([("a", HUB, {"hop": (1,)})], "companion 'a' for ['hop'], not params of 't.words'"),
        ([("a", HUB, {"window": ("3",)})], "companion 'a' for window='3', not a value of window"),
        ([("a", HUB, {"window": ()})], "'window' declares no values"),
        ([("a", HUB, {}), ("a", URL, {})], "declares companion role 'a' twice"),
    ],
    ids=["not_a_param", "not_a_value", "no_values", "role_twice"],
)
def test_a_backend_names_params_their_values_and_each_role_once(
    companions: list[tuple[str, str, dict[str, tuple[object, ...]]]], refusal: str
) -> None:
    """What would make a companion's condition or role wrong is refused when the backend is declared."""
    with pytest.raises(ValueError, match=re.escape(refusal)):
        _registry().add_backend(
            _backend(companions=tuple({"role": r, "model": m, "when": w} for r, m, w in companions))
        )


def test_a_backend_without_a_model_declares_no_companion() -> None:
    """A companion stands beside a model."""
    with pytest.raises(ValueError, match="'b' lists no model"):
        _registry().add_backend(_backend(models=(), precision={}, companions=({"role": "a", "model": HUB},)))
