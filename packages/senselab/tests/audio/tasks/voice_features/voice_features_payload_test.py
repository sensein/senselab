"""What the runtime sends a voice-feature worker: the planner's default-filled params, and what the worker needs."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from praat_engine_test import ScriptedFcpe
from senselab.audio.tasks.voice_features import praat as pr
from senselab.audio.tasks.voice_features.declaration import VoiceFeaturesParams
from senselab.audio.tasks.voice_features.praat_backend import PraatParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.execution.warm import request_params
from senselab_core.runtime.keys import Call
from voice_features_license_test import _dataset, _opensmile_profile

import senselab as sl

LIBRARY = SimpleNamespace(
    PraatError=Exception, praat=SimpleNamespace(call=lambda *a, **k: 0.0), Sound=lambda *a, **k: None
)
SAMPLES = numpy.zeros(16000, dtype=numpy.float32)


def _payload(tmp_path: Path, **plan: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the params of the request the pool sends the worker for a planned call (`warm.request_params`)."""
    placed = sl.plan(sl.audio.VoiceFeatures(), _dataset(tmp_path), **plan)
    (node,) = placed.placement.nodes.values()
    call = Call(task=REGISTRY.spec("audio.voice_features"), params=VoiceFeaturesParams(), inputs={})
    return request_params(call, dict(node.backend_params))


@pytest.mark.logic
def test_the_planner_sends_praat_every_declared_param_with_its_default(tmp_path: Path) -> None:
    """The request of a default plan carries the whole of `PraatParams`, so the worker never meets a missing key."""
    payload = _payload(tmp_path)
    assert payload["backend_params"] == PraatParams().model_dump(mode="json")
    assert set(payload["backend_params"]) == set(pr.BACKEND_PARAMS) == set(PraatParams.model_fields)
    assert pr._settings(payload).backend == payload["backend_params"]  # noqa: SLF001 - the worker's reading of a request


@pytest.mark.logic
def test_the_planner_sends_opensmile_no_backend_params(tmp_path: Path) -> None:
    """Opensmile declares none, so its request carries an empty mapping, which its worker accepts."""
    assert _payload(tmp_path, execution=_opensmile_profile())["backend_params"] == {}


@pytest.mark.logic
def test_a_request_without_the_declared_params_is_a_typed_error_naming_them() -> None:
    """A caller that sends no backend params gets a `ValueError` naming each, not a `KeyError`."""
    settings = pr.Settings(window_s=0.025, hop_s=0.005, f0_range_hz=None, backend={})
    with pytest.raises(ValueError, match="search_floor_hz.*max_formants|max_formants.*search_floor_hz"):
        pr.PraatEngine(LIBRARY, ScriptedFcpe()).summary(SAMPLES, ["duration"], settings)
    with pytest.raises(ValueError, match="pre_emphasis_from_hz"):
        pr.PraatEngine(LIBRARY, ScriptedFcpe()).tracks(SAMPLES, ["f1_hz"], settings)
