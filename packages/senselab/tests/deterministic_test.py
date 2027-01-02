"""`deterministic`: the setting under which a generative model gives one reply to one input on a GPU."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import senselab._api.packaged  # noqa: F401 - declares the backends
from senselab.deterministic import LAUNCH_VARIABLES, deterministic
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.variations import DIFFERED


class _Torch:
    """PyTorch's process-wide switch."""

    def __init__(self) -> None:
        self.on = False

    def use_deterministic_algorithms(self, on: bool) -> None:
        self.on = on

    def are_deterministic_algorithms_enabled(self) -> bool:
        return self.on


def _model() -> Any:  # noqa: ANN401 - a transformers model
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    model.set_attn_implementation = lambda name: setattr(model.config, "_attn_implementation", name)
    return model


@pytest.fixture
def torch(monkeypatch: pytest.MonkeyPatch) -> _Torch:
    """A PyTorch whose switch is off."""
    fake = _Torch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


@pytest.mark.logic
@pytest.mark.parametrize(
    ("device", "on", "inside"),
    [
        ("cuda", True, (True, "eager")),
        ("cuda:1", True, (True, "eager")),
        ("cuda", False, (False, "sdpa")),
        ("cpu", True, (False, "sdpa")),
        ("mps", True, (False, "sdpa")),
    ],
)
def test_the_setting_holds_inside_the_block_and_leaves_nothing_after_it(
    torch: _Torch, device: str, on: bool, inside: tuple[bool, str]
) -> None:
    """On cuda and asked for, PyTorch is deterministic and attention eager; after the block both are as before."""
    model = _model()
    with deterministic(model, device, on):
        assert (torch.on, model.config._attn_implementation) == inside
    assert (torch.on, model.config._attn_implementation) == (False, "sdpa")


@pytest.mark.logic
def test_an_operation_without_a_deterministic_version_names_the_param_to_change(torch: _Torch) -> None:
    """The error names the operation and the backend param, not PyTorch's own switch, and the setting is undone."""
    said = "cumsum_cuda_kernel does not have a deterministic implementation, but you set "
    said += "'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation"
    model = _model()
    with (
        pytest.raises(RuntimeError, match=r"cumsum_cuda_kernel\. .*`deterministic: false`") as raised,
        deterministic(model, "cuda", on=True),
    ):
        raise RuntimeError(said)
    assert "torch.use_deterministic_algorithms" not in str(raised.value)
    assert (torch.on, model.config._attn_implementation) == (False, "sdpa")


@pytest.mark.logic
def test_a_matrix_product_without_the_launch_variable_is_named_in_short(torch: _Torch) -> None:
    """The error names the product and the variable, and does not repeat PyTorch's text."""
    said = "Deterministic behavior was enabled with either `torch.use_deterministic_algorithms(True)` or "
    said += "`at::Context::setDeterministicAlgorithms(true)`, but this operation is not deterministic because it uses "
    said += "CuBLAS and you have CUDA >= 10.2. To enable deterministic behavior in this case, you must set"
    with (
        pytest.raises(RuntimeError, match="device: a CuBLAS matrix product without CUBLAS_WORKSPACE_CONFIG") as raised,
        deterministic(_model(), "cuda", on=True),
    ):
        raise RuntimeError(said)
    assert "Deterministic behavior" not in str(raised.value) and not torch.on


@pytest.mark.logic
def test_another_error_passes_as_it_is(torch: _Torch) -> None:
    """A lack of memory is not taken for an operation, and the setting is undone."""
    with pytest.raises(RuntimeError, match="^out of memory$"), deterministic(_model(), "cuda", on=True):
        raise RuntimeError("out of memory")
    assert not torch.on


@pytest.mark.logic
def test_the_launch_variables_fix_cudas_workspace() -> None:
    """CUDA's matrix products are reproducible only with a fixed workspace."""
    assert LAUNCH_VARIABLES == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


MAY, STEADY = "may differ", "nothing declared"


@pytest.mark.contract
def test_every_backend_with_a_model_on_a_gpu_is_listed_with_what_it_declares_of_another_run() -> None:
    """A new backend fails here until somebody decides: does its model write text, and was a repeat measured?"""
    found = {
        f"{task.name}/{backend.name}": {v.on: v.measured or MAY for v in backend.varies} or STEADY
        for task in REGISTRY.tasks()
        for backend in REGISTRY.backends(task.name)
        if {"cuda", "mps"} & {*backend.precision}
    }
    assert found == {
        "audio.align/mms": STEADY,
        "audio.align/pasketti-phonetic": STEADY,
        "audio.align/qwen-aligner": STEADY,
        "audio.classify/transformers": STEADY,
        "audio.describe/audio-flamingo-3": {"cuda": MAY},
        "audio.describe/vllm": {"cuda": MAY},
        "audio.vocal_affect/transformers": STEADY,
        "audio.diarize/pyannote": STEADY,
        "audio.diarize/sortformer": STEADY,
        "audio.embeddings/speechbrain": STEADY,
        "audio.embeddings/transformers": STEADY,
        "audio.enhance/sepformer": STEADY,
        "audio.enhance/clearvoice": STEADY,
        "audio.separate/clearvoice": STEADY,
        "audio.scene_quality/brouhaha": STEADY,
        "audio.speaker_roles/vtc": STEADY,
        "audio.speaker_roles/whisper-child-adult": STEADY,
        "audio.speech_to_text/canary-qwen": {"cuda": MAY},
        "audio.speech_to_text/crisperwhisper": {"mps": MAY},
        "audio.speech_to_text/qwen-asr": {"cuda": MAY},
        "audio.speech_to_text/transformers": {"cuda": MAY},
        "audio.turn_taking/maai": STEADY,
        "text.classify/transformers": STEADY,
        "text.embeddings/transformers": STEADY,
        "text.decide/clef": {"cuda": MAY},
        "text.decide/clef-flash": {"cuda": "probabilities up to 0.0009 apart in one of several runs"},
        "text.dialogue_acts/vllm": {"cuda": MAY},
        "text.judge_masking/clef": {"cuda": MAY},
        "text.judge_masking/glimmer": {"cuda": MAY},
        "text.judge_masking/vllm": {"cuda": MAY},
        "text.pii_spans/clairic": {"cuda": MAY},
        "text.pii_spans/clairic-flash": {"cuda": MAY},
        "text.pii_spans/gliner": {"cuda": MAY},
        "text.pii_spans/transformers": STEADY,
        "text.pii_spans/vllm": STEADY,
        "text.syntax/stanza": STEADY,
        "video.describe_scene/transformers": {
            "cuda": "10 of 16 frames, chosen as hard to decide, did not get one reply in four runs",
            "mps": MAY,
        },
        "video.describe_scene/vllm": {"cuda": MAY},
        "video.embeddings/transformers": STEADY,
        "video.face_boxes/metrika": STEADY,
        "video.face_boxes/retinaface": STEADY,
        "video.facial_affect/emotieff": STEADY,
        "video.facial_affect/pyfeat": STEADY,
        "video.localize_events/glimmer": {"cuda": MAY},
        "video.localize_events/vllm": {"cuda": MAY},
        "video.active_speaker/lr-asd": STEADY,
        "video.track_people/transformers": STEADY,
    }


@pytest.mark.contract
def test_describe_scene_says_nothing_of_another_run_while_it_is_held_to_one_reply() -> None:
    """Runs differed without the deterministic setting, and none did with it."""
    [scene] = [b for b in REGISTRY.backends("video.describe_scene") if b.name == "transformers"]
    said = [scene.reproducibility("cuda", scene.params(deterministic=on)) for on in (True, False)]  # type: ignore[call-arg]
    assert said == [None, DIFFERED]
