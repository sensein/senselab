"""`deterministic`: the setting under which a generative model gives one reply to one input on a GPU."""

import sys
from types import SimpleNamespace

import pytest
from senselab.deterministic import LAUNCH_VARIABLES, load_options


@pytest.mark.logic
@pytest.mark.parametrize(
    ("device", "set_to", "options"),
    [
        ("cuda", [True], {"attn_implementation": "eager"}),
        ("cuda:1", [True], {"attn_implementation": "eager"}),
        ("cpu", [], {}),
        ("mps", [], {}),
    ],
)
def test_on_a_gpu_pytorch_is_deterministic_and_attention_eager(
    monkeypatch: pytest.MonkeyPatch, device: str, set_to: list[bool], options: dict[str, str]
) -> None:
    """On cuda PyTorch refuses an op without a deterministic version; elsewhere nothing is set."""
    calls: list[bool] = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(use_deterministic_algorithms=calls.append))
    assert (load_options(device), calls) == (options, set_to)


@pytest.mark.logic
def test_the_launch_variables_fix_cudas_workspace() -> None:
    """CUDA's matrix products are reproducible only with a fixed workspace."""
    assert LAUNCH_VARIABLES == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
