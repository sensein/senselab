"""`deterministic`: the setting under which a generative model gives one reply to one input on a GPU."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from senselab.deterministic import LAUNCH_VARIABLES, deterministic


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
