"""The 1.x golden script loads float32 weights and records the dtype it ran at."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

GENERATOR = Path(__file__).resolve().parents[6] / "benchmarks" / "ssl_embeddings_golden_1x.py"


def _golden() -> Any:  # noqa: ANN401 - the script as a module
    spec = importlib.util.spec_from_file_location("ssl_embeddings_golden_1x", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.logic
def test_the_reference_loads_float32_whatever_the_checkpoint_dtype() -> None:
    """A load that names no dtype is given float32, and a caller's other arguments pass through."""
    seen: list[dict[str, Any]] = []

    class Auto:
        @classmethod
        def from_pretrained(cls, name: str, **kwargs: Any) -> str:  # noqa: ANN401 - the third-party signature
            seen.append({"name": name, **kwargs})
            return name

    _golden().float32_loads(Auto)
    assert Auto.from_pretrained("org/m", revision="r") == "org/m"
    assert seen == [{"name": "org/m", "revision": "r", "dtype": torch.float32}]


@pytest.mark.logic
def test_the_recorded_dtype_is_the_one_every_loaded_model_has_and_a_mix_is_refused() -> None:
    """The record names one dtype; no model, or two dtypes, is an error rather than a guess."""
    golden = _golden()
    same = {"a": SimpleNamespace(dtype=torch.float32), "b": SimpleNamespace(dtype=torch.float32)}
    assert golden.loaded_dtype(same) == "torch.float32"
    with pytest.raises(ValueError, match="dtype"):
        golden.loaded_dtype({})
    with pytest.raises(ValueError, match="dtype"):
        golden.loaded_dtype({**same, "c": SimpleNamespace(dtype=torch.float16)})


@pytest.mark.logic
def test_hex_of_a_tensor_that_requires_grad_is_its_values() -> None:
    """A tensor still attached to autograd, as the 1.x model's output is, is written as its values."""
    tensor = torch.tensor([1.5, -2.0], requires_grad=True) * 2
    assert tensor.requires_grad
    assert bytes.fromhex(_golden()._hex(tensor)) == torch.tensor([3.0, -4.0], dtype=torch.float64).numpy().tobytes()
