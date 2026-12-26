"""The check that a built model runs in the precision its backend declares."""

from types import SimpleNamespace
from typing import Any

import pytest
from senselab_worker.faults import FaultClass, classification
from senselab_worker.precision import PrecisionMismatch, check_module, check_precision

pytestmark = pytest.mark.logic


class _Tensor:
    def __init__(self, dtype: str, floating: bool = True) -> None:
        self.dtype, self._floating = f"torch.{dtype}", floating

    def is_floating_point(self) -> bool:
        return self._floating


def _module(*tensors: _Tensor, **config: Any) -> Any:  # noqa: ANN401 - what a torch module is read by
    return SimpleNamespace(parameters=lambda: iter(tensors), config=SimpleNamespace(**config))


def test_the_declared_precision_passes_and_another_is_an_infrastructure_fault() -> None:
    """Dtypes are compared by name, `torch.` or not; another, a second or no dtype is the env's fault, not an item's."""
    check_precision(["torch.float32", "float32"], "float32", "m")
    for found in (["float16"], ["float32", "float16"], []):
        with pytest.raises(PrecisionMismatch, match="m runs in") as refused:
            check_precision(found, "float32", "m")
        assert classification(refused.value) == (FaultClass.INFRASTRUCTURE, False)


def test_a_module_is_read_by_its_floating_point_parameters() -> None:
    """Integer parameters have no precision; every floating-point one has the declared dtype."""
    check_module(_module(_Tensor("bfloat16"), _Tensor("int32", floating=False)), "bfloat16", "m")
    with pytest.raises(PrecisionMismatch, match="bfloat16, float32"):
        check_module(_module(_Tensor("bfloat16"), _Tensor("float32")), "bfloat16", "m")


def test_a_quantized_module_passes_only_where_its_precision_is_recorded() -> None:
    """A module whose config quantizes it is refused unless `quantized`, and a plain one is refused when it is."""
    plain, packed = _module(_Tensor("bfloat16")), _module(_Tensor("bfloat16"), quantization_config={"bits": 4})
    check_module(packed, "bfloat16", "m", quantized=True)
    with pytest.raises(PrecisionMismatch, match="is quantized"):
        check_module(packed, "bfloat16", "m")
    with pytest.raises(PrecisionMismatch, match="is not quantized"):
        check_module(plain, "bfloat16", "m", quantized=True)
