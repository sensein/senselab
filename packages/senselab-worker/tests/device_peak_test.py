"""`torch_meter` reads CUDA only once the process has initialised it, and never touches the driver before."""

import sys
import types

import pytest
from senselab_worker.device_peak import cuda_in_use, torch_meter

pytestmark = pytest.mark.logic


class _Cuda:
    """A torch.cuda whose availability check would touch the driver: the meter must not call it."""

    def __init__(self, initialised: bool) -> None:
        self.initialised = initialised

    def is_initialized(self) -> bool:
        return self.initialised

    def is_available(self) -> bool:
        raise AssertionError("is_available initialises the CUDA driver and poisons a later fork")


def test_an_uninitialised_cuda_is_not_in_use_and_its_driver_is_never_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """With CUDA not initialised, the meter measures nothing and makes no call that would initialise it."""
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=_Cuda(initialised=False)))
    assert cuda_in_use() is None
    assert torch_meter(lambda: 3) == (3, None)
