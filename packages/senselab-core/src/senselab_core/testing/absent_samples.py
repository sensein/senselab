"""Samples of the absence types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.absent import Absent
from senselab_core.runtime.execution.absence import AbsentCauses

Register = Callable[..., None]


def register_absent_samples(register: Register) -> None:
    """Register samples of `Absent` and `AbsentCauses` with `register` (`values.register_samples`)."""
    register(
        Absent,
        lambda: [
            Absent(cause_class="content", cause="unfitted", source="node/1"),
            Absent(cause_class="environment", cause="awaiting-review"),
        ],
        invalid_updates=[{"cause_class": "other"}, {"cause": ""}],
    )
    register(
        AbsentCauses,
        lambda: [
            AbsentCauses(content=("a", "b"), environment=("c",)),
            AbsentCauses(content=("e",), environment=("a", "d")),
        ],
        invalid_updates=[
            {"content": ("a", "a")},
            {"environment": ("a:b",)},
            {"content": ("a", "c", "d")},
            {"content": ("",)},
        ],
    )
