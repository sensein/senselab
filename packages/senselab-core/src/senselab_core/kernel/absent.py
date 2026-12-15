"""`Absent`: a value that is not there, and whether its cause lies in the content or in the environment (I-6)."""

from typing import ClassVar, Literal

from senselab_core.kernel._base import NonEmptyStr
from senselab_core.kernel.formats import FormatTag, Formatted

AbsentClass = Literal["content", "environment"]
"""`content`: the item cannot have the value, so the absence is a result and is reused. `environment`: the run could
not produce it now, so the absence is never served from the store."""

AbsentMode = Literal["propagate", "accept", "drop", "fill"]
"""What a task does with an `Absent` on an input port: complete absent without running (`propagate`, the default), take
it as the value (`accept`), take a combined value without its absent elements (`drop`), or take the port's fill
(`fill`)."""


class Absent(Formatted):
    """A value that is not there: `cause_class` says whether the content or the environment lacks it, `cause` why.

    `cause` is one of the vocabulary in `runtime/data/absent_causes.yaml`, which the runtime checks where an absence
    enters it. `source` names the node that produced it and is not part of the value's identity.
    """

    format: FormatTag = "absent@1.0"

    cause_class: AbsentClass
    cause: NonEmptyStr
    source: str | None = None

    digest_excluded: ClassVar[frozenset[str]] = frozenset({"source"})
    port_value: ClassVar[bool] = False


UNFITTED = Absent(cause_class="content", cause="unfitted")
"""The `Absent` of every job of a node that declares a fitted slice holding None."""
