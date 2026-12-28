"""Types and marks of function pipelines: port types, `each` and `gather`, and a step's outputs."""

import inspect
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NoReturn

from senselab_core.kernel._base import closest
from senselab_core.kernel.declare import kernel_types, list_item
from senselab_core.vendor.pydra.utils.typing import TypeParser

SCALARS = {"bool": bool, "str": str, "json": Any, "sha256": str}
"""The declared port types that are not kernel types."""


def port_type(declared: str) -> Any:  # noqa: ANN401 - a type
    """Return the Python type of a declared port type."""
    item = list_item(declared)
    return list[port_type(item)] if item is not None else {**kernel_types(), **SCALARS}[declared]  # type: ignore[misc]


def port_name(kind: Any) -> str:  # noqa: ANN401 - a type
    """Return the declared port type of a Python type."""
    if typing.get_origin(kind) is list:
        return f"list[{port_name(typing.get_args(kind)[0])}]"
    return next(n for n, t in {**kernel_types(), **SCALARS}.items() if t is kind)


class PortParser(TypeParser):  # type: ignore[misc]  # pydra is untyped
    """pydra's check of a connection, with a protocol satisfied by its members.

    pydra asks `issubclass`, which refuses a protocol whose members are not all methods, even for itself.
    """

    @classmethod
    def is_subclass(cls, klass: Any, candidates: Any, any_ok: bool = False) -> bool:  # noqa: ANN401, FBT001, FBT002
        """Return pydra's answer, or for one protocol whether `klass` has its members."""
        if not getattr(candidates, "_is_protocol", False) or not inspect.isclass(klass):
            return typing.cast(bool, super().is_subclass(klass, candidates, any_ok))
        wanted = [b for b in candidates.__mro__ if getattr(b, "_is_protocol", False) and b is not typing.Protocol]
        members = {n for b in wanted for n in (*vars(b), *getattr(b, "__annotations__", {})) if not n.startswith("_")}
        fields = {n for b in klass.__mro__ for n in vars(b).get("__annotations__", {})}
        return klass is candidates or all(n in fields or hasattr(klass, n) for n in members)


class StepValueError(ValueError):
    """Python that needs the value of a step's output while a pipeline is written."""


class StepValue:
    """A step's output while a pipeline is written: its lazy value, with no value of its own.

    Reading it as a value (`bool`, `len`, iteration, comparison, arithmetic) refuses, saying to use `route`
    or `each`; a tool call takes it as a connection instead.
    """

    def __init__(self, lazy: Any, step: str, port: str) -> None:  # noqa: ANN401 - a pydra lazy value
        """Hold the lazy value of `port` of step `step`."""
        self._lazy, self._step, self._port = lazy, step, port

    __hash__ = object.__hash__

    @property
    def lazy(self) -> Any:  # noqa: ANN401 - a pydra lazy value
        """The lazy value of the step's output."""
        return self._lazy

    def _refused(self) -> NoReturn:
        raise StepValueError(
            f"a step's output ({self._step}.{self._port}) has no value while a pipeline is written; "
            "use route(...) to choose on it, or each(...) to run a tool on each item of it"
        )

    def __bool__(self) -> bool:
        """Refuse: a step's output has no truth value while a pipeline is written."""
        return self._refused()

    def __len__(self) -> int:
        """Refuse: a step's output has no length while a pipeline is written."""
        return self._refused()

    def __iter__(self) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be iterated while a pipeline is written."""
        return self._refused()

    def __getitem__(self, key: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be indexed while a pipeline is written."""
        return self._refused()

    def __eq__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __ne__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __lt__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __le__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __gt__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __ge__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot be compared while a pipeline is written."""
        return self._refused()

    def __add__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __radd__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __sub__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __rsub__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __mul__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __rmul__(self, other: object) -> Any:  # noqa: ANN401
        """Refuse: a step's output cannot take part in arithmetic while a pipeline is written."""
        return self._refused()

    def __repr__(self) -> str:
        """Return the step and port the value comes from."""
        return f"<step {self._step}.{self._port}>"


def unwrap(value: Any) -> Any:  # noqa: ANN401
    """Return `value` with each `StepValue` replaced by its lazy value, in lists and marks too."""
    if isinstance(value, StepValue):
        return value.lazy
    if isinstance(value, Marked):
        return Marked(unwrap(value.value), value.how, value.key)
    if isinstance(value, list):
        return [unwrap(v) for v in value]
    return value


@dataclass(frozen=True)
class Marked:
    """A value read in another way than whole: `each` of a list, `gather` of every element's, `gather` by entity."""

    value: Any
    how: str
    key: str | None = None


def each(values: object) -> Marked:
    """Run the tool that reads this once for each item of the list `values`."""
    return Marked(values, "each")


def gather(values: object, *, by: str | None = None) -> Marked:
    """Read as one list what a step gave for each item (`each`), or, with `by`, for each value of an entity."""
    return Marked(values, "gather", by)


@dataclass(frozen=True)
class Recordings:
    """A pipeline's `list[T]` input: the recordings of a dataset, read by `each`."""

    port: str
    lazy: Any


class Outputs:
    """The outputs of a step while a pipeline is written: `out.<port>`, a `StepValue` of pydra's lazy value."""

    def __init__(self, name: str, ports: Mapping[str, Any]) -> None:
        """Hold the lazy value of each port of step `name`."""
        self._name, self._ports = name, dict(ports)

    def __getattr__(self, port: str) -> StepValue:
        """Return the `StepValue` of `port`."""
        if port.startswith("_"):
            raise AttributeError(port)
        if port not in self._ports:
            near = closest(port, self._ports)
            raise AttributeError(f"{self._name} has no output {port!r}; it has {sorted(self._ports)}. Closest: {near}")
        return StepValue(self._ports[port], self._name, port)
