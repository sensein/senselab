"""What a pipeline's function handles while it is written: outputs without a value, `each` and `gather`."""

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
    """Return the declared port type of a Python type.

    Raises:
        LookupError: no port type is `kind`.
    """
    if typing.get_origin(kind) is list:
        return f"list[{port_name(typing.get_args(kind)[0])}]"
    found = next((n for n, t in {**kernel_types(), **SCALARS}.items() if t is kind), None)
    if found is None:
        raise LookupError(f"no input or output of a tool has the type {kind}")
    return found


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
    """Python that needs a value which a pipeline has only when it runs."""


class StepPropertyError(StepValueError, AttributeError):
    """A property of a value which a pipeline has only when it runs."""


def _refused(self: "Unknown", *_: object) -> NoReturn:
    raise StepValueError(
        f"{self!r} has no value while a pipeline is written; "
        "use route(...) to choose on it, or each(...) to run a tool on each item of it"
    )


class Unknown:
    """A value known only when the pipeline runs: Python that needs it is refused, and a tool's call takes it."""

    __hash__ = object.__hash__

    def __str__(self) -> str:
        """Return what the value is, so that `print` shows it."""
        return repr(self)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - it never returns
        """Refuse a property of the value."""
        if name.startswith("_"):
            raise AttributeError(name)
        raise StepPropertyError(
            f"{self!r}: its {name!r} is not known while a pipeline is written; "
            f"give the value to a tool that reads it, or make {name!r} a setting of the pipeline"
        )


for _name in (
    *(
        "bool",
        "format",
        "len",
        "iter",
        "contains",
        "getitem",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "int",
        "float",
        "neg",
        "abs",
    ),
    *(f"{side}{op}" for op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and", "or") for side in "_r"),
):
    setattr(Unknown, f"__{_name.removeprefix('_')}__", _refused)


@dataclass(frozen=True, eq=False, repr=False)
class StepValue(Unknown):
    """An input of the pipeline, or an output of a step (`<step>.<output>`): pydra's lazy value and its name.

    `optional` names the input that may be left out, when the value is one.
    """

    lazy: Any
    name: str
    optional: str | None = None

    def __repr__(self) -> str:
        """Return what the value is and its name."""
        return f"a step's output ({self.name})" if "." in self.name else f"the input {self.name!r}"


@dataclass(frozen=True, eq=False, repr=False)
class Marked(Unknown):
    """A value to be read in another way than whole: `each` or `gather`, by the entity `key` if any."""

    value: object
    how: str
    key: str | None = None

    def __repr__(self) -> str:
        """Return the mark and what it is on."""
        return f"{self.how} of {self.value!r}"


def each(values: object) -> Any:  # noqa: ANN401 - `Marked`, given in place of an input's type
    """DRAFT: run the tool or the pipeline that is given this once for each item of the list `values`."""
    return Marked(values, "each")


def gather(values: object, *, by: str | None = None) -> Any:  # noqa: ANN401 - `Marked`, as `each`
    """DRAFT: read as one list what a step gave for each item (`each`) of a recording.

    With `by`, such as `by="participant"`, read as one list what it gave for all recordings of the same participant.
    """
    return Marked(values, "gather", by)


class Outputs(Unknown):
    """The outputs of a step or of a pipeline while a pipeline is written: `out.<name>` can be given to a tool."""

    def __init__(self, name: str, values: Mapping[str, Any]) -> None:
        """Hold the value of each output of `name`."""
        self._name, self._values = name, dict(values)

    def __repr__(self) -> str:
        """Return the name and its outputs."""
        return f"all that {self._name} gave ({', '.join(f'.{output}' for output in self._values)})"

    def __getattr__(self, output: str) -> Any:  # noqa: ANN401 - a `StepValue`
        """Return output `output`."""
        if output.startswith("_"):
            raise AttributeError(output)
        if output not in self._values:
            near = closest(output, self._values)
            hint = f"; did you mean {near[0]!r}?" if near else ""
            raise AttributeError(f"{self._name} has no output {output!r}; it has {sorted(self._values)}{hint}")
        return self._values[output]
