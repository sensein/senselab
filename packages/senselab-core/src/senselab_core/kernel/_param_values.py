"""Values of task params as a declaration lists them: their types, when two are the same and which a param takes."""

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, PlainSerializer, TypeAdapter, ValidationError

from senselab_core.kernel._base import FrozenMapping

ParamValue = bool | int | float | str | None


def non_empty(name: str, values: tuple[ParamValue, ...]) -> tuple[ParamValue, ...]:
    """Return the `values` declared for `name`; refuse none."""
    if not values:
        raise ValueError(f"{name!r} declares no values")
    return values


ParamValues = Annotated[
    Mapping[str, tuple[ParamValue, ...]],
    AfterValidator(lambda v: FrozenMapping({k: non_empty(k, x) for k, x in v.items()})),
    PlainSerializer(dict),
]
"""A read-only mapping of task param name to values of it, at least one each."""


def same(a: object, b: object) -> bool:
    """Whether `a` and `b` are the same value of the same type (so `1`, `1.0` and `True` differ)."""
    return type(a) is type(b) and a == b


def one_of(value: object, values: tuple[ParamValue, ...]) -> bool:
    """Whether `value` is the `same` as one of `values`."""
    return any(same(value, v) for v in values)


def check_values(says: str, declared: Mapping[str, tuple[ParamValue, ...]], task: str, params: type[BaseModel]) -> None:
    """Refuse a name in `declared` that `params` of `task` lacks, or a value it does not take; `says` starts the error.

    Raises:
        ValueError: `says`, then the names or the value.
    """
    unknown = sorted(set(declared) - set(params.model_fields))
    if unknown:
        raise ValueError(f"{says} {unknown}, not params of {task!r}")
    for name, values in declared.items():
        adapter: TypeAdapter[Any] = TypeAdapter(params.model_fields[name].annotation)
        for value in values:
            try:
                taken = adapter.validate_python(value, strict=True)
            except ValidationError:
                taken = None
            if not same(taken, value):
                raise ValueError(f"{says} {name}={value!r}, not a value of {name}")
