"""Whether a value given for a param is of the kind its annotation takes: a number, a boolean or text."""

import numbers
import types
import typing
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Annotated, Any, Literal, Union

import numpy

SEQUENCES: tuple[object, ...] = (list, tuple)
MAPPINGS: tuple[object, ...] = (dict, Mapping, typing.Mapping)
UNIONS: tuple[object, ...] = (Union, types.UnionType)
"""The origins of the annotations a param's list, mapping and union may have."""

_BOOLEANS = (bool, numpy.bool_)
_KINDS: Mapping[object, tuple[tuple[type, ...], str]] = {
    bool: (_BOOLEANS, "True or False"),
    int: ((numbers.Number,), "an integer"),
    float: ((numbers.Number,), "a number"),
    str: ((str, bytes), "text"),
}
"""Per scalar type, the types of the values a param of it takes and what an error calls it."""


def _alternatives(t: object) -> list[object]:
    """Return the types a value of the annotation `t` may have: a union's members, without `Annotated`."""
    origin, args = typing.get_origin(t), typing.get_args(t)
    if origin is Annotated:
        return _alternatives(args[0])
    return [m for a in args for m in _alternatives(a)] if origin in UNIONS else [t]


def plain(value: Any) -> Any:  # noqa: ANN401 - whatever was given
    """Return `value` with every array, also inside a list or a mapping, as the list or number it holds."""
    if callable(tolist := getattr(value, "tolist", None)):
        return tolist()
    if type(value) in (list, tuple):
        return type(value)(map(plain, value))
    return {k: plain(v) for k, v in value.items()} if type(value) is dict else value


def wrong_kind(t: object, value: object) -> str | None:
    """Return where in `value` a scalar is of a kind its place in the annotation `t` does not take, else None.

    A place that takes no number and no boolean is judged for text it takes: a number or a boolean is refused. A list
    is given as a list or a tuple: a set has no order and a generator is read once.
    """
    options = _alternatives(t)
    if isinstance(value, (*_BOOLEANS, numbers.Number, str, bytes)):
        if _takes(options, value):
            return None
        numeric = any(option in (int, float) for option in options)
        quote = not isinstance(value, (str, bytes)) and any(map(_is_text, options)) and not numeric
        return f" takes {' or '.join(map(_named, options))}, got {value!r}{'; quote it to give text' * quote}"
    listed = any(typing.get_origin(option) in SEQUENCES for option in options)
    if listed and isinstance(value, Iterable) and not isinstance(value, (list, tuple, Mapping)):
        return f" takes a list, got a {type(value).__name__}"
    refusals = [_wrong_member(option, value) for option in options if _holds(option, value)]
    return refusals[0] if refusals and None not in refusals else None


def _takes(options: list[object], value: object) -> bool:
    """Whether one of `options` takes the scalar `value`, or none of them is a kind it is judged against."""
    boolean = isinstance(value, _BOOLEANS)
    judged = False
    for option in options:
        literals = _literals(option)
        if any(value == x and boolean == isinstance(x, bool) for x in literals):
            return True
        kinds, _ = _KINDS.get(str if _is_text(option) and not literals else option, ((), ""))
        if isinstance(value, kinds) and boolean == (option is bool):
            return True
        judged = judged or option in (bool, int, float) or any(isinstance(x, (int, float)) for x in literals)
        judged = judged or (_is_text(option) and not isinstance(value, (str, bytes)))
    return not judged


def _literals(option: object) -> tuple[object, ...]:
    return typing.get_args(option) if typing.get_origin(option) is Literal else ()


def _is_text(option: object) -> bool:
    """Whether `option` takes text: `str`, an enum of text or a literal text."""
    enum = isinstance(option, type) and issubclass(option, Enum) and all(isinstance(m.value, str) for m in option)
    return option is str or enum or any(isinstance(x, str) for x in _literals(option))


def _named(option: object) -> str:
    if literals := _literals(option):
        return " or ".join(map(repr, literals))
    return "None" if option is type(None) else _KINDS.get(option, ((), getattr(option, "__name__", str(option))))[1]


def _holds(option: object, value: object) -> bool:
    """Whether `option` is a list, tuple or mapping type and `value` such a value."""
    origin = typing.get_origin(option)
    return (origin in SEQUENCES and isinstance(value, (list, tuple))) or (
        origin in MAPPINGS and isinstance(value, Mapping)
    )


def _wrong_member(option: object, value: Any) -> str | None:  # noqa: ANN401 - a value `_holds` accepts
    args = typing.get_args(option)
    if isinstance(value, Mapping):
        members = [(key, args[1], member) for key, member in value.items()]
    elif typing.get_origin(option) is tuple and Ellipsis not in args:
        members = [(i, t, member) for i, (t, member) in enumerate(zip(args, value, strict=False))]
    else:
        members = [(i, args[0], member) for i, member in enumerate(value)]
    for key, t, member in members:
        refused = wrong_kind(t, member)
        if refused is not None:
            return f"[{key!r}]{refused}"
    return None
