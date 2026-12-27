"""The JSON form of a value keeps each array's number type, so it reads back as the same value (#978)."""

import json
import math
import operator
from typing import Any

import jsonschema
import numpy
import pytest
from senselab_core.kernel._base import Frozen, as_label_array
from senselab_core.kernel.content import content_identity, input_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.results import Embedding, EmbeddingRows, Events, Intervals, TextSpans, Trials
from senselab_core.kernel.signals import Audio, Recording, RegularGroup
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, json_form, wire_form
from senselab_core.runtime import audio_io
from senselab_core.runtime.call import InputMismatch, bind_input, bind_shared
from senselab_core.testing.values import samples_of

WIRE_TYPES: list[type[Frozen]] = sorted(WIRE_FORMATS.values(), key=operator.attrgetter("__name__"))
BYTES = IdentityPolicy(name="bytes")
by_type = pytest.mark.parametrize("cls", WIRE_TYPES, ids=operator.attrgetter("__name__"))


def _spans(times: list[int]) -> Intervals:
    held = numpy.array(times, dtype=numpy.int64)
    return Intervals(start_ns=held, end_ns=held, label=held.astype(str), clock_id="c", time_step_ns=1)


EDGES: list[Frozen] = [
    Audio.from_array(numpy.array([0.1, -0.0, 1 / 3], dtype=numpy.float32), 16_000),
    Embedding(vector=numpy.array([0.1, 1e-45, 3.4e38], dtype=">f4"), space="s"),
    Embedding(vector=numpy.array([0.1, 65504], dtype=numpy.float16), space="s"),
    Embedding(vector=numpy.array([1, 255], dtype=numpy.uint8), space="s"),
    Embedding(vector=numpy.array([2**64 - 1], dtype=numpy.uint64), space="s"),
    EmbeddingRows(vectors=numpy.zeros((0, 4), dtype=numpy.float32), missing=(), space="s"),
    EmbeddingRows(vectors=numpy.array([[1, 2], [numpy.nan] * 2], dtype=">f4"), missing=(None, "too-short"), space="s"),
    Trials(
        first=numpy.zeros((0, 3), numpy.float32),
        second=numpy.zeros((0, 3), numpy.float32),
        same=numpy.zeros(0, bool),
        space="s",
    ),
    _spans([]),
    _spans([0, 2**53 + 1, 2**63 - 1]),
    Events(time_ns=[1, 2], label=numpy.array([True, False]), value=None, clock_id="c", time_step_ns=1),
    TextSpans(text="content:" + "0" * 64, length=4, start=[0], end=[1], label=["NaN"], score=None),
]


def _values(cls: type[Frozen]) -> list[Frozen]:
    return [*samples_of(cls), *(v for v in EDGES if type(v) is cls)]


def _read(value: object) -> Any:  # noqa: ANN401 - the JSON document of the value
    return json.loads(json.dumps(json_form(value, audio_io.READER), allow_nan=False))


@pytest.mark.logic
def test_the_edges_are_of_types_with_a_wire_form() -> None:
    """Each edge value is tested below under its own type."""
    assert {type(v) for v in EDGES} <= set(WIRE_TYPES)


@pytest.mark.contract
@by_type
def test_a_value_read_from_its_json_form_has_its_content_identity(cls: type[Frozen]) -> None:
    """The JSON of each value of each wire type reads back as a value of one content identity with it."""
    for value in _values(cls):
        back = from_wire_form(_read(value))
        if isinstance(value, Recording | RegularGroup):
            assert content_identity(back, BYTES) == content_identity(
                from_wire_form(wire_form(value, audio_io.READER)), BYTES
            )
        else:
            assert content_identity(back, BYTES) == content_identity(value, BYTES) and back == value


@pytest.mark.contract
@pytest.mark.parametrize(
    "cls", [t for t in WIRE_TYPES if t.__name__ in kernel_types()], ids=operator.attrgetter("__name__")
)
def test_a_value_and_its_json_form_are_one_input(cls: type[Frozen]) -> None:
    """A value given to a port of its type, and its JSON form given there, have one identity."""
    bound = 0
    for value in _values(cls):
        try:
            identity = bind_input("x", cls.__name__, value)[0]
        except ValueError:
            continue  # a sample that no input may be, such as an absence of an unknown cause
        assert bind_input("x", cls.__name__, _read(value))[0] == identity
        bound += 1
    assert bound


def _bare(form: object, value: object, path: str = "") -> list[str]:
    """Return the paths where `value`, a wire form, holds an array and `form` no array with its number type."""
    if isinstance(value, numpy.ndarray):
        kept = isinstance(form, dict) and form["dtype"] == value.dtype.str and form["shape"] == list(value.shape)
        return [] if kept else [path]
    if isinstance(value, dict):
        assert isinstance(form, dict) and set(form) == set(value)
        return [p for k, v in value.items() for p in _bare(form[k], v, f"{path}.{k}")]
    if isinstance(value, list | tuple):
        assert isinstance(form, list) and len(form) == len(value)
        return [p for i, (f, v) in enumerate(zip(form, value, strict=True)) for p in _bare(f, v, f"{path}[{i}]")]
    return []


@pytest.mark.contract
@by_type
def test_no_array_is_written_as_a_bare_list(cls: type[Frozen]) -> None:
    """Every array of every value of every wire type is written with its number type and shape."""
    for value in _values(cls):
        assert _bare(json_form(value, audio_io.READER), wire_form(value, audio_io.READER)) == []


@pytest.mark.contract
@by_type
def test_the_json_form_fits_the_schema_of_its_type(cls: type[Frozen]) -> None:
    """The JSON Schema of a type admits the JSON form of its values."""
    schema = cls.model_json_schema()
    for value in _values(cls):
        form = _read(value)
        if "format" not in cls.model_fields:
            del form["format"]
        jsonschema.validate(form, schema)


@pytest.mark.logic
def test_a_wire_form_and_a_list_of_values_are_written_as_the_values_are() -> None:
    """A run's output, held as a wire form, and a list of values are written as each value is."""
    one, two = samples_of(Embedding)[:2]
    assert json_form(wire_form(one)) == json_form(one) and json_form([one, two]) == [json_form(one), json_form(two)]


@pytest.mark.logic
def test_a_bare_list_is_read_as_64_bit_numbers_under_its_own_key() -> None:
    """A list written by hand is read as before: numpy's default number type, so not the key of a float32 value."""
    value = Embedding(vector=numpy.array([0.5, 1.0], dtype=numpy.float32), space="s")
    bare = {**wire_form(value), "vector": [0.5, 1.0]}
    wide = Embedding(vector=numpy.array([0.5, 1.0]), space="s")
    assert bind_input("x", "Embedding", bare)[0] == input_identity(wide) != input_identity(value)


@pytest.mark.logic
def test_a_broadcast_list_of_json_forms_is_bound_as_its_values() -> None:
    """A list broadcast in JSON form has the identity of the list of its values, also when an array holds a NaN."""
    rows = [v for v in EDGES if isinstance(v, EmbeddingRows)]
    given, values = (bind_shared("x", "list[EmbeddingRows]", v) for v in (_read(rows), rows))
    assert given[0] == values[0] and given[1] == values[1]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"dtype": "float99"}, "no numpy dtype"),
        ({"dtype": ","}, "no numpy dtype"),
        ({"dtype": ",("}, "no numpy dtype"),
        ({"dtype": "O"}, "no JSON form"),
        ({"dtype": "<c8"}, "no JSON form"),
        ({"shape": [3]}, "has not the shape"),
        ({"shape": [2.0]}, "has not the shape"),
        ({"shape": ["a"]}, "has not the shape"),
        ({"shape": [True], "values": [1.0]}, "has not the shape"),
        ({"shape": [-1]}, "has not the shape"),
        ({"shape": [-1, -2]}, "has not the shape"),
        ({"values": [10**400, 1.0]}, "does not fit float64"),
        ({"values": [2**53 + 1, 1.0]}, "does not fit float64"),
        ({"dtype": "<f4", "values": [1e300, 1.0]}, "does not fit float32"),
        ({"dtype": "<f4", "values": [2**1000, 1.0]}, "does not fit float32"),
        ({"shape": 2}, "are lists"),
        ({"values": [[0.5, 1.0]]}, "list values"),
        ({"values": ["half", 1.0]}, "str values"),
        ({"values": [True, 1.0]}, "bool values"),
        ({"dtype": "<i8"}, "float values"),
        ({"dtype": "|u1", "values": [1, 256]}, "does not fit uint8"),
        ({"values": ["Infinity", 1.0]}, "infinite"),
    ],
)
def test_an_array_form_that_is_not_one_is_refused(change: dict[str, object], said: str) -> None:
    """A form whose dtype, shape and values do not agree is refused with what is wrong, not read as other numbers."""
    form = _read(Embedding(vector=numpy.array([0.5, 1.0]), space="s"))
    form["vector"] |= change
    with pytest.raises(InputMismatch, match=said):
        bind_input("x", "Embedding", form)


@pytest.mark.logic
def test_numbers_json_lacks_are_written_as_text() -> None:
    """A NaN in an array is written as text, so the document is JSON to every reader."""
    form = _read(next(v for v in EDGES if isinstance(v, EmbeddingRows) and len(v.missing)))
    assert form["vectors"] == {"dtype": "<f4", "shape": [2, 2], "values": [1.0, 2.0, "NaN", "NaN"]}
    assert math.isnan(from_wire_form(form).vectors[1, 0])  # type: ignore[attr-defined]


@pytest.mark.logic
@pytest.mark.parametrize("last", ["b", "b\0"])
def test_a_label_that_ends_in_a_nul_is_refused(last: str) -> None:
    """Numpy drops a NUL at the end of a text, so a list or JSON form that has one is refused, not read as another."""
    given = ["a\0c", last]
    form = {"dtype": "<U3", "shape": [2], "values": given}
    for value in (given, form):
        if last.endswith("\0"):
            with pytest.raises(ValueError, match="strip it, or pass a numpy array"):
                as_label_array(value)
        else:
            assert as_label_array(value).tolist() == given
    held, stripped = as_label_array(numpy.array(given)), as_label_array([x.rstrip("\0") for x in given])
    assert (held.dtype, held.tobytes()) == (stripped.dtype, stripped.tobytes())
