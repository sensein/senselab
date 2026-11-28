"""`Absent`: a typed absence with a cause class, and the `absent` modes a task declares for its input ports."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, TaskSpec, kernel_types, task
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, wire_form

SOURCES = st.none() | st.text()


@pytest.mark.logic
@given(first=SOURCES, second=SOURCES)
def test_absent_digest_ignores_source(first: str | None, second: str | None) -> None:
    """Two absences of one class and cause are equal whatever node produced them, and `source` still reads back."""
    a = Absent(cause_class="content", cause="unfitted", source=first)
    b = Absent(cause_class="content", cause="unfitted", source=second)
    assert a == b
    assert a.canonical_digest() == b.canonical_digest()
    assert (a.source, b.source) == (first, second)


@pytest.mark.logic
def test_class_and_cause_are_in_the_digest() -> None:
    """A different cause or a different class is a different value."""
    base = Absent(cause_class="content", cause="unfitted")
    assert base != Absent(cause_class="content", cause="no-speech")
    assert base != Absent(cause_class="environment", cause="unfitted")


@pytest.mark.logic
@pytest.mark.parametrize("update", [{"cause_class": "other"}, {"cause": ""}, {"format": "absent@2.0"}, {"x": 1}])
def test_a_malformed_absent_is_refused(update: dict[str, object]) -> None:
    """An unknown class, an empty cause, another major format or an undeclared field does not validate."""
    fields = {"cause_class": "content", "cause": "unfitted"} | update
    with pytest.raises(ValidationError):
        Absent.model_validate(fields)


@pytest.mark.logic
def test_absent_round_trips_its_wire_form() -> None:
    """`Absent` has a registered wire format, which reads back the class, cause and source."""
    a = Absent(cause_class="environment", cause="awaiting-review", source="node/3")
    form = wire_form(a)
    assert form["format"] == "absent@1.0"
    assert "absent@1.0" in WIRE_FORMATS
    back = from_wire_form(form)
    assert isinstance(back, Absent)
    assert (back.cause_class, back.cause, back.source) == ("environment", "awaiting-review", "node/3")


@pytest.mark.logic
def test_no_port_names_absent() -> None:
    """An absence is carried by any port, so no port declares it as its type."""
    assert "Absent" not in kernel_types()


class _Params(TaskParams):
    fill_audio: float = 0.0


def _spec(absent: dict[str, str], params: type[TaskParams] = TaskParams) -> TaskSpec:
    return TaskSpec.model_validate(
        {
            "name": "t.absent",
            "version": "1",
            "kind": "transform",
            "inputs": {"audio": "Audio", "text": "PlainText"},
            "outputs": {"v": "Metric"},
            "params": params,
            "absent": absent,
        }
    )


@pytest.mark.logic
def test_a_task_declares_the_ports_that_do_not_propagate() -> None:
    """`@task(absent=...)` sets the spec's modes; a task that declares none propagates on every port."""

    @task(name="t.a", version="1", kind="transform", absent={"audio": "accept"})
    class Declared:
        inputs = {"audio": Audio}
        outputs = {"v": Audio}

    @task(name="t.b", version="1", kind="transform")
    class Plain:
        inputs = {"audio": Audio}
        outputs = {"v": Audio}

    assert dict(Declared.spec.absent) == {"audio": "accept"}  # type: ignore[attr-defined]
    assert dict(Plain.spec.absent) == {}  # type: ignore[attr-defined]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("absent", "message"),
    [
        ({"missing": "accept"}, "missing"),
        ({"audio": "propagate"}, "propagate"),
        ({"audio": "ignore"}, r"absent\.audio"),
    ],
)
def test_absent_modes_name_declared_inputs_and_a_non_default_mode(absent: dict[str, str], message: str) -> None:
    """An entry names an input port and a mode other than the default."""
    with pytest.raises(ValidationError, match=message):
        _spec(absent)


@pytest.mark.logic
def test_fill_mode_requires_fill_param() -> None:
    """A `fill` port names its value in the params as `fill_<port>`; a spec without that field is refused."""
    with pytest.raises(ValidationError, match="fill_audio"):
        _spec({"audio": "fill"})
    assert dict(_spec({"audio": "fill"}, _Params).absent) == {"audio": "fill"}
