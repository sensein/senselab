"""Declaration registry: task and backend specs, refusal of duplicates (P-37), the logical key builder."""

import copy
import re
import types
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Optional

import jsonschema
import numpy
import pytest
from pydantic import BaseModel, Field, ValidationError, create_model
from senselab_core.kernel._base import NonEmptyStr
from senselab_core.kernel.declare import (
    WHOLE_KEY,
    BackendParams,
    BackendSpec,
    DeclaredParams,
    DuplicateDeclaration,
    Env,
    InconsistentInputs,
    InputsAgree,
    NonCanonicalParams,
    ParamsOrdered,
    Registry,
    RetiredTask,
    ServerConfig,
    TaskParams,
    TaskSpec,
    UnknownTask,
    WrongInputs,
    backend,
    call_identity,
    check_canonical_params,
    declare_module,
    kernel_types,
    merged,
    task,
)
from senselab_core.kernel.identity import CallIdentity, ModelIdentity, ModelRef, ResolvedModel, UnpinnedModel
from senselab_core.kernel.media import Video
from senselab_core.kernel.offers import Fixed, Offers
from senselab_core.kernel.results import Annotation, Embedding, Metric, TextSpans
from senselab_core.kernel.schemas import SCHEMA_DIALECT, json_schema
from senselab_core.kernel.signals import Audio, RegularSeries, Text

COMMIT = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
AUDIO = "content:" + "a" * 64
SLICE = "profile:" + "b" * 64


class _Params(TaskParams):
    window: int = 3


class _Picks(TaskParams):
    kind: str = "a"
    picks: tuple[str, ...] | None = None


class _Steps(_Picks):
    step: float | None = None


class _Bounds(TaskParams):
    lo: int | None = None
    hi: int | None = None


def _task(**overrides: object) -> TaskSpec:
    fields: dict[str, Any] = {
        "name": "t.measure",
        "version": "1",
        "kind": "transform",
        "inputs": {"audio": "Audio"},
        "outputs": {"pitch": "Track"},
        "params": _Params,
    }
    fields.update(overrides)
    return TaskSpec(**fields)


def _backend(**overrides: object) -> BackendSpec:
    fields: dict[str, Any] = {
        "task": "t.measure",
        "name": "b",
        "version": "1",
        "stack": "fake",
        "env": Env.host(),
        "devices": ("cpu",),
        "batch_invariant": True,
        "worker": "senselab_worker.fake",
        "load_stub": {},
    }
    fields.update(overrides)
    return BackendSpec(**fields)


@pytest.mark.logic
@pytest.mark.parametrize("forms", [{"other": "m:f"}, {"audio": "m.f"}, {"audio": ":f"}, {"audio": "m:"}])
def test_input_forms_map_an_input_port_to_a_function(forms: dict[str, str]) -> None:
    """A form is a `module:function` of a declared input port; another port or spelling is refused."""
    assert dict(_task(input_forms={"audio": "m.n:f"}).input_forms) == {"audio": "m.n:f"}
    with pytest.raises(ValidationError, match="input_forms"):
        _task(input_forms=forms)


@pytest.mark.logic
def test_a_port_read_by_position_is_a_list_and_does_not_drop_its_absent_elements() -> None:
    """A `drop` before the port would move the later elements; the refusal says what to do. `accept` moves none."""
    lists = {"inputs": {"parts": "list[Audio]", "audio": "Audio"}, "by_position": ("parts",)}
    assert _task(**lists, absent={"parts": "accept"}).by_position == ("parts",)
    with pytest.raises(ValidationError, match=r"t\.measure: absent 'parts' is drop.*takes the absent value itself"):
        _task(**lists, absent={"parts": "drop"})
    for port in ("audio", "other"):
        with pytest.raises(ValidationError, match="by_position"):
            _task(**{**lists, "by_position": (port,)})


@pytest.mark.logic
def test_ports_of_the_same_rows_are_two_or_more_outputs_with_rows() -> None:
    """A port that is no output or whose type has no rows, or a single port, is refused."""
    outputs = {"faces": "Intervals", "embeddings": "EmbeddingRows", "note": "Annotation"}
    ports = ("faces", "embeddings")
    assert _task(outputs=outputs, same_rows=ports).same_rows == ports
    for wrong in (("faces",), ("faces", "note"), ("faces", "other")):
        with pytest.raises(ValidationError, match="same_rows"):
            _task(outputs=outputs, same_rows=wrong)


@pytest.mark.logic
def test_a_task_that_gives_rows_and_embeddings_says_whether_they_are_of_the_same_things() -> None:
    """Left out, it is refused with what to write; a task of only one of the two need not say."""
    outputs = {"faces": "Intervals", "embeddings": "EmbeddingRows"}
    with pytest.raises(ValidationError, match=r"t\.measure: .*'faces', 'embeddings'.*same_rows=\(\)"):
        _task(outputs=outputs)
    assert _task(outputs=outputs, same_rows=()).same_rows == ()
    assert [_task(outputs={p: k}).same_rows for p, k in outputs.items()] == [None, None]


@pytest.mark.logic
@pytest.mark.parametrize("counts", [{"": "what it says"}, {"cut_off": " "}])
def test_a_count_without_a_name_or_a_meaning_is_refused(counts: dict[str, str]) -> None:
    """A result's note would say nothing with it."""
    for field in ("reply_changes", "other_counts"):
        with pytest.raises(ValueError, match="no name or no meaning"):
            _task(**{field: counts})


@pytest.mark.logic
def test_tasks_of_one_signature_are_admitted() -> None:
    """Tasks of one kind and ports are distinct while their names differ: what a task does is not its signature."""
    registry = Registry()
    registry.add_task(_task())
    registry.add_task(_task(name="t.other"))
    assert [t.name for t in registry.tasks()] == ["t.measure", "t.other"]


@pytest.mark.logic
def test_duplicate_task_name_refused() -> None:
    """A task name is declared once."""
    registry = Registry()
    first = _task()
    registry.add_task(first)
    with pytest.raises(DuplicateDeclaration) as info:
        registry.add_task(_task(outputs={"other": "Track"}))
    assert info.value.existing is first


@pytest.mark.logic
def test_duplicate_backend_refused_per_task() -> None:
    """A backend name is declared once per task; the same name under another task is a different backend."""
    registry = Registry()
    registry.add_task(_task())
    registry.add_task(_task(name="t.other", kind="fit"))
    first = _backend()
    registry.add_backend(first)
    registry.add_backend(_backend(task="t.other"))
    with pytest.raises(DuplicateDeclaration, match="'b'") as info:
        registry.add_backend(_backend(version="2"))
    assert info.value.existing is first
    assert registry.backends("t.measure") == [first]


@pytest.mark.logic
def test_backend_of_an_undeclared_task_refused() -> None:
    """A backend implements a declared task; listing backends of an unknown task is an error, not empty."""
    registry = Registry()
    with pytest.raises(UnknownTask, match="t.measure"):
        registry.add_backend(_backend())
    with pytest.raises(UnknownTask):
        registry.backends("t.measure")


@pytest.mark.logic
def test_registries_are_independent() -> None:
    """A fresh registry starts empty whatever another holds."""
    a, b = Registry(), Registry()
    a.add_task(_task())
    assert b.tasks() == []


@pytest.mark.logic
@pytest.mark.parametrize("model", [_Params, create_model("_Beam", __base__=BackendParams, window=(int, 3))])
def test_unknown_param_suggests(model: type[BaseModel]) -> None:
    """Task and backend params forbid unknown keys and name the close match, or list the known keys."""
    with pytest.raises(ValidationError, match="'windw'.*did you mean 'window'"):
        model.model_validate({"windw": 4})
    with pytest.raises(ValidationError, match=r"'zzz'.*known: \['window'\]"):
        model.model_validate({"zzz": 4})
    assert model.model_validate({"window": 4}).window == 4  # type: ignore[attr-defined]


class _Profile(DeclaredParams):
    preset: str
    crf: int = Field(ge=0)
    note: str | None = None


class _Settings(DeclaredParams):
    threshold: float = Field(gt=0)
    fast: bool
    sizes: tuple[int, ...]
    profiles: dict[str, _Profile]
    inner: _Profile


PACKAGED = _Settings(
    threshold=0.5,
    fast=True,
    sizes=(1, 2),
    profiles={"a": _Profile(preset="slow", crf=1), "b": _Profile(preset="fast", crf=2, note="packaged")},
    inner=_Profile(preset="mid", crf=3),
)


class _Blocked(BackendParams):
    settings: _Settings = Field(default_factory=lambda: PACKAGED)
    required: _Profile | None = None


@pytest.mark.logic
@pytest.mark.parametrize(
    "given",
    [
        {},
        {"threshold": 0.5},
        {"inner": {"crf": 3}},
        {"profiles": {"b": {"crf": 2}}},
        PACKAGED.model_dump(),
        PACKAGED.model_dump(mode="json"),
    ],
)
def test_a_block_given_in_part_takes_the_rest_from_its_default(given: dict[str, Any]) -> None:
    """Naming defaults at any depth, giving the full block and giving nothing are the same params."""
    assert _Blocked.model_validate({"settings": given}) == _Blocked()


@pytest.mark.logic
def test_one_changed_value_of_a_block_leaves_the_others() -> None:
    """Mappings merge at any depth and a list replaces; the packaged default is not changed."""
    before = PACKAGED.model_dump()
    changed = _Blocked.model_validate({"settings": {"sizes": [9], "profiles": {"b": {"crf": 20}}}}).settings
    expected = PACKAGED.model_dump()
    expected["sizes"] = (9,)
    expected["profiles"]["b"]["crf"] = 20
    assert changed.model_dump() == expected
    assert PACKAGED.model_dump() == before


class _Asked(DeclaredParams):
    question: str
    kinds: tuple[str, ...]
    exceptions: tuple[str, ...] = ()


class _Asks(BackendParams):
    asked: _Asked = Field(
        default=_Asked(question="q", kinds=("a",), exceptions=("not b",)), json_schema_extra={WHOLE_KEY: True}
    )


@pytest.mark.logic
@pytest.mark.parametrize(
    "boxes",
    [
        numpy.array([[1, 2], [3, 4]]),
        numpy.array([[1.0, 2.0], [3.0, 4.0]], dtype=numpy.float32),
        [numpy.array([1, 2]), (numpy.int64(3), 4)],
    ],
)
def test_an_array_is_read_as_the_list_it_holds(boxes: Any) -> None:  # noqa: ANN401 - an array or a list of them
    """An array for a list, also inside a list or a mapping, gives the params of the same list."""
    assert _Kinds.model_validate({"boxes": boxes}) == _Kinds(boxes=((1, 2), (3, 4)))
    weights = {"a": numpy.array(2.0)}
    assert _Kinds.model_validate({"weights": weights}) == _Kinds(weights={"a": 2.0})


@pytest.mark.logic
def test_an_omitted_optional_member_takes_the_packaged_value() -> None:
    """A block filled from its default takes the packaged value of an optional member too."""
    found = _Blocked.model_validate({"settings": {"profiles": {"b": {"preset": "fast", "crf": 2}}}})
    assert found.settings.profiles["b"].note == "packaged"


@pytest.mark.logic
def test_a_block_declared_whole_takes_nothing_from_the_packaged_one() -> None:
    """An omitted optional member is the member's own default, as in an instance; a missing part is named."""
    given = {"question": "mine", "kinds": ("x",)}
    assert _Asks.model_validate({"asked": given}).asked == _Asked(**given)
    assert _Asks.model_validate({}).asked.exceptions == ("not b",)
    for part, missing in (({"question": "mine"}, ["kinds"]), ({}, ["kinds", "question"])):
        with pytest.raises(ValidationError) as raised:
            _Asks.model_validate({"asked": part})
        (error,) = raised.value.errors()
        assert f"asked is given whole or not at all; missing: {missing}" in error["msg"]
    with pytest.raises(ValidationError, match="unknown param 'kindz'.*did you mean 'kinds'"):
        _Asks.model_validate({"asked": {"question": "mine", "kindz": ()}})


@pytest.mark.logic
def test_merged_replaces_a_block_the_model_declares_whole() -> None:
    """With the params' model, layers of raw mappings keep a whole block whole, also inside another block."""
    base = {"asked": {"question": "q", "exceptions": ("not b",)}, "gain": {"x": 1}}
    top = {"asked": {"question": "mine"}, "gain": {"y": 2}}
    with pytest.raises(TypeError, match="model"):
        merged(base, top)  # type: ignore[call-arg]
    assert merged(base, top, model=_Asks) == {"asked": {"question": "mine"}, "gain": {"x": 1, "y": 2}}
    outer = create_model("_Outer", __base__=BackendParams, inner=(_Asks, _Asks()))
    assert merged({"inner": base}, {"inner": top}, model=outer)["inner"]["asked"] == {"question": "mine"}


@pytest.mark.logic
def test_nested_settings_are_optional_in_the_schema_but_in_a_whole_block() -> None:
    """The published schema takes and refuses what the params do."""
    registry = Registry()
    registry.add_task(_task())
    registry.add_backend(_backend(name="blocked", params=_Blocked))
    registry.add_backend(_backend(name="asks", params=_Asks))
    schemas = json_schema(registry.spec("t.measure"), registry)["backend_params"]
    cases: list[dict[str, Any]] = [{}, {"settings": {"profiles": {"b": {"crf": 1}}}}, {"settings": {}}]
    for taken in cases:
        jsonschema.validate(taken, schemas["blocked"])
        _Blocked.model_validate(taken)
    jsonschema.validate({"asked": {"question": "q", "kinds": ["a"]}}, schemas["asks"])
    for name, refused in (
        ("blocked", {"settings": {"inner": {"crv": 1}}}),
        ("blocked", {"required": {"crf": 1}}),
        ("asks", {"asked": {"question": "q"}}),
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(refused, schemas[name])


@pytest.mark.logic
def test_a_block_without_a_default_must_be_whole() -> None:
    """A block whose default is None has nothing to fill it from."""
    with pytest.raises(ValidationError, match=r"required\.preset\n\s+Field required"):
        _Blocked.model_validate({"required": {"crf": 1}})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "where", "name", "close", "known"),
    [
        ({"threshold_": 1}, "settings", "threshold_", "threshold", ["fast", "inner", "profiles", "sizes", "threshold"]),
        ({"inner": {"crv": 1}}, "settings.inner", "crv", "crf", ["crf", "note", "preset"]),
        ({"profiles": {"a": {"crv": 1}}}, "settings.profiles.a", "crv", "crf", ["crf", "note", "preset"]),
    ],
)
def test_an_unknown_name_in_a_block_is_refused(
    given: dict[str, Any], where: str, name: str, close: str, known: list[str]
) -> None:
    """The error gives the path, the closest name and every known one."""
    with pytest.raises(ValidationError) as raised:
        _Blocked.model_validate({"settings": given})
    (error,) = raised.value.errors()
    assert ".".join(map(str, error["loc"])) == where
    assert f"unknown param {name!r}" in error["msg"]
    assert f"did you mean {close!r}?" in error["msg"]
    assert f"known: {known}" in error["msg"]


@pytest.mark.logic
def test_merged_lays_one_mapping_over_another() -> None:
    """Mappings merge at any depth, a list or a None replaces, and neither argument changes."""
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 2, "c": 3}
    top = {"a": {"y": [9]}, "b": None, "d": {"z": 1}}
    before = copy.deepcopy((base, top))
    assert merged(base, top, model=None) == {"a": {"x": 1, "y": [9]}, "b": None, "c": 3, "d": {"z": 1}}
    assert (base, top) == before


class _Size(Enum):
    SMALL = "small"
    LARGE = "large"


class _Kinds(TaskParams):
    number: float = 1.0
    count: int | None = None
    flag: bool = False
    zero: Literal[0] = 0
    level: Literal["auto"] | float = "auto"
    text: str | float = 1.0
    language: str | None = None
    mode: Literal["yes", "no"] = "yes"
    size: _Size = _Size.SMALL
    boxes: tuple[tuple[int, int], ...] = ()
    weights: dict[str, float] = {}
    weights_in_order: tuple[float, ...] | None = None


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"number": True}, "takes a number, got True"),
        ({"number": numpy.bool_(True)}, "takes a number, got"),
        ({"number": "8000"}, "takes a number, got '8000'"),
        ({"number": b"8"}, "takes a number, got b'8'"),
        ({"count": True}, "takes an integer or None, got True"),
        ({"count": "2"}, "takes an integer or None, got '2'"),
        ({"flag": 1}, "takes True or False, got 1"),
        ({"flag": numpy.int64(1)}, "takes True or False, got"),
        ({"flag": 0.0}, "takes True or False, got 0.0"),
        ({"flag": "yes"}, "takes True or False, got 'yes'"),
        ({"zero": False}, "takes 0, got False"),
        ({"level": "8"}, "takes 'auto' or a number, got '8'"),
        ({"level": True}, "takes 'auto' or a number, got True"),
        ({"text": True}, "takes text or a number, got True"),
        ({"language": False}, "takes text or None, got False; quote it to give text"),
        ({"mode": False}, "takes 'yes' or 'no', got False; quote it to give text"),
        ({"size": False}, "got False; quote it to give text"),
        ({"boxes": [[1, 2], [3, "4"]]}, "[1][1] takes an integer, got '4'"),
        ({"weights": {"a": True}}, "['a'] takes a number, got True"),
        ({"weights_in_order": {True}}, "takes a list, got a set"),
        ({"weights_in_order": frozenset({1.0})}, "takes a list, got a frozenset"),
        ({"weights_in_order": (x for x in (True,))}, "takes a list, got a generator"),
        ({"boxes": [{1, 2}]}, "boxes[0] takes a list, got a set"),
        ({"boxes": numpy.array([[1, 2], [True, False]], dtype=object)}, "[1][0] takes an integer, got True"),
        ({"boxes": [numpy.array(["3", "4"])]}, "[0][0] takes an integer, got '3'"),
        ({"weights_in_order": numpy.array([True])}, "[0] takes a number, got True"),
        ({"language": 2.5351e23}, "takes text or None, got 2.5351e+23; quote it to give text"),
        ({"language": numpy.float64(2.0)}, "takes text or None, got 2.0; quote it to give text"),
        ({"mode": 5000.0}, "takes 'yes' or 'no', got 5000.0; quote it to give text"),
    ],
)
def test_a_value_of_the_wrong_kind_is_refused(given: dict[str, Any], message: str) -> None:
    """A boolean or text for a number, and anything else for a boolean, is refused naming path, value and kind."""
    with pytest.raises(ValidationError) as raised:
        _Kinds.model_validate(given)
    (error,) = raised.value.errors()
    assert error["loc"] == tuple(given)
    assert message in error["msg"]
    assert ("quote it" in error["msg"]) == ("quote it" in message)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ({"number": 2}, 2.0),
        ({"number": numpy.float32(2)}, 2.0),
        ({"count": 2.0}, 2),
        ({"count": numpy.int64(2)}, 2),
        ({"count": None}, None),
        ({"flag": True}, True),
        ({"zero": 0}, 0),
        ({"level": "auto"}, "auto"),
        ({"level": 2}, 2.0),
        ({"text": "8"}, "8"),
        ({"language": "no"}, "no"),
        ({"size": "large"}, _Size.LARGE),
        ({"boxes": [[1, 2]]}, ((1, 2),)),
        ({"weights": {"a": 1}}, {"a": 1.0}),
    ],
)
def test_a_value_of_the_right_kind_is_taken(given: dict[str, Any], kept: object) -> None:
    """An integer serves for a number, and a whole number for an integer."""
    (name,) = given
    found = getattr(_Kinds.model_validate(given), name)
    assert (type(found), found) == (type(kept), kept)


@pytest.mark.logic
@pytest.mark.parametrize("params", [dict, BaseModel, BackendParams])
def test_task_params_must_be_task_params(params: type) -> None:
    """A task's `params` is a `TaskParams` subclass."""
    with pytest.raises(ValidationError):
        _task(params=params)


@pytest.mark.logic
@pytest.mark.parametrize("params", [dict, BaseModel, TaskParams])
def test_backend_params_must_be_backend_params(params: type) -> None:
    """A backend's `params` is a `BackendParams` subclass; it defaults to `BackendParams` itself."""
    assert _backend().params is BackendParams
    with pytest.raises(ValidationError):
        _backend(params=params)


class _Beam(BackendParams):
    beam: int = 1


class _Chunk(BackendParams):
    chunk_s: float = 30.0


@pytest.mark.logic
def test_backend_params_validated_per_backend() -> None:
    """Each backend validates its own params; a knob of another backend of the task is refused."""
    registry = Registry()
    registry.add_task(_task())
    registry.add_backend(_backend(name="beam", params=_Beam))
    registry.add_backend(_backend(name="chunk", params=_Chunk))
    beam, chunk = registry.backends("t.measure")
    assert beam.params.model_validate({"beam": 4}) == _Beam(beam=4)
    with pytest.raises(ValidationError, match="'beam'.*known: \\['chunk_s'\\]"):
        chunk.params.model_validate({"beam": 4})
    with pytest.raises(NonCanonicalParams, match="_Generated.field"):
        registry.add_backend(
            _backend(name="bad", params=create_model("_Generated", __base__=BackendParams, field=(set[str], ...)))
        )
    assert [b.name for b in registry.backends("t.measure")] == ["beam", "chunk"]


@pytest.mark.logic
def test_server_backend_declares_its_engine_configuration_and_no_worker_sources() -> None:
    """`server` is declared by an `Env.server` backend and by no other, and a server backend places no sources."""
    server = ServerConfig(settings={"max_model_len": 1})
    assert _backend(env=Env.server("e"), server=server).server == server
    with pytest.raises(ValidationError, match="declares `server`"):
        _backend(env=Env.server("e"))
    with pytest.raises(ValidationError, match="declares `server`"):
        _backend(env=Env.isolated("e"), server=server)
    with pytest.raises(ValidationError, match="no worker sources"):
        _backend(
            env=Env.server("e"),
            server=server,
            worker_sources={"senselab_worker.fake": "x.py"},
            worker="senselab_worker.fake",
        )
    with pytest.raises(ValidationError):
        ServerConfig(settings=1)


@pytest.mark.logic
def test_env_kinds_replace_free_string() -> None:
    """`env` is an `Env` of kind host, isolated or server; a free string is refused."""
    assert (Env.host().kind, Env.host().name) == ("host", None)
    assert (Env.isolated("crisperwhisper").kind, Env.isolated("crisperwhisper").name) == ("isolated", "crisperwhisper")
    assert (Env.server("vllm").kind, Env.server("vllm").name) == ("server", "vllm")
    assert _backend(env=Env.isolated("e")).env == Env.isolated("e")
    for free in ("host", "isolated", "e"):
        with pytest.raises(ValidationError):
            _backend(env=free)
    for bad in (
        {"kind": "host", "name": "e"},
        {"kind": "isolated"},
        {"kind": "server", "name": None},
        {"kind": "venv", "name": "e"},
    ):
        with pytest.raises(ValidationError):
            Env.model_validate(bad)
    for name in ("", "../e", "a/b", "E", "-e"):
        with pytest.raises(ValidationError):
            Env.isolated(name)


def _declare_backend(registry: Registry, **overrides: object) -> type:
    fields: dict[str, Any] = {
        "name": "b",
        "version": "1",
        "task": "t.measure",
        "stack": "fake",
        "env": Env.host(),
        "devices": ["cpu"],
        "batch_invariant": True,
        "worker": "senselab_worker.fake",
        "load_stub": {},
        "registry": registry,
    }
    fields.update(overrides)
    fields = {k: v for k, v in fields.items() if v is not _ABSENT}

    @backend(**fields)
    class _B:
        pass

    return _B


_ABSENT = object()


@pytest.mark.logic
@pytest.mark.parametrize("missing", ["name", "version"])
def test_backend_requires_name_and_version(missing: str) -> None:
    """`@backend` and `BackendSpec` have no default name or version."""
    registry = Registry()
    registry.add_task(_task())
    with pytest.raises(TypeError, match=missing):
        _declare_backend(registry, **{missing: _ABSENT})
    with pytest.raises(ValidationError, match=missing):
        BackendSpec(**{k: v for k, v in _backend().model_dump().items() if k != missing})
    assert registry.backends("t.measure") == []


@pytest.mark.logic
def test_backend_decorator_declares_its_spec() -> None:
    """`@backend` registers the spec it builds and sets it on the class."""
    registry = Registry()
    registry.add_task(_task())
    cls = _declare_backend(
        registry, models=["org/m"], precision={"cpu": "float32"}, tunables={"dtype": ["float16", "int8"]}, params=_Beam
    )
    assert registry.backends("t.measure") == [cls.spec]  # type: ignore[attr-defined]
    assert cls.spec.models == ("org/m",)  # type: ignore[attr-defined]
    assert dict(cls.spec.tunables) == {"dtype": ("float16", "int8")}  # type: ignore[attr-defined]
    assert cls.spec.params is _Beam  # type: ignore[attr-defined]


@pytest.mark.logic
@pytest.mark.parametrize(
    "change,match",
    [
        ({"tunables": {"dtype": []}}, "dtype"),
        ({"worker": "senselab_worker/fake"}, "worker"),
        ({"output_affecting": ["batch_formation"]}, "batch-invariant"),
    ],
    ids=["empty_tunable", "worker_not_a_module", "invariant_yet_batch_affecting"],
)
def test_backend_declaration_refused(change: dict[str, Any], match: str) -> None:
    """A tunable with no values, a worker that is not a module name, and contradictory batching are refused."""
    registry = Registry()
    registry.add_task(_task())
    with pytest.raises(ValidationError, match=match):
        _declare_backend(registry, **change)
    assert registry.backends("t.measure") == []


@pytest.mark.logic
def test_task_decorator_declares_its_spec() -> None:
    """`@task` reads `Params`, `inputs` and `outputs` from the class, registers the spec and sets it on the class."""
    registry = Registry()

    @task(name="t.embed", version="2", kind="transform", registry=registry)
    class _Embed:
        Params = _Params
        inputs = {"audio": Audio}
        outputs = {"embedding": Embedding}

    @task(name="t.label", version="1", kind="transform", registry=registry)
    class _Label:
        inputs = {"audio": Audio}
        outputs = {"label": Annotation}

    assert registry.tasks() == [_Embed.spec, _Label.spec]  # type: ignore[attr-defined]
    assert (_Embed.spec.params, _Label.spec.params) == (_Params, TaskParams)  # type: ignore[attr-defined]


@pytest.mark.logic
def test_task_ports_may_name_protocols() -> None:
    """A port may name a port protocol, which `kernel_types` lists by name."""
    registry = Registry()

    @task(name="t.pii", version="1", kind="transform", registry=registry)
    class _Pii:
        inputs = {"text": Text, "series": RegularSeries}
        outputs: dict[str, type] = {"spans": TextSpans, "metric": Metric}

    assert _Pii.spec.inputs == {"text": "Text", "series": "RegularSeries"}  # type: ignore[attr-defined]
    assert {"Text", "RegularSeries"} <= kernel_types().keys()


@pytest.mark.logic
def test_an_input_of_a_type_or_none_may_be_left_out() -> None:
    """`T | None` declares a port of type `T` that a call may leave out or give None; the schema does not require it."""
    registry = Registry()

    @task(name="t.floored", version="1", kind="transform", registry=registry)
    class _Floored:
        inputs = {"series": RegularSeries, "floor": RegularSeries | None}
        outputs = {"metric": Metric}

    spec = _Floored.spec  # type: ignore[attr-defined]
    assert (spec.inputs["floor"], spec.optional) == ("RegularSeries", ("floor",))
    assert spec.given({"series": 1, "floor": None}) == spec.given({"series": 1}) == {"series": 1}
    assert spec.given({"series": 1, "floor": 0}) == {"series": 1, "floor": 0}
    for given, ports in (({"floor": 0}, ["series"]), ({"series": 1, "level": None}, ["level"])):
        with pytest.raises(WrongInputs, match=r"takes inputs \['series'\], and \['floor'\] may be left out") as refused:
            spec.given(given)
        assert refused.value.ports == ports
    assert json_schema(spec, registry)["inputs"]["required"] == ["series"]


@pytest.mark.logic
@pytest.mark.parametrize(
    "inputs",
    [{"floor": Audio | None, "series": Audio}, {"series": Audio | None}, {"series": Audio, "f": Audio | Video}],
)
def test_an_optional_input_follows_one_that_every_call_gives(inputs: dict[str, object]) -> None:
    """An optional input before a required one, a task of optional ones alone and any other union are refused."""
    with pytest.raises((ValueError, TypeError)):
        task(name="t.bad", version="1", kind="transform", registry=Registry())(
            type("_Bad", (), {"inputs": inputs, "outputs": {"metric": Metric}})
        )


@pytest.mark.logic
def test_task_ports_may_name_lists_of_kernel_types() -> None:
    """A port may name `list[T]` of a kernel value type, so a gather feeds a declared task; nested lists are refused."""
    registry = Registry()

    @task(name="t.pool", version="1", kind="transform", registry=registry)
    class _Pool:
        inputs = {"embeddings": list[Embedding]}
        outputs = {"pooled": Embedding}

    assert _Pool.spec.inputs == {"embeddings": "list[Embedding]"}  # type: ignore[attr-defined]
    for bad in (list[int], list[list[Embedding]], list):
        with pytest.raises(TypeError, match="embeddings"):
            task(name="t.bad", version="1", kind="transform")(
                type("_T", (), {"inputs": {"embeddings": bad}, "outputs": {"e": Embedding}})
            )


@pytest.mark.logic
@pytest.mark.parametrize(
    "ports",
    [
        {"inputs": {"audio": "Audio"}},
        {"inputs": {"audio": int}},
        {"inputs": None},
        {"inputs": {"env": Env}},
        {"inputs": {"spec": BackendSpec}},
        {"inputs": {"spec": TaskSpec}},
        {"inputs": {"key": CallIdentity}},
    ],
    ids=["name", "plain", "missing", "env", "backend_spec", "task_spec", "call_identity"],
)
def test_task_ports_are_kernel_value_types(ports: dict[str, Any]) -> None:
    """Ports map to kernel value types; a type name, a plain type, a declaration or a key is refused."""
    registry = Registry()
    body = {"outputs": {"e": Embedding}, **{k: v for k, v in ports.items() if v is not None}}
    with pytest.raises(TypeError, match="inputs"):
        task(name="t", version="1", kind="transform", registry=registry)(type("_T", (), body))
    assert registry.tasks() == []


@pytest.mark.logic
def test_output_affecting_names_only_key_components() -> None:
    """A backend may declare only batch formation and chunk grid output-affecting (ADR-002)."""
    assert _backend(output_affecting=frozenset({"chunk_grid"})).output_affecting == ("chunk_grid",)
    both = ("chunk_grid", "batch_formation", "chunk_grid")
    assert _backend(output_affecting=both, batch_invariant=False).output_affecting == ("batch_formation", "chunk_grid")
    with pytest.raises(ValidationError, match="batch_size"):
        _backend(output_affecting=frozenset({"batch_size"}))


@pytest.mark.logic
def test_call_identity_carries_the_declarations() -> None:
    """The call identity carries the declared task and backend identities and the params' JSON, and no input."""
    key = call_identity(
        _task(),
        _backend(),
        backend_params=BackendParams(),
        params=_Params(window=5),
        profile_slices={"p": SLICE},
    )
    assert (key.task, key.task_version, key.backend, key.backend_version, key.model) == (
        "t.measure",
        "1",
        "b",
        "1",
        None,
    )
    assert dict(key.params) == {"window": 5}
    assert dict(key.profile_slices) == {"p": SLICE}
    assert (key.batch_formation, key.chunk_grid) == (None, None)


class _Other(BaseModel):
    window: int = 3


@pytest.mark.logic
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"params": _Other()}, "_Params"),
    ],
    ids=["params_of_another_model"],
)
def test_call_identity_refuses_a_call_off_the_declaration(kwargs: dict[str, Any], match: str) -> None:
    """Params must be the task's model."""
    with pytest.raises(ValueError, match=match):
        call_identity(_task(), _backend(), backend_params=BackendParams(), **kwargs)


@pytest.mark.logic
def test_call_identity_keys_backend_params() -> None:
    """Backend params enter the key; params of another backend's model are refused."""
    backend = _backend(params=_Beam)
    call: dict[str, Any] = {"params": _Params()}
    default = call_identity(_task(), backend, backend_params=_Beam(), **call)
    assert dict(default.backend_params) == {"beam": 1}
    assert call_identity(_task(), backend, backend_params=_Beam(beam=2), **call).digest() != default.digest()
    with pytest.raises(ValueError, match="_Beam"):
        call_identity(_task(), backend, backend_params=BackendParams(), **call)


@pytest.mark.logic
@pytest.mark.parametrize(
    "declared,given,match",
    [((), {"chunk_grid": "g"}, "does not declare chunk_grid"), (("chunk_grid",), {}, "declares chunk_grid")],
    ids=["undeclared_given", "declared_missing"],
)
def test_call_identity_takes_an_output_affecting_component_exactly_when_declared(
    declared: tuple[str, ...], given: dict[str, Any], match: str
) -> None:
    """A batch formation or chunk grid is keyed only when declared, and must be given when it is."""
    with pytest.raises(ValueError, match=match):
        call_identity(
            _task(),
            _backend(output_affecting=declared),
            backend_params=BackendParams(),
            params=_Params(),
            **given,
        )


@pytest.mark.logic
def test_call_identity_refuses_a_backend_of_another_task() -> None:
    """The backend must implement the task."""
    with pytest.raises(ValueError, match="t.other"):
        call_identity(_task(), _backend(task="t.other"), backend_params=BackendParams(), params=_Params())


@pytest.mark.logic
def test_call_identity_puts_the_pinned_model_identity_into_the_key() -> None:
    """`call_identity` takes a resolved model and keys its identity; an unpinned one is refused."""
    model = ResolvedModel(ref=ModelRef.parse("org/name@main"), identity=COMMIT)
    key = call_identity(_task(), _backend(), backend_params=BackendParams(), params=_Params(), model=model)
    assert key.model == ModelIdentity(id="org/name", identity=COMMIT)
    unpinned = ResolvedModel(ref=ModelRef.parse("local:/m"), identity="/m", unresolved_reason="not hashed")
    with pytest.raises(UnpinnedModel):
        call_identity(
            _task(),
            _backend(),
            backend_params=BackendParams(),
            params=_Params(),
            model=unpinned,
        )


class _Colour(str, Enum):
    RED = "red"


class _Mode(Enum):
    A = "a"


class _Level(Enum):
    LOW = 1


class _Inner(TaskParams):
    n: int = 1


class _Plain(BaseModel):
    n: int = 1


_CANONICAL: list[object] = [
    int,
    float,
    str,
    bool,
    type(None),
    Literal["a", 1, None, True],
    _Colour,
    _Mode,
    list[int],
    tuple[int, ...],
    tuple[int, str],
    dict[str, float],
    Mapping[str, list[str]],
    int | None,
    Optional[str],  # noqa: UP045
    Annotated[int, Field(ge=0)],
    NonEmptyStr,
    _Inner,
]

_NON_CANONICAL: list[object] = [
    set[str],
    frozenset[int],
    Decimal,
    datetime,
    date,
    time,
    timedelta,
    Path,
    bytes,
    complex,
    Any,
    object,
    list,
    dict,
    dict[int, str],
    Literal[b"x"],
    _Level,
    _Plain,
]


def _wrappers() -> list[tuple[str, Callable[[Any], Any]]]:
    def nested(t: Any) -> Any:  # noqa: ANN401
        return create_model("_Nested", __base__=TaskParams, v=(t, ...))

    return [
        ("bare", lambda t: t),
        ("list", lambda t: list[t]),  # type: ignore[valid-type]
        ("tuple", lambda t: tuple[t, ...]),  # type: ignore[valid-type]
        ("pair", lambda t: tuple[int, t]),  # type: ignore[valid-type]
        ("dict", lambda t: dict[str, t]),  # type: ignore[valid-type]
        ("mapping", lambda t: Mapping[str, t]),  # type: ignore[valid-type]
        ("optional", lambda t: t | None),
        ("annotated", lambda t: Annotated[t, "meta"]),
        ("nested", nested),
    ]


def _params_with(annotation: object) -> type[BaseModel]:
    return create_model("_Generated", __base__=TaskParams, field=(annotation, ...))


@pytest.mark.logic
@pytest.mark.parametrize("wrap", [w for _, w in _wrappers()], ids=[n for n, _ in _wrappers()])
@pytest.mark.parametrize("annotation", _CANONICAL, ids=repr)
def test_canonical_param_types_are_admitted(annotation: object, wrap: Callable[[Any], Any]) -> None:
    """Every canonical type, in every container position, passes the registry-time check."""
    check_canonical_params(_params_with(wrap(annotation)))


@pytest.mark.logic
@pytest.mark.parametrize("wrap", [w for _, w in _wrappers()], ids=[n for n, _ in _wrappers()])
@pytest.mark.parametrize("annotation", _NON_CANONICAL, ids=repr)
def test_registry_refuses_non_canonical_param_types(annotation: object, wrap: Callable[[Any], Any]) -> None:
    """A type with no single canonical JSON form is refused wherever it sits, naming the field."""
    registry = Registry()
    with pytest.raises(NonCanonicalParams, match="_Generated.field"):
        registry.add_task(_task(params=_params_with(wrap(annotation))))
    assert registry.tasks() == []
    assert issubclass(NonCanonicalParams, TypeError)


class _Rich(TaskParams):
    language: str | None = None
    timestamps: Literal["word", "segment", "none"] = "word"
    colour: _Colour = _Colour.RED
    window: Annotated[int, Field(ge=1)] = 3
    pair: tuple[int, str] = (1, "a")
    weights: dict[str, float] = {}
    weights_in_order: tuple[float, ...] | None = None
    inner: _Inner = _Inner()


def _schemas(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [document["inputs"], document["params"], document["outputs"], *document["backend_params"].values()]


@pytest.mark.contract
def test_schema_validates_2020_12() -> None:
    """Every generated schema names and validates under the 2020-12 metaschema, and checks instances as declared."""
    from senselab_core.runtime.fake_backend import ECHO  # noqa: PLC0415 - importing it registers fake.echo

    registry = Registry()
    spec = _task(name="t.rich", params=_Rich, inputs={"audio": "Audio", "other": "Audio"})
    registry.add_task(spec)
    registry.add_backend(_backend(task="t.rich", name="beam", params=_Beam))
    registry.add_backend(_backend(task="t.rich", name="plain"))
    documents = [json_schema(spec, registry), json_schema(ECHO)]
    assert set(documents[0]["backend_params"]) == {"beam", "plain"}
    for schema in [s for d in documents for s in _schemas(d)]:
        assert schema["$schema"] == SCHEMA_DIALECT == "https://json-schema.org/draft/2020-12/schema"
        jsonschema.Draft202012Validator.check_schema(schema)
    params = jsonschema.Draft202012Validator(documents[0]["params"])
    assert params.is_valid(_Rich().model_dump(mode="json"))
    assert not params.is_valid({"timestamps": "char"})
    assert not params.is_valid({"windw": 3})
    beam = jsonschema.Draft202012Validator(documents[0]["backend_params"]["beam"])
    assert beam.is_valid({"beam": 2}) and not beam.is_valid({"chunk_s": 1.0})
    inputs = jsonschema.Draft202012Validator(documents[0]["inputs"])
    assert documents[0]["inputs"]["properties"] == {"audio": {"title": "Audio"}, "other": {"title": "Audio"}}
    assert not inputs.is_valid({"audio": "x"}) and not inputs.is_valid({"audio": "x", "other": "y", "z": "w"})


@pytest.mark.logic
def test_constraints_name_declared_ports_and_params_and_are_checked_as_data() -> None:
    """A constraint naming no declared port or param is refused; the declared ones refuse what contradicts them."""
    with pytest.raises(ValidationError, match="does not declare"):
        _task(constraints=(InputsAgree(ports=("audio", "other"), property="clock_id"),))
    with pytest.raises(ValidationError, match="does not declare"):
        _task(constraints=(ParamsOrdered(low="window", high="missing"),))
    spec = _task(
        inputs={"audio": "Audio", "other": "Audio"},
        params=_Bounds,
        constraints=(
            InputsAgree(ports=("audio", "other"), property="sampling_rate"),
            InputsAgree(ports=("audio", "other"), property="clock_id"),
            ParamsOrdered(low="lo", high="hi"),
        ),
    )
    spec.check_inputs({"audio": SimpleNamespace(sampling_rate=1), "other": SimpleNamespace(sampling_rate=1)})
    with pytest.raises(InconsistentInputs, match="differ in sampling_rate"):
        spec.check_inputs({"audio": SimpleNamespace(sampling_rate=1), "other": SimpleNamespace(sampling_rate=2)})
    spec.check_params(_Bounds(lo=1, hi=2))
    spec.check_params(_Bounds(lo=3))
    with pytest.raises(InconsistentInputs, match="exceeds"):
        spec.check_params(_Bounds(lo=3, hi=2))
    assert TaskSpec.model_validate(spec.model_dump()) == spec


@pytest.mark.logic
def test_a_replaced_name_is_refused_naming_its_replacement() -> None:
    """A name a task declares it replaces is no task: looking it up raises `RetiredTask` naming the replacement."""
    registry = Registry()
    registry.add_task(_task(), replaces=("measure",))
    for lookup in (registry.spec, registry.backends):
        with pytest.raises(RetiredTask, match="'measure'.*'t.measure'") as info:
            lookup("measure")
        assert isinstance(info.value, UnknownTask)
        assert info.value.replacement == "t.measure"
    assert registry.replacement("measure") == "t.measure"
    assert registry.replacement("t.measure") is None
    with pytest.raises(DuplicateDeclaration, match="'measure'"):
        registry.add_task(_task(name="measure", kind="fit"))
    with pytest.raises(DuplicateDeclaration, match="'t.measure'"):
        registry.add_task(_task(name="t.other", kind="fit"), replaces=("t.measure",))
    copy = Registry()
    copy.restore(registry.snapshot())
    assert copy.replacement("measure") == "t.measure"


@pytest.mark.logic
def test_the_task_decorator_declares_what_it_replaces() -> None:
    """`task(replaces=...)` reaches the registry through `registry=` and through `declare_module`."""
    registry = Registry()

    @task(name="t.renamed", version="1", kind="transform", replaces=("old",), registry=registry)
    class Renamed:
        inputs = {"audio": Audio}
        outputs = {"text": Text}

    assert registry.replacement("old") == "t.renamed"
    module = types.ModuleType("declared_elsewhere")
    Renamed.__module__ = module.__name__
    module.Renamed = Renamed  # type: ignore[attr-defined]
    other = Registry()
    declare_module(other, module)
    assert other.replacement("old") == "t.renamed"


@pytest.mark.logic
def test_backend_supports_names_task_params_and_reports_unsupported_values() -> None:
    """`supports` maps a task param to the values a backend takes; another value is named, a non-param refused."""
    registry = Registry()
    registry.add_task(_task())
    capped = _backend(supports={"window": (3,)})
    registry.add_backend(capped)
    assert capped.unsupported(_Params()) == []
    assert capped.unsupported(_Params(window=5)) == ["window=5 (supports 3)"]
    with pytest.raises(ValueError, match="'b2'.*'hop'"):
        registry.add_backend(_backend(name="b2", supports={"hop": (1,)}))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("supports", "refusal"),
    [
        ({"window": ("3",)}, "window='3', not a value of window"),
        ({"window": (3.0,)}, "window=3.0, not a value of window"),
        ({"window": (True,)}, "window=True, not a value of window"),
        ({"window": (4,)}, "leaves out the default window=3"),
    ],
    ids=["str", "float", "bool", "default_left_out"],
)
def test_backend_supports_values_are_typed_values_of_the_param_and_keep_its_default(
    supports: dict[str, tuple[object, ...]], refusal: str
) -> None:
    """A supported value must validate strictly as the param's type, and the param's default must be supported."""
    registry = Registry()
    registry.add_task(_task())
    with pytest.raises(ValueError, match=re.escape(refusal)):
        registry.add_backend(_backend(supports=supports))
    registry.add_backend(_backend(supports={"window": (1, 3)}))
    capped = registry.backends("t.measure")[0]
    assert capped.unsupported(_Params(window=1)) == []
    assert capped.unsupported(_Params.model_construct(window=True)) == ["window=True (supports 1, 3)"]


@pytest.mark.logic
def test_backend_offers_the_values_a_subset_param_may_hold_per_selecting_param() -> None:
    """`offers` lists, per value of `by`, what `param` may hold; one outside it is named, a non-param refused."""
    registry = Registry()
    registry.add_task(_task(params=_Picks))
    offering = _backend(offers=Offers(param="picks", by="kind", values={"a": ("x", "y"), "b": ("z",)}))
    registry.add_backend(offering)
    assert offering.unsupported(_Picks()) == []
    assert offering.unsupported(_Picks(picks=("y", "x"))) == []
    assert offering.unsupported(_Picks(kind="b", picks=("z",))) == []
    assert offering.unsupported(_Picks(picks=("x", "q", "z"))) == ["picks=['q', 'z'] (kind='a' offers x, y)"]
    assert offering.unsupported(_Picks(kind="c", picks=("x",))) == ["picks=['x'] (kind='c' offers nothing)"]
    for bad in (
        Offers(param="nope", by="kind", values={"a": ("x",)}),
        Offers(param="picks", by="nope", values={"a": ("x",)}),
    ):
        with pytest.raises(ValueError, match="offers"):
            registry.add_backend(_backend(name="b2", offers=bad))


@pytest.mark.logic
def test_offers_fixed_values_refuse_a_param_only_where_a_listed_name_is_chosen() -> None:
    """A `Fixed` entry limits `param` to its values when `picks` holds, or is None for, one of its names."""
    fixed = Fixed(names=("x",), param="step", values=(None,), reason="x steps at a fixed 10 ms")
    registry = Registry()
    registry.add_task(_task(params=_Steps))
    offering = _backend(offers=Offers(param="picks", by="kind", values={"a": ("x", "y"), "b": ("y",)}, fixed=(fixed,)))
    registry.add_backend(offering)
    assert offering.unsupported(_Steps(picks=("y",), step=0.5)) == []
    assert offering.unsupported(_Steps(kind="b", step=0.5)) == []
    assert offering.unsupported(_Steps(picks=("x", "y"))) == []
    assert offering.unsupported(_Steps(picks=("x",), step=0.5)) == ["step=0.5 (x steps at a fixed 10 ms)"]
    assert offering.unsupported(_Steps(step=0.5)) == ["step=0.5 (x steps at a fixed 10 ms)"]
    for bad in (
        Fixed(names=("x",), param="nope", values=(None,), reason="r"),
        Fixed(names=("q",), param="step", values=(None,), reason="r"),
    ):
        with pytest.raises(ValueError, match="offers on|fixed values"):
            registry.add_backend(
                _backend(name="b2", offers=Offers(param="picks", by="kind", values={"a": ("x",)}, fixed=(bad,)))
            )


@pytest.mark.logic
def test_a_task_cannot_replace_itself_and_lists_what_it_retired() -> None:
    """`replaces` never names the task itself; `retired` lists the names a task replaced."""
    registry = Registry()
    with pytest.raises(ValueError, match="cannot replace itself"):
        registry.add_task(_task(), replaces=("t.measure",))
    registry.add_task(_task(), replaces=("measure", "old_measure"))
    assert registry.retired("t.measure") == ("measure", "old_measure")
    assert registry.retired("t.other") == ()


@pytest.mark.logic
def test_the_registry_records_the_module_that_declared_each_task_and_backend() -> None:
    """`declare_module` and the decorators' `registry=` record the declaring module; a snapshot carries it."""
    module = types.ModuleType("declaring_module")

    @task(name="t.measure", version="1", kind="transform")
    class Measure:
        inputs = {"audio": Audio}
        outputs = {"text": Text}

    scratch = Registry()
    scratch.add_task(_task())
    for cls in (Measure, _declare_backend(scratch)):
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)
    registry = Registry()
    declare_module(registry, module)
    assert registry.module("t.measure") == registry.module("t.measure", "b") == "declaring_module"
    copy = Registry()
    copy.restore(registry.snapshot())
    assert copy.module("t.measure", "b") == "declaring_module"
    direct = Registry()
    direct.add_task(_task())
    assert direct.module("t.measure") is None
    _declare_backend(direct)
    assert direct.module("t.measure", "b") == __name__


@pytest.mark.logic
@pytest.mark.parametrize("bad", ["/abs.yaml", "../up.yaml", "data/../x.yaml", "data\\x.yaml", "data/", ""])
def test_data_sources_are_relative_file_paths(bad: str) -> None:
    """`data_sources` names files under the declaring package; an absolute, escaping or empty path is refused."""
    with pytest.raises(ValidationError, match="data_sources"):
        _backend(data_sources=(bad,))
    with pytest.raises(ValidationError, match="data_sources"):
        _task(data_sources=(bad,))


@pytest.mark.logic
def test_a_declaration_carries_its_data_sources() -> None:
    """The task decorator and a backend spec hold the packaged files they read."""
    assert _backend(data_sources=("data/b.yaml",)).data_sources == ("data/b.yaml",)
    registry = Registry()

    @task(name="t.data", version="1", kind="transform", data_sources=("data/a.yaml",), registry=registry)
    class Data:
        inputs = {"audio": Audio}
        outputs = {"text": Text}

    assert registry.spec("t.data").data_sources == ("data/a.yaml",)


@pytest.mark.logic
@pytest.mark.parametrize("ports", [{"outputs": {"_notes": "Track"}}, {"inputs": {"_audio": "Audio"}}])
def test_a_port_name_starting_with_an_underscore_is_reserved_and_refused_at_declaration(ports: dict[str, Any]) -> None:
    """Names with a leading underscore are the runtime's (`_fault`), so a task cannot declare a port of one."""
    with pytest.raises(ValidationError, match="reserved"):
        _task(**ports)
    assert _task() is not None


@pytest.mark.logic
def test_a_backend_declares_the_variables_its_worker_is_launched_with() -> None:
    """`launch_variables` are environment variables of the worker's process; a name that is not one is refused."""
    spec = _backend(env=Env.isolated("e"), launch_variables={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    assert dict(spec.launch_variables) == {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    for bad in ({"lower": "x"}, {"A-B": "x"}, {"": "x"}):
        with pytest.raises(ValidationError, match="launch_variables"):
            _backend(env=Env.isolated("e"), launch_variables=bad)


@pytest.mark.logic
@pytest.mark.parametrize(
    "name",
    [
        "PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "PYTHONSAFEPATH",
        "PYTHONNOUSERSITE",
        "CONDA_PREFIX",
        "VIRTUAL_ENV",
    ],
)
def test_a_backend_cannot_declare_a_variable_that_undoes_the_workers_isolation(name: str) -> None:
    """The interpreter's path, the loader's search and the isolation flags are never a backend's to set."""
    with pytest.raises(ValidationError, match="launch_variables"):
        _backend(env=Env.isolated("e"), launch_variables={name: "x"})
