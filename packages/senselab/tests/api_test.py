"""The generated task API, `describe` and `models`: drift, calls run on a warm pool, schemas, discovery, errors."""

import importlib.util
import inspect
import json
import operator
import os
import pickle
import pkgutil
import platform
import re
import subprocess
import sys
from collections.abc import Iterator
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal, cast

import jsonschema
import numpy
import pytest
import senselab_core.runtime.fake_backend as fake
from pydantic import Field
from senselab._api.call import ERROR_CODES, ApiError, ConfiguredTask, api_error, callable_names
from senselab._api.describe import JSON_FORM, LIST_FORM, PORT_FORMS, describe, models, tasks, validate
from senselab._api.modules import DECLARATION_MODULES
from senselab._api.packaged import CATALOGUE, register
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import (
    REGISTRY,
    BackendSpec,
    Env,
    Registry,
    RetiredTask,
    TaskParams,
    TaskSpec,
    declare_module,
    kernel_types,
    list_item,
)
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.identity import TEXT_IDENTITY_FORMS, ModelRef
from senselab_core.kernel.results import TextSpans, Transcript
from senselab_core.kernel.signals import Audio, PlainText, RegularRecording
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import (
    Packaged,
    Result,
    TaskCall,
    bind_input,
    input_binding,
    packaged,
    takes,
    use_packaged,
)
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.calls import CallFailed, call
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.workers import WorkerLoadFailed
from senselab_core.runtime.licenses import backend_license, packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.vllm_server import AttestationMismatch, VllmStartError
from senselab_core.runtime.worker_client import ProtocolMismatch, WorkerOOMKilled, WorkerTimeout
from senselab_core.testing.contracts import probe_params
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.wire_inputs import WIRE_INPUTS
from senselab_core.testing.workers import mit_lock_records

import senselab

_AUDIO = Audio.from_array(numpy.zeros((1, 8), dtype=numpy.float32), 16000)
ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = ROOT / "scripts" / "generate_task_api.py"
_spec = importlib.util.spec_from_file_location("generate_task_api", _SCRIPT)
assert _spec and _spec.loader
generator = importlib.util.module_from_spec(_spec)
sys.modules["generate_task_api"] = generator
_spec.loader.exec_module(generator)


class Colour(Enum):
    """A param enum."""

    RED = "red"
    BLUE = "blue"


class RichParams(TaskParams):
    """Params of every kind the generator renders."""

    language: str | None = None
    timestamps: Literal["word", "segment", "none"] = "word"
    colour: Colour = Colour.RED
    colours: tuple[Colour, ...] = (Colour.RED, Colour.BLUE)
    window: Annotated[int, Field(ge=1)] = 3
    pair: tuple[int, str] = (1, "a")
    weights: dict[str, float] = {}
    required: int


def _registry() -> Registry:
    registry = Registry()
    registry.add_task(
        TaskSpec(
            name="speech.embed",
            version="2",
            kind="transform",
            inputs={"audio": "Audio"},
            outputs={"embedding": "Embedding"},
            params=RichParams,
        )
    )
    registry.add_task(
        TaskSpec(
            name="speech.fit_space",
            version="1",
            kind="fit",
            inputs={"first": "Audio", "second": "Audio"},
            outputs={"events": "Events"},
            params=TaskParams,
        )
    )
    for name, stack, devices, supports in (
        ("a", "ct2", ("cuda", "cpu"), {}),
        ("b", "onnx", ("cpu",), {"timestamps": ("word",)}),
    ):
        registry.add_backend(
            BackendSpec(
                task="speech.embed",
                name=name,
                version="1",
                stack=stack,
                env=Env.host(),
                devices=devices,
                batch_invariant=True,
                worker="senselab_worker.fake",
                load_stub={},
                supports=supports,
            )
        )
    return registry


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """The module generated from `_registry()`, imported, its classes bound to that registry."""
    registry = _registry()
    path = tmp_path_factory.mktemp("generated") / "generated_api.py"
    path.write_text(generator.render(registry))
    spec = importlib.util.spec_from_file_location("generated_api", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["generated_api"] = module
    spec.loader.exec_module(module)
    for name in module.__all__:
        for each in vars(getattr(module, name)).values():
            if inspect.isclass(each) and issubclass(each, ConfiguredTask):
                each.registry = registry
    return module


def _check(output: Path) -> int:
    """Run `--check` over `output` in a fresh interpreter, whose registry holds only the declared tasks."""
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), "--check", "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return done.returncode


@pytest.mark.contract
def test_generated_api_has_no_drift(tmp_path: Path) -> None:
    """The committed module is what the generator writes now; an edit to it is drift."""
    assert _check(generator.OUTPUT) == 0
    edited = tmp_path / "generated.py"
    edited.write_text(generator.OUTPUT.read_text() + "\nEXTRA = 1\n")
    assert _check(edited) == 1
    assert _check(tmp_path / "missing.py") == 1


@pytest.mark.contract
def test_generated_module_of_a_task_is_current(tmp_path: Path) -> None:
    """A module rendered from a registry with tasks is accepted for that registry, and refused once edited."""
    registry = _registry()
    output = tmp_path / "generated.py"
    output.write_text(generator.render(registry))
    assert generator.is_current(registry, output)
    output.write_text(output.read_text().replace('name = "speech.embed"', 'name = "speech.other"'))
    assert not generator.is_current(registry, output)
    assert not generator.is_current(Registry(), output)


@pytest.mark.contract
def test_generated_source_is_formatter_stable(generated: ModuleType) -> None:
    """The generated source is already in ruff's format, so a formatting hook never makes it drift."""
    if importlib.util.find_spec("ruff") is None:
        pytest.skip("ruff is not installed")
    source = Path(str(generated.__file__)).read_text()
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "--stdin-filename", "generated.py", "-"],
        input=source,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    """Every env is the running interpreter: the declared test seam of the fake stack; nothing is built."""
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


TOY_CATALOGUE = Catalogue.load(
    """
format: catalogue@3.0
entries:
- id: toyorg/embedder
  revision: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
  tasks: [speech.embed]
  backends: [a, b]
  stacks: [ct2, onnx]
  default_for: [speech.embed]
  license:
    expression: CC-BY-NC-4.0
    source: toy card
    verified: {date: 2026-11-01, how: hf-card}
    gated: true
"""
)


@pytest.fixture
def fake_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The executor reads the toy catalogue, opens every env as this interpreter and stores under `tmp_path`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path))
    previous = use_packaged(Packaged(TOY_CATALOGUE, _this_interpreter, lock_records=mit_lock_records))
    yield
    use_packaged(previous)


def _echo_namespace() -> dict[str, Any]:
    registry = Registry()
    registry.add_task(fake.ECHO)
    namespace: dict[str, Any] = {}
    exec(compile(generator.render(registry), "generated_echo", "exec"), namespace)  # noqa: S102 - generated here
    root = namespace[fake.ECHO.name.split(".")[0]]
    return {name: getattr(root, name) for name in vars(root) if not name.startswith("__")}


@pytest.mark.logic
@pytest.mark.parametrize("port", ["_audio_Listen", "_x"])
def test_a_port_starting_with_underscore_is_refused_naming_it(port: str) -> None:
    """A port starting with `_` could shadow a class alias inside its task function, so a declaration refuses it."""
    with pytest.raises(ValueError, match=re.escape(f"reserved, got ['{port}']")):
        fake.ECHO.model_copy(update={"name": "audio.listen", "inputs": {port: "json"}})


@pytest.mark.contract
def test_namespace_packages_list_their_tasks_and_hold_no_module_of_a_task_name() -> None:
    """Each namespace package's `__all__` and `dir()` are its generated tasks; no submodule is named like one."""
    from senselab._api import generated  # noqa: PLC0415

    for root in generated.__all__:
        package = getattr(senselab, root)
        expected = sorted(n for n in vars(getattr(generated, root)) if not n.startswith("_"))
        assert package.__all__ == expected and set(expected) <= set(dir(package)), root
        submodules = {m.name for m in pkgutil.iter_modules(package.__path__)}
        assert not submodules & set(expected), (root, sorted(submodules & set(expected)))


@pytest.mark.logic
def test_a_port_named_like_its_namespace_does_not_shadow_the_class() -> None:
    """`audio.listen(audio)` calls `audio.Listen`, though its port `audio` hides the namespace inside the function."""
    registry = Registry()
    registry.add_task(fake.ECHO.model_copy(update={"name": "audio.listen", "inputs": {"audio": "json"}}))
    namespace: dict[str, Any] = {}
    exec(compile(generator.render(registry), "generated_listen", "exec"), namespace)  # noqa: S102 - generated here
    seen: list[Any] = []

    class Recorder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            seen.append((args, kwargs))

        def __call__(self, *inputs: object) -> str:
            seen.append(inputs)
            return "ran"

    namespace["_audio_Listen"] = Recorder
    assert namespace["audio"].listen({"v": 1}, salt="s") == "ran"
    assert seen[-1] == ({"v": 1},) and seen[0][1]["salt"] == "s"


@pytest.mark.logic
def test_function_equals_configured_call(fake_stack: None) -> None:  # noqa: ARG001 - the fixture's effect
    """`echo(x, **params)` is exactly `Echo(**params)(x)`, which is `calls.call(Echo(**params).call(x))`."""
    namespace = _echo_namespace()
    echo, cls = namespace["echo"], namespace["Echo"]
    configured = cls(salt="s")
    assert isinstance(configured.call({"x": 1}), TaskCall)
    result = echo({"x": 1}, salt="s")
    assert isinstance(result, Result)
    for again in (configured({"x": 1}), call(configured.call({"x": 1}))):
        assert (again.outputs, again.output_identity, again.checksum) == (
            result.outputs,
            result.output_identity,
            result.checksum,
        )
    assert result.output_identity != echo({"x": 1}, salt="t").output_identity
    assert configured.call({"x": 1}).params.salt == "s"


@pytest.mark.logic
def test_call_from_describe_alone(fake_stack: None) -> None:  # noqa: ARG001 - the fixture's effect
    """A call written only from `describe()` JSON validates as a `TaskCall` and runs on the fake stack."""
    document = json.loads(json.dumps(describe(fake.ECHO.name)))
    params = {name: field["default"] for name, field in document["params"]["properties"].items()}
    given = {
        "task": document["task"],
        "inputs": {port: {"text": "hello"} for port in document["inputs"]["required"]},
        "params": params,
    }
    result = call(TaskCall.model_validate(json.loads(json.dumps(given))))
    assert set(result.outputs) == set(document["outputs"]["required"])
    assert result.placement.backend.stack in document["stacks"]


@pytest.mark.logic
def test_describe_lists_catalogue_models() -> None:
    """`describe` lists the models serving the task with their licenses, and the catalogue default."""
    document = describe("speech.embed", _registry(), TOY_CATALOGUE)
    [model] = document["models"]
    assert (model["id"], model["revision"], model["backends"]) == ("toyorg/embedder", "b" * 40, ["a", "b"])
    assert model["license"]["expression"] == "CC-BY-NC-4.0" and model["license"]["commercial_use"] == "no"
    assert document["default_model"] == "toyorg/embedder@" + "b" * 40
    fit = describe("speech.fit_space", _registry(), TOY_CATALOGUE)
    assert (fit["models"], fit["default_model"]) == ([], None)
    assert models(catalogue=TOY_CATALOGUE) == [model] and models("speech.fit_space", TOY_CATALOGUE) == []


@pytest.mark.logic
def test_packaged_catalogue_is_what_the_runtime_and_models_read() -> None:
    """Importing `senselab` hands the runtime the packaged catalogue, which `models()` lists."""
    assert packaged().catalogue is CATALOGUE
    assert [m["id"] for m in models("audio.speech_to_text")] == [
        e.id for e in CATALOGUE.entries if "audio.speech_to_text" in e.tasks
    ]


@pytest.mark.logic
def test_classes_are_immutable_and_with_params_returns_a_new_one(generated: ModuleType) -> None:
    """Objects never mutate; `with_params` changes only the params it names."""
    embed = generated.speech.Embed(model="org/name@main", required=1, language="en")
    other = embed.with_params(language="es")
    assert (embed.params.language, other.params.language) == ("en", "es")
    assert other.params.required == 1 and str(other.model) == "org/name@main"
    with pytest.raises(AttributeError):
        embed.language = "x"
    assert generated.speech.Embed(required=1).call(_AUDIO).inputs["audio"] is _AUDIO


@pytest.mark.logic
def test_signatures_are_real(generated: ModuleType) -> None:
    """Class, `call` and function carry the declared params and ports as typed keywords."""
    init = inspect.signature(generated.speech.Embed.__init__).parameters
    assert {"model", "language", "timestamps", "colour", "window", "pair", "required", "backend_params"} <= set(init)
    assert init["window"].default == 3 and init["required"].default is inspect.Parameter.empty
    assert init["colour"].default is Colour.RED and init["pair"].default == (1, "a")
    assert init["colours"].default == (Colour.RED, Colour.BLUE)
    assert init["required"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(inspect.signature(generated.speech.Embed.call).parameters) == ["self", "audio"]
    assert list(inspect.signature(generated.speech.Embed.__call__).parameters) == ["self", "audio"]
    assert list(inspect.signature(generated.speech.FitSpace.call).parameters) == ["self", "first", "second"]
    assert list(inspect.signature(generated.speech.embed).parameters)[0] == "audio"


@pytest.mark.logic
def test_arguments_that_do_not_fit_are_an_api_error(generated: ModuleType) -> None:
    """A missing input or param and an unknown name are the same `ApiError` in the class form and the function."""
    embed, given = generated.speech.Embed(required=1), {"required": 1}
    unknown = [
        lambda: generated.speech.Embed(required=1, windw=3),
        lambda: embed.with_params(windw=3),
        lambda: embed(_AUDIO, windw=3),
        lambda: generated.speech.embed(_AUDIO, windw=3),
    ]
    missing = [embed, embed.call, embed.map, lambda: generated.speech.embed(**given), generated.speech.Embed]
    missing.append(generated.speech.Embed.from_mapping)
    for code, fields, wrong in (
        ("unknown_param", ["windw"] * 4, unknown),
        ("wrong_inputs", ["audio", "audio", "dataset", "audio", "required", "required"], missing),
    ):
        for field, wrongly in zip(fields, wrong, strict=True):
            with pytest.raises(ApiError) as refused:
                wrongly()
            assert (refused.value.envelope.code, refused.value.envelope.field) == (code, field)
            assert str(refused.value).startswith("speech.embed(): ") and field in str(refused.value)
    with pytest.raises(ApiError, match="'windw'. Did you mean 'window'\\?"):
        embed.with_params(windw=3)
    with pytest.raises(ApiError, match="multiple values for argument 'audio'") as twice:
        embed(_AUDIO, audio=_AUDIO)
    assert twice.value.envelope.field == "audio"


@pytest.mark.logic
def test_an_api_error_is_the_same_in_another_process() -> None:
    """A pickled error has its message, envelope, and class, also a class that is made otherwise."""
    for error in (ApiError("unknown_param", "no", "yes", "speed", ("rate",)), _Told(3)):
        again = pickle.loads(pickle.dumps(error))
        assert (type(again), str(again), again.to_dict()) == (type(error), str(error), error.to_dict())


class _Told(ApiError):
    """An `ApiError` whose constructor takes something else."""

    def __init__(self, times: int) -> None:
        super().__init__("told", f"told {times} times", "listen")


@pytest.mark.logic
def test_non_kernel_ports_take_a_json_value() -> None:
    """A port whose type is not a kernel type is described as a JSON value, and is not linked."""
    registry = Registry()
    registry.add_task(fake.ECHO)
    port = describe("fake.echo", registry)["inputs"]["properties"]["payload"]
    assert "$ref" not in port and port["description"] == "a JSON value"


@pytest.mark.logic
def test_describe_is_valid_schema() -> None:
    """Each schema of `describe` is valid 2020-12; a kernel-typed port links to its type's format schema."""
    document = describe("speech.embed", _registry())
    assert (document["task"], document["version"], document["kind"]) == ("speech.embed", "2", "transform")
    assert (document["description"], document["limits"]) == ("", [])  # no module declares it, and no page tells of it
    schemas = [document[k] for k in ("inputs", "params", "outputs")] + list(document["backend_params"].values())
    for schema in schemas:
        jsonschema.Draft202012Validator.check_schema(schema)
    assert document["inputs"]["properties"]["audio"]["anyOf"][1] == {"$ref": "#/$defs/Audio"}
    assert "groups" in document["inputs"]["$defs"]["Audio"]["properties"]
    embedding = document["outputs"]["$defs"]["Embedding"]
    assert embedding["x-senselab-format"] == "embedding@1.0" and embedding["properties"]["vector"]["type"] == [
        "array",
        "object",
    ]
    assert document["callable"] == {"class": "speech.Embed", "function": "speech.embed"}
    fit = describe("speech.fit_space", _registry())["callable"]
    assert fit == {"class": "speech.FitSpace", "function": "speech.fit_space"}
    assert [(b["name"], b["supports"]) for b in document["backends"]] == [("a", {}), ("b", {"timestamps": ["word"]})]
    assert document["stacks"] == ["ct2", "onnx"] and document["devices"] == ["cpu", "cuda"]
    params = jsonschema.Draft202012Validator(document["params"])
    assert params.is_valid({"required": 1}) and not params.is_valid({"required": 1, "windw": 3})


@pytest.mark.logic
def test_tasks_filters_by_accepted_type() -> None:
    """`tasks(accepts=T)` lists the tasks with an input port of type T, all of them without it."""
    registry = _registry()
    assert [t["name"] for t in tasks(registry=registry)] == ["speech.embed", "speech.fit_space"]
    assert [t["name"] for t in tasks("Audio", registry)] == ["speech.embed", "speech.fit_space"]
    assert tasks("Embedding", registry) == []
    assert tasks("Audio", registry)[1] == {
        "name": "speech.fit_space",
        "version": "1",
        "kind": "fit",
        "inputs": {"first": "Audio", "second": "Audio"},
        "optional": [],
        "outputs": {"events": "Events"},
    }


@pytest.mark.logic
def test_error_envelope_shape(generated: ModuleType) -> None:
    """Every refusal is one `{code, message, fix, field, suggestions}` envelope."""
    keys = {"code", "message", "fix", "field", "suggestions"}
    with pytest.raises(ApiError) as unknown_task:
        describe("speech.embd", _registry())
    assert set(unknown_task.value.to_dict()) == keys
    assert unknown_task.value.to_dict()["suggestions"] == ["speech.embed"]
    with pytest.raises(ApiError) as unknown_param:
        generated.speech.Embed.from_mapping(params={"required": 1, "windw": 3})
    assert unknown_param.value.to_dict() == {
        **unknown_param.value.to_dict(),
        "code": "unknown_param",
        "field": "windw",
        "suggestions": ["window"],
    }
    with pytest.raises(ApiError) as invalid:
        generated.speech.Embed.from_mapping(params={"required": 1, "window": 0})
    assert (invalid.value.envelope.code, invalid.value.envelope.field) == ("invalid_param", "window")
    with pytest.raises(ApiError) as unknown_type:
        tasks("Audi", _registry())
    assert unknown_type.value.envelope.suggestions == ("Audio",)
    with pytest.raises(ApiError) as bad_model:
        generated.speech.Embed(model="no-revision", required=1)
    assert bad_model.value.envelope.field == "model"
    with pytest.raises(ApiError) as bad_input:
        generated.speech.Embed(required=1).call(3)
    assert bad_input.value.envelope.code == "wrong_input_type"
    assert set(bad_input.value.to_dict()) == keys


@pytest.mark.logic
def test_facade_exposes_discovery_and_the_generated_names() -> None:
    """The discovery functions and the run facade are exported, beside one package per task namespace."""
    from senselab._api import generated  # noqa: PLC0415

    assert senselab.tasks is tasks and senselab.describe is describe and senselab.models is models
    assert senselab.validate is validate
    facade = [
        "Dataset",
        "LicensePolicy",
        "Pipeline",
        "RunConfig",
        "describe",
        "evaluation",
        "fetch",
        "models",
        "packaged_pipelines",
        "plan",
        "resume",
        "run",
        "safe_summary",
        "tasks",
    ]
    facade += [
        "each",
        "gather",
        "pipeline",
        "register_identity_policy",
        "route",
        "unregister_identity_policy",
        "use",
        "validate",
        "write_audio",
        "write_audios",
    ]
    assert senselab.__all__ == sorted([*facade, *generated.__all__])
    assert all(isinstance(getattr(senselab, n), ModuleType) for n in generated.__all__)


@pytest.mark.contract
def test_every_task_is_reached_through_its_namespace_never_a_module() -> None:
    """`senselab.<namespace>.<Class>` and `.<function>` of every packaged task are the generated ones, not a module."""
    from senselab._api import generated  # noqa: PLC0415

    declared = Registry()
    for module in DECLARATION_MODULES:
        declare_module(declared, importlib.import_module(module))
    for spec in declared.tasks():
        for qualified in callable_names(spec):
            via_package: object = senselab
            via_generated: object = generated
            for part in qualified.split("."):
                via_package, via_generated = getattr(via_package, part), getattr(via_generated, part)
            assert via_package is via_generated and not isinstance(via_package, ModuleType), qualified


@pytest.mark.logic
def test_describe_states_each_backends_env_license() -> None:
    """Each backend in `describe` states the license its env lock's records derive, the same a call records."""
    records, registry = packaged_lock_records("senselab"), Registry()
    previous = use_packaged(register(registry))
    try:
        for spec in registry.tasks():
            stated = {b["name"]: b["license"] for b in describe(spec.name, registry)["backends"]}
            derived = {
                b.name: backend_license(b, records(b)).model_dump(mode="json") for b in registry.backends(spec.name)
            }
            assert stated == derived and all(lic["expression"] for lic in stated.values()), spec.name
        assert registry.tasks()
    finally:
        use_packaged(previous)


@pytest.mark.logic
def test_describe_of_every_task_is_enough_to_write_a_call() -> None:
    """Every registered task's describe states each input's form, the call envelope and a param example."""
    for spec in REGISTRY.tasks():
        document = describe(spec.name)
        for port, port_type in spec.inputs.items():
            form = document["inputs"]["properties"][port]["description"]
            expected = PORT_FORMS[input_binding(port_type)].format(type=takes(port_type))
            other = JSON_FORM if (item := list_item(port_type)) is None else LIST_FORM.format(item=takes(item))
            stated = expected if port_type in kernel_types() else other
            assert form == stated or form.endswith(f" Give {stated}.")
            if input_binding(port_type) == "path":
                assert "a path to a local file" in form
            if port_type in kernel_types():
                _assert_port_schema(document["inputs"], port, input_binding(port_type) != "value")
        for side in ("inputs", "outputs"):
            assert not _bare_arrays(document[side]), f"{spec.name} {side}"
        assert "anyOf" not in json.dumps(document["outputs"]["properties"])
        assert "oneOf" not in json.dumps(document["outputs"])
        call = document["call"]
        assert set(call["keys"]) == {"task", "task_version", "inputs", "params", "model", "backend_params"}
        named = [ModelRef.parse(ref) for ref in call["model"]["allowed"]]
        assert [(n.id, n.ref) for n in named] == [(m["id"], m["revision"]) for m in document["models"]]
        assert call["backend"]["allowed"] == [b["name"] for b in document["backends"]]
        assert set(call["example"]) == {"task", "inputs", "params", "model", "backend_params"}
        for name in document["params"].get("required", ()):
            prop = document["params"]["properties"][name]
            assert prop.get("description") and prop.get("examples"), f"{spec.name}.{name}"
        if not document["params"].get("required"):
            TaskCall.model_validate(call["example"])


_SPANS = {"text": "x", "length": 5, "start": [0], "end": [5], "label": ["A"]}
_ID = PlainText(content="hello").identity


@pytest.mark.logic
def test_text_spans_text_states_both_forms_from_the_rule() -> None:
    """The `text` of span inputs is described as exactly the two forms the rule accepts."""
    prop = describe("metrics.span_f1")["inputs"]["$defs"]["TextSpans"]["properties"]["text"]
    forms = [f["description"] for f in prop["oneOf"]]
    assert tuple(forms) == TEXT_IDENTITY_FORMS and all(f["examples"] for f in prop["oneOf"])


@pytest.mark.logic
def test_text_identity_given_as_content_binds_to_the_identity_of_that_text() -> None:
    """`{"content": text}` and the identity of that text bind to one identity, as does the object built in code."""
    by_text = bind_input("reference", "TextSpans", {**_SPANS, "text": {"content": "hello"}})
    by_identity = bind_input("reference", "TextSpans", {**_SPANS, "text": _ID})
    built = bind_input("reference", "TextSpans", TextSpans.model_validate({**_SPANS, "text": _ID}))
    assert by_text[0] == by_identity[0] == built[0] and getattr(by_text[1], "text") == _ID


@pytest.mark.logic
@pytest.mark.parametrize(
    "bad",
    [
        "hello",
        _ID[:-1],
        _ID.upper(),
        "content:" + "A" * 64,
        "local:/x",
        "url:http://a",
        "output:" + "0" * 64,
        " " + _ID,
        _ID + "\n",
        {"content": "a", "extra": 1},
    ],
)
def test_a_text_identity_in_neither_form_is_refused(bad: object) -> None:
    """A text identity in neither form, `content:<64 lowercase hex>` or `{"content": text}`, is refused."""
    with pytest.raises(ValueError, match=r"field 'text' takes .*content:.*\{\"content\""):
        bind_input("reference", "TextSpans", {**_SPANS, "text": bad})


def _bare_arrays(node: object, path: str = "") -> list[str]:
    """Return the paths of array schemas that give no `items`."""
    if isinstance(node, dict):
        bare = [path] if node.get("type") == "array" and "items" not in node else []
        return bare + [b for k, v in node.items() for b in _bare_arrays(v, f"{path}/{k}")]
    if isinstance(node, list):
        return [b for i, v in enumerate(node) for b in _bare_arrays(v, f"{path}[{i}]")]
    return []


def _unresolved(node: object, defs: dict[str, Any]) -> list[str]:
    if isinstance(node, dict):
        found = [r for r in [node.get("$ref")] if isinstance(r, str) and r.rsplit("/", 1)[-1] not in defs]
        return found + [u for v in node.values() for u in _unresolved(v, defs)]
    if isinstance(node, list):
        return [u for v in node for u in _unresolved(v, defs)]
    return []


def _assert_port_schema(inputs: dict[str, Any], port: str, takes_string: bool) -> None:
    """A kernel port's schema is complete, and accepts a string where `bind_input` does."""
    schema = inputs["properties"][port]
    assert "$ref" in schema or "anyOf" in schema
    defs = inputs.get("$defs", {})
    assert not _unresolved(schema, defs)
    if takes_string:
        jsonschema.validate("a string", {**schema, "$defs": defs})


@pytest.mark.logic
def test_array_fields_state_element_rank_and_unit() -> None:
    """An array field's schema is generated from its declaration: element type, rank and unit where it has one."""
    defs = describe("metrics.der")["inputs"]["$defs"]["Intervals"]["properties"]
    assert defs["start_ns"]["items"] == {"type": "integer"} and defs["start_ns"]["x-senselab-unit"] == "ns"
    trials = describe("metrics.eer")["inputs"]["$defs"]["Trials"]["properties"]["first"]
    assert trials["x-senselab-ndim"] == 2 and trials["items"]["items"] == {"type": "number"}
    spans = describe("metrics.span_f1")["inputs"]["$defs"]["TextSpans"]["properties"]
    assert spans["start"]["x-senselab-unit"] == "characters" and spans["length"]["description"]


@pytest.mark.logic
def test_params_omission_is_stated_from_the_declaration() -> None:
    """`params` may be omitted exactly when every param has a default; otherwise the required ones are named."""
    assert "may be omitted" in describe("text.pii_spans")["call"]["keys"]["params"]
    assert "['target_rate'] must be given" in describe("signal.resample")["call"]["keys"]["params"]


_RUN_CALLS = importlib.util.spec_from_file_location("run_calls", ROOT / "scripts" / "run_calls.py")
assert _RUN_CALLS and _RUN_CALLS.loader


@pytest.mark.logic
def test_run_calls_reports_one_line_per_call_and_fails_on_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A good call prints `ok` with its output types, an invalid one `FAILED` with its error type; exit is 1."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path))
    module = importlib.util.module_from_spec(_RUN_CALLS)  # type: ignore[arg-type]
    sys.modules["run_calls"] = module
    _RUN_CALLS.loader.exec_module(module)  # type: ignore[union-attr]
    transcript = {"segments": [{"text": "hello world"}]}
    good = {"task": "metrics.wer", "inputs": {"reference": transcript, "hypothesis": transcript}, "params": {}}
    bad = {"task": "metrics.wer", "inputs": {}, "params": {"nope": 1}}
    for calls, code in (([good], 0), ([good, bad], 1)):
        path = tmp_path / "calls.json"
        path.write_text(json.dumps(calls))
        assert module.main([str(path)]) == code
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("metrics.wer: ok ") and lines[-1].startswith("metrics.wer: FAILED ")


@pytest.mark.logic
def test_a_fresh_process_finds_the_packaged_tasks_without_importing_senselab() -> None:
    """`packaged()` loads the `senselab.packages` entry points itself, so a call needs no `import senselab`."""
    code = "from senselab_core.runtime.call import packaged; print(sorted(packaged().registry._tasks))"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)  # noqa: S603
    assert "'metrics.wer'" in run.stdout and "'audio.speech_to_text'" in run.stdout


_SENSELAB_ENTRY = "senselab = senselab._api.packaged:register\n"


def _child(
    tmp_path: Path, entries: dict[str, str], script: str, files: dict[str, str] | None = None, then: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run `script` in a fresh interpreter where each of `entries` (module name to source) names its `register`.

    The entry points are those of a distribution named `senselab`, which shadows the installed one; `then` is the
    entry-point lines after them.
    """
    info = tmp_path / "senselab-0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: senselab\nVersion: 0\n")
    lines = "".join(f"{name} = {name}:register\n" for name in entries)
    (info / "entry_points.txt").write_text("[senselab.packages]\n" + lines + then)
    for name, source in {**entries, **(files or {})}.items():
        path = tmp_path / (name.replace(".", "/") + ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        (path.parent / "__init__.py").touch()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120, check=False
    )  # noqa: S603


_DECLARE = (
    "from senselab_core.kernel.declare import TaskParams, TaskSpec\n"
    "def register(registry):\n"
    "    registry.add_task(TaskSpec(name='dup.t', version='1', kind='transform', inputs={'a': 'json'},"
    " outputs={'b': 'sha256'}, params=TaskParams))\n"
)


@pytest.mark.logic
def test_concurrent_first_calls_all_see_the_full_registry() -> None:
    """Eight threads making the first `packaged()` call all find the packaged tasks, not an empty registry."""
    code = (
        "import threading\n"
        "from senselab_core.runtime.call import packaged\n"
        "gate = threading.Barrier(8)\n"
        "seen = []\n"
        "def first():\n"
        "    gate.wait()\n"
        "    seen.append('audio.speech_to_text' in packaged().registry._tasks)\n"
        "threads = [threading.Thread(target=first) for _ in range(8)]\n"
        "[t.start() for t in threads]\n"
        "[t.join() for t in threads]\n"
        "print(seen)\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)  # noqa: S603
    assert run.stdout.strip() == str([True] * 8)


@pytest.mark.logic
def test_a_failed_entry_point_is_named_and_retried(tmp_path: Path) -> None:
    """A load that fails raises naming the entry point, and the next call tries again rather than going quiet."""
    script = (
        "from senselab_core.runtime.call import packaged\n"
        "for _ in range(2):\n"
        "    try:\n        packaged()\n    except Exception as e:\n        print(type(e).__name__, e)\n"
    )
    run = _child(tmp_path, {"boom": "raise ImportError('no such thing')"}, script)
    lines = run.stdout.splitlines()
    assert len(lines) == 2 and all("boom = boom:register" in line and "PackageLoadError" in line for line in lines)


@pytest.mark.logic
def test_two_packages_declaring_one_task_refuse_naming_both(tmp_path: Path) -> None:
    """A second entry point redeclaring a task raises naming both entry points, never overriding."""
    script = (
        "from senselab_core.runtime.call import packaged\ntry:\n    packaged()\nexcept Exception as e:\n    print(e)\n"
    )
    run = _child(tmp_path, {"pkg_a": _DECLARE, "pkg_b": _DECLARE}, script)
    assert "pkg_b = pkg_b:register" in run.stdout and "pkg_a = pkg_a:register" in run.stdout
    assert "'dup.t'" in run.stdout


@pytest.mark.logic
def test_signal_samples_admit_null() -> None:
    """Samples of a signal may be missing, so the items of its array schema admit null."""
    group = describe("signal.resample")["inputs"]["$defs"]["Audio"]["properties"]["groups"]
    assert "null" in json.dumps(group) and '"null"]' in json.dumps(group)


@pytest.mark.logic
def test_a_load_that_fails_after_declaring_is_rolled_back_and_retried_cleanly(tmp_path: Path) -> None:
    """The failed load's declaration is undone; the retry loads once, so the registry holds each task once."""
    marker = tmp_path / "failed-once"
    entry = (
        "import os\nimport halfway.decl\ndef register(registry):\n    halfway.decl.register(registry)\n"
        f"    if not os.path.exists({str(marker)!r}):\n"
        f"        open({str(marker)!r}, 'w').close()\n        raise ImportError('late failure')\n"
    )
    script = (
        "from senselab_core.runtime.call import packaged\n"
        "try:\n    packaged()\nexcept Exception as e:\n    print('first', type(e).__name__)\n"
        "names = [t.name for t in packaged().registry.tasks()]\n"
        "print('second', names.count('dup.t'), len(names) == len(set(names)))\n"
    )
    run = _child(tmp_path, {"halfway.entry": entry}, script, {"halfway.decl": _DECLARE})
    assert run.stdout.splitlines() == ["first PackageLoadError", "second 1 True"], run.stderr


def _documented_errors() -> list[str]:
    raises = (call.__doc__ or "").split("Raises:")[1]
    names = [n for line in raises.splitlines() if ":" in line for n in line.split(":")[0].split(",")]
    return [n.strip() for n in names]


RETIRED = {
    "speech_to_text": "audio.speech_to_text",
    "diarize": "audio.diarize",
    "speaker_embeddings": "audio.embeddings",
    "pii_spans": "text.pii_spans",
    "wer": "metrics.wer",
    "der": "metrics.der",
    "eer": "metrics.eer",
    "span_f1": "metrics.span_f1",
    "resample_error": "metrics.resample_error",
}
"""Each bare name the namespaced tasks replaced, and its replacement."""


@pytest.mark.logic
@pytest.mark.parametrize(("old", "new"), RETIRED.items())
def test_bare_task_names_refused_naming_replacement(old: str, new: str) -> None:
    """A bare name is no task: a call, `describe` and a graph each refuse it naming the namespaced replacement."""
    assert REGISTRY.replacement(old) == new and new in {s.name for s in REGISTRY.tasks()}
    with pytest.raises(RetiredTask, match=rf"'{old}'.*'{re.escape(new)}'"):
        TaskCall.model_validate({"task": old, "inputs": {}})
    with pytest.raises(ApiError) as refused:
        describe(old)
    assert (refused.value.envelope.code, refused.value.envelope.suggestions) == ("retired_task", (new,))
    graph = Graph.model_validate({"inputs": {}, "nodes": [{"id": "n", "task": old, "task_version": "1"}], "edges": []})
    (issue,) = [i for i in validate(graph) if i.code == "retired_task"]
    assert new in issue.message
    enveloped = api_error(RetiredTask(old, new))
    assert enveloped is not None and enveloped.envelope.code == "retired_task" and new in enveloped.envelope.message


@pytest.mark.contract
def test_every_error_a_call_documents_has_an_envelope_code() -> None:
    """Each exception class in `calls.call`'s `Raises:` section is a row of the error-code table."""
    table = {kind.__name__ for kind, _, _ in ERROR_CODES} | {"CallFailed"}
    assert set(_documented_errors()) <= table, sorted(set(_documented_errors()) - table)


@pytest.mark.logic
def test_a_call_failure_carries_its_fault_class_in_the_envelope_code() -> None:
    """A failed call maps to `<fault>_fault`, whatever the class of the backend's own exception."""
    errors = {
        fault: api_error(
            CallFailed(FaultRecord(fault=fault, type="X", message="m", gap=False, charged=fault == "content"))
        )
        for fault in ("content", "resource", "infrastructure")
    }
    codes = {fault: error.envelope.code for fault, error in errors.items() if error is not None}
    assert codes == {"content": "content_fault", "resource": "resource_fault", "infrastructure": "infrastructure_fault"}


@pytest.mark.logic
def test_a_call_error_leaves_a_configured_task_as_the_envelope() -> None:
    """A backend refusal leaves a configured task as the `ApiError` of its fault class."""
    with pytest.raises(ApiError) as failed:
        senselab.metrics.wer(Transcript(segments=()), Transcript(segments=()))
    assert failed.value.envelope.code == "content_fault"
    assert api_error(RuntimeError("bug")) is None


@pytest.mark.logic
def test_describe_states_the_constraints_and_the_call_path_enforces_them() -> None:
    """`describe` renders a task's declared constraints; inputs or params that break one are refused before a call."""
    assert describe("metrics.span_f1")["constraints"] == [
        {"kind": "inputs_agree", "ports": ["reference", "hypothesis"], "property": "text"}
    ]
    assert describe("audio.diarize")["constraints"] == [
        {"kind": "params_ordered", "low": "min_speakers", "high": "max_speakers"}
    ]
    with pytest.raises(ApiError) as inputs:
        senselab.metrics.span_f1(_text_spans("red"), _text_spans("blue"))
    assert inputs.value.envelope.code == "inconsistent_inputs" and "text" in inputs.value.envelope.message
    with pytest.raises(ApiError) as params:
        senselab.audio.Diarize(min_speakers=3, max_speakers=2)
    assert params.value.envelope.code == "inconsistent_inputs"


def _text_spans(text: str) -> TextSpans:
    empty = numpy.array([], dtype=numpy.int64)
    return TextSpans.over(PlainText(content=text), start=empty, end=empty, label=numpy.array([], dtype=str))


@pytest.mark.logic
def test_a_failed_plugin_that_imported_senselab_leaves_its_declarations_to_the_retry(tmp_path: Path) -> None:
    """A plugin that imports `senselab` and then fails costs nothing: the retry finds the packaged tasks."""
    marker = tmp_path / "failed-once"
    plugin = (
        "import os\nimport senselab\ndef register(registry):\n"
        f"    if not os.path.exists({str(marker)!r}):\n"
        f"        open({str(marker)!r}, 'w').close()\n        raise ImportError('late failure')\n"
    )
    script = (
        "from senselab_core.runtime.call import packaged\n"
        "try:\n    packaged()\nexcept Exception as e:\n    print('first', type(e).__name__)\n"
        "print('second', 'audio.speech_to_text' in packaged().registry._tasks, len(packaged().catalogue.entries) > 0)\n"
    )
    run = _child(tmp_path, {"aaa_plug": plugin}, script, then=_SENSELAB_ENTRY)
    assert run.stdout.splitlines() == ["first PackageLoadError", "second True True"], run.stderr


@pytest.mark.logic
def test_validate_takes_a_graph_its_json_or_its_mapping() -> None:
    """`sl.validate` reports the same issues for a `Graph`, its JSON text and its JSON mapping."""
    document = {
        "format": "graph@2.0",
        "inputs": {"clips": "list[Audio]"},
        "nodes": [{"id": "e", "task": "speech.embed", "task_version": "2"}],
        "edges": [{"source": "input.clips", "target": "e.audio"}],
    }
    issues = senselab.validate(document, _registry())
    assert [(i.code, i.node, i.port) for i in issues] == [("unmapped_list", "e", "audio")]
    assert senselab.validate(json.dumps(document), _registry()) == issues
    assert senselab.validate(Graph.model_validate(document), _registry()) == issues


@pytest.mark.logic
@pytest.mark.parametrize(
    ("cause", "code"),
    [
        (WorkerTimeout("loading the backend did not finish within 1 s"), "worker_load_failed"),
        (WorkerOOMKilled("killed for memory", returncode=-9), "worker_load_failed"),
        (ProtocolMismatch("worker hello gave wire 2"), "worker_load_failed"),
        (ValueError("no stub model"), "worker_load_failed"),
        (VllmStartError("timeout", "the server did not come up"), "server_start_failed"),
        (AttestationMismatch("the server attests 9.9.9"), "attestation_mismatch"),
    ],
)
def test_a_load_failure_has_its_own_envelope_naming_its_cause(cause: Exception, code: str) -> None:
    """A `WorkerLoadFailed` is `worker_load_failed` naming its cause, or its server cause's code, never invalid."""
    try:
        raise WorkerLoadFailed(f"{type(cause).__name__}: {cause}") from cause
    except WorkerLoadFailed as failed:
        envelope = api_error(failed)
    assert envelope is not None and envelope.envelope.code == code
    assert type(cause).__name__ in envelope.envelope.message or code != "worker_load_failed"


_ACCEPT_PORTS = [
    (spec, port) for spec in packaged().registry.tasks() for port, m in spec.absent.items() if m == "accept"
]
assert any(set(spec.inputs) - spec.accepting for spec, _ in _ACCEPT_PORTS)


@pytest.mark.logic
@pytest.mark.parametrize(("spec", "port"), _ACCEPT_PORTS, ids=[f"{s.name}.{p}" for s, p in _ACCEPT_PORTS])
def test_a_direct_call_takes_an_absent_on_an_accept_port_and_on_no_other(spec: TaskSpec, port: str) -> None:
    """The public class and function take it there and say so; the task's propagate ports refuse it."""
    absent = Absent(cause_class="content", cause="not-requested")
    qualified = callable_names(spec)
    configured, function = (operator.attrgetter(name)(senselab) for name in qualified)
    task = configured.from_mapping(params=probe_params(spec).model_dump(mode="json"))

    def held(form: object) -> object:
        return [held(f) for f in form] if isinstance(form, list) else from_wire_form(cast(dict[str, Any], form))

    given = {p: held(WIRE_INPUTS[t]("a", p)) for p, t in spec.inputs.items() if p != port}
    assert task.call(**given, **{port: absent}).inputs[port] == absent
    annotations = {p: str(inspect.signature(function).parameters[p].annotation) for p in spec.inputs}
    assert "Absent" in annotations[port]
    for other in (p for p in spec.inputs if p not in spec.accepting):
        assert "Absent" not in annotations[other]
        with pytest.raises(ApiError) as refused:
            task.call(**{**given, port: absent, other: absent})
        assert (refused.value.envelope.code, refused.value.envelope.field) == ("wrong_input_type", other)


@pytest.mark.logic
def test_boxes_from_a_detector_are_given_as_an_array() -> None:
    """Tiles as an array, or as a list of arrays, are the params of tiles as a list; a boolean inside is refused."""
    boxes = [[0, 0, 640, 720], [640, 0, 640, 720]]
    configured = senselab.video.FrameMetrics.from_mapping
    listed = configured(params={"tiles": boxes}).params
    for given in (numpy.array(boxes), [numpy.array(b) for b in boxes]):
        assert configured(params={"tiles": given}).params == listed
    with pytest.raises(ApiError, match="takes an integer, got True"):
        configured(params={"tiles": numpy.array([[True] * 4])})


@pytest.mark.logic
@pytest.mark.parametrize("name", ["face_boxes", "face_embeddings", "track_people"])
def test_a_call_without_tiles_is_refused_with_an_example_of_both_ways(name: str) -> None:
    """The example runs on a video of one camera first, and on a call by its tiles second."""
    with pytest.raises(ApiError, match="missing a required argument: 'tiles'") as refused:
        getattr(senselab.video, name)("a.mp4")
    said = str(refused.value)
    configured = getattr(senselab.video, "".join(w.capitalize() for w in name.split("_")))()
    with pytest.raises(ApiError, match="missing a required argument: 'tiles'") as also:
        configured("a.mp4")
    assert str(also.value) == said
    assert 0 < said.index("clock_id=video.anchor.clock_id") < said.index("sl.video.tiles(")


@pytest.mark.logic
def test_a_series_given_as_sound_is_told_where_it_goes() -> None:
    """An envelope given to a task for sound is refused with the tasks that take it."""
    level = RegularRecording.from_group(Audio.from_array(numpy.zeros(8, dtype=numpy.float32), 8000).group)
    with pytest.raises(ApiError) as refused:
        senselab.audio.Enhance().call(cast(Any, level))
    envelope = refused.value.envelope
    assert envelope.message.endswith("is of type Audio, got RegularRecording")
    assert envelope.fix is not None and envelope.fix.endswith("the `signal` tasks take any series")
