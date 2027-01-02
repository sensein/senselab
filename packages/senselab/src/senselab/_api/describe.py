"""`tasks`, `describe`, `models`, `validate`, `packaged_pipelines`: discovery and graph checks over declarations."""

import importlib
import inspect
import pkgutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_type_hints

from pydantic import BaseModel, ConfigDict, create_model
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import to_jsonable_python
from senselab_core.kernel._base import FrozenJsonSchema, closest
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry, TaskSpec, kernel_types, list_item
from senselab_core.kernel.formats import Formatted
from senselab_core.kernel.graph import Graph, GraphIssue, typed_outputs
from senselab_core.kernel.graph import validate as validate_graph
from senselab_core.kernel.graph_form import read_graph
from senselab_core.kernel.identity import TEXT_IDENTITY_FORMS, text_identity_fields
from senselab_core.kernel.leaves import leaf_graph
from senselab_core.kernel.pipeline import Pipeline
from senselab_core.kernel.schemas import _ports_schema, json_schema
from senselab_core.runtime.call import RunConfig, env_license, input_binding, input_model, packaged, takes
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry, UnknownModel
from senselab_core.runtime.training_data import TrainingData, training_text

from senselab._api.call import ApiError, ConfiguredTask, callable_names, task_spec
from senselab._api.default_models import default_model
from senselab._api.facade import use
from senselab._api.model_names import ModelRecords, models_text
from senselab._api.pipeline import Pipeline as FunctionPipeline

if TYPE_CHECKING:
    from senselab._api.information import About


COUNTS_NOTE = "The result's record, under `senselab:validation`, counts"
"""What the line of a task's limits that lists the counts in its record starts with."""


def counts_of(spec: TaskSpec) -> list[str]:
    """Return a line for each kind of count in the notes of `spec`'s results, with what each count says."""
    said = {
        "`results.reply_notes` counts what was left out of the model's replies, or changed in them": spec.reply_changes,
        COUNTS_NOTE: spec.other_counts,
    }
    return [
        f"{line}: {'; '.join(f'`{n}`, {what}' for n, what in held.items())}." for line, held in said.items() if held
    ]


def limits_of(about: "About", spec: TaskSpec, backends: Sequence[BackendSpec]) -> list[str]:
    """Return the limits of the task `spec` of `about`, where its `backends` may vary between runs, and its counts."""
    unmeasured: dict[str, list[str]] = {}
    lines = []
    for backend in backends:
        for v in backend.varies:
            settings = " and ".join(" or ".join(f"`{n}={value!r}`" for value in values) for n, values in v.when.items())
            said = f"`{backend.name}`" + (f" with {settings}" if settings else "")
            if v.measured is None:
                unmeasured.setdefault(v.on, []).append(said)
            else:
                lines.append(f"On {v.on}, {said} is not reproducible: {v.measured}.")
    for kind, names in unmeasured.items():
        listed = " and ".join([*filter(None, [", ".join(names[:-1])]), names[-1]])
        lines.append(
            f"On {kind}, {listed} may not be reproducible: another run may answer the same input differently, by how "
            "much is not known."
        )
    return [*about.limits, *lines, *counts_of(spec)]


class _KernelSchema(FrozenJsonSchema):
    """JSON Schema of a kernel type: an array field is an `array`."""

    def is_instance_schema(self, schema: Any) -> dict[str, Any]:  # noqa: ANN401, ARG002 - pydantic's hook signature
        return {"type": "array"}


def _format_schema(kernel_type: type[BaseModel]) -> dict[str, Any]:
    schema = kernel_type.model_json_schema(schema_generator=_KernelSchema, ref_template="#/$defs/{model}")
    if issubclass(kernel_type, Formatted):
        schema["x-senselab-format"] = kernel_type.model_fields["format"].default
    return schema


PORT_FORMS = {
    "path": "a path to a local file, read when the call runs, or the {type} object",
    "text": "the text itself as a string (not a path), or a PlainText",
    "value": "the {type} object as its format schema gives it; a string is not read as a path",
}
STRING_FORMS = {"path": "path to a local file", "text": "the text itself"}
JSON_FORM = "a JSON value"
LIST_FORM = "a list of {item}, at least one"
OPTIONAL = "May be left out."
"""What the text of an input begins with that a call may leave out or give None (`TaskSpec.optional`)."""


def _link_ports(ports: dict[str, Any], declared: Mapping[str, str], *, given: bool) -> dict[str, Any]:
    """Return `ports` with each kernel-typed port linked to its schema.

    With `given` (the inputs), each port also says how a call gives it, `input_binding` of its type in `PORT_FORMS`,
    and takes the forms of `bind_input`; an output port is only linked. A protocol port that no one model holds,
    such as `LabelScores`, is linked to the schema of every type that meets it.
    """
    defs: dict[str, Any] = {}
    properties = {}

    def link(model: type[BaseModel]) -> dict[str, str]:
        schema = _format_schema(model)
        for field in text_identity_fields(model) if given else ():
            schema["properties"][field] = _text_identity_schema(schema["properties"][field])
        defs.update(schema.pop("$defs", {}))
        defs[model.__name__] = schema
        return {"$ref": f"#/$defs/{model.__name__}"}

    for port, prop in ports["properties"].items():
        model = input_model(declared[port])
        if model is None:
            item = list_item(declared[port])
            if item is None and declared[port] in kernel_types():
                names = takes(declared[port]).replace(" or ", ", ").split(", ")
                refs = [link(kernel_types()[n]) for n in names]
                said = PORT_FORMS[input_binding(declared[port])].format(type=takes(declared[port]))
                properties[port] = (
                    {**prop, "description": said, "anyOf": refs}
                    if given
                    else {**prop, "description": takes(declared[port])}
                )
                continue
            form = JSON_FORM if item is None else LIST_FORM.format(item=takes(item)) if given else declared[port]
            properties[port] = {**prop, "description": form}
            continue
        ref = link(model)
        if not given:
            properties[port] = {**prop, **ref}
            continue
        form = PORT_FORMS[input_binding(declared[port])].format(type=takes(declared[port]))
        by_str = STRING_FORMS.get(input_binding(declared[port]))
        properties[port] = (
            {**prop, "description": form, "anyOf": [{"type": "string", "description": by_str}, ref]}
            if by_str
            else {**prop, "description": form, **ref}
        )
    return {**ports, "properties": properties, **({"$defs": defs} if defs else {})}


def _text_identity_schema(prop: dict[str, Any]) -> dict[str, Any]:
    """Return a `TextIdentity` field's schema as the two forms a call may give, `TEXT_IDENTITY_FORMS`."""
    identity, text = TEXT_IDENTITY_FORMS
    return {
        **{k: v for k, v in prop.items() if k not in ("type", "pattern")},
        "oneOf": [
            {
                "type": "string",
                "pattern": prop["pattern"],
                "description": identity,
                "examples": ["content:" + "0" * 64],
            },
            {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
                "additionalProperties": False,
                "description": text,
                "examples": [{"content": "My name is Ada."}],
            },
        ],
    }


def _params_note(params: dict[str, Any]) -> str:
    """Return how a call gives `params`: omittable when every param has a default, else naming those it must give.

    Params of which one set or another must be given have the sets under `anyOf`, each as `{"required": [...]}`.
    """
    if required := sorted(params.get("required", ())):
        return f"the `params` schema; {required} must be given, any other param takes its default"
    if either := " or ".join(str(way["required"]) for way in params.get("anyOf", ())):
        return f"the `params` schema; {either} must be given, any other param takes its default"
    return "the `params` schema; every param has a default, so `params` may be omitted or {}"


def _example(spec: TaskSpec, params: dict[str, Any], default_model: str | None) -> dict[str, Any]:
    """Return a call of `spec` with a placeholder per input and an example per param of the first way to give them."""
    placeholders = {"path": "<path>", "text": "<text>", "value": "<object>"}
    ways: list[dict[str, Any]] = [params] if params.get("required") else params.get("anyOf", [{}])
    names = ways[0].get("required", ())
    required = {n: p.get("examples", ["<example>"])[0] for n, p in params["properties"].items() if n in names}
    return {
        "task": spec.name,
        "inputs": {p: placeholders[input_binding(t)] for p, t in spec.inputs.items() if p not in spec.optional},
        "params": required,
        "model": default_model,
        "backend_params": {},
    }


def _envelope(
    spec: TaskSpec, schema: dict[str, Any], backends: list[Any], model_ids: list[str], default_model: str | None
) -> dict[str, Any]:
    """Return the call envelope: its keys, how a call names a model and a backend, and what this task allows."""
    return {
        "keys": {
            "task": f"the task name, {spec.name!r}",
            "task_version": f"optional; the declared version, {spec.version!r}",
            "inputs": "one value per input port, as each port's description says"
            + ("; one not in `required` may be left out" if spec.optional else ""),
            "params": _params_note(schema["params"]),
            "model": "optional; `org/name@revision`, `url:<url>#sha256=<hex>` or `local:<path>`; None or omitted takes "
            "`default_model`",
            "backend_params": "optional; backend name to that backend's params, only those that change, "
            "per `backend_params`; every entry is checked and the chosen backend's is used (none: its "
            "defaults); default {}",
        },
        "model": {"allowed": model_ids, "default": default_model},
        "backend": {
            "named_by": "no call key: the first backend serving the model, in the execution profile's stack "
            "preference for the task, else in declaration order (any backend serves a model outside the catalogue); "
            "the device is the profile's first that the host has and the backend declares",
            "allowed": [b.name for b in backends],
            "stacks": sorted({b.stack for b in backends}),
        },
        "example": _example(spec, schema["params"], default_model),
    }


def task_text(name: str, registry: Registry = REGISTRY) -> str:
    """Return the docstring of the class that declares task `name`; empty when no module of `registry` does."""
    spec, module = task_spec(name, registry), registry.module(name)
    held = vars(importlib.import_module(module)).values() if module else ()
    return next((inspect.getdoc(c) or "" for c in held if inspect.isclass(c) and getattr(c, "spec", None) is spec), "")


def input_texts(spec: TaskSpec, about: "About | None") -> dict[str, str]:
    """Return what each input of `spec` holds, `about`'s text of it, after `OPTIONAL` for one that may be left out."""
    texts = {} if about is None else about.inputs
    said = {p: f"{OPTIONAL if p in spec.optional else ''} {texts.get(p, '')}".strip() for p in spec.inputs}
    return {p: text for p, text in said.items() if text}


def _say(ports: dict[str, Any], texts: Mapping[str, str], lead: str) -> dict[str, Any]:
    """Return `ports` with each port's text of `texts` first, then `lead` and what its description already says."""
    said = {}
    for port, prop in ports["properties"].items():
        form, text = prop.get("description"), texts.get(port)
        both = f"{text} {lead} {form}." if text and form else text or form
        said[port] = {**prop, "description": both} if both else prop
    return {**ports, "properties": said}


def _with_defaults(schema: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    """Return a params `schema` with the default of each optional field, also of one that a factory makes."""
    fields = model.model_fields
    said = {
        name: prop
        if name in schema.get("required", ()) or "default" in prop
        else {**prop, "default": to_jsonable_python(fields[name].get_default(call_default_factory=True))}
        for name, prop in schema.get("properties", {}).items()
    }
    return {**schema, "properties": said}


def tasks(accepts: str | None = None, registry: Registry = REGISTRY) -> list[dict[str, Any]]:
    """Return the declared tasks as `{name, version, kind, inputs, outputs, optional}`.

    `optional` lists the inputs that may be left out. With `accepts`, only the tasks with an input port of that type.

    Raises:
        ApiError: `unknown_type`, with the closest type names, if `accepts` names no kernel type or declared port type.
    """
    declared = registry.tasks()
    if accepts is not None:
        known = set(kernel_types()) | {t for s in declared for t in (*s.inputs.values(), *s.outputs.values())}
        if accepts not in known:
            raise ApiError(
                "unknown_type",
                f"no port type {accepts!r} is known",
                "name a kernel type such as `Audio`",
                field="accepts",
                suggestions=closest(accepts, known),
            )
        declared = [s for s in declared if accepts in s.inputs.values()]
    return [_summary(s) for s in declared]


def _summary(spec: TaskSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "version": spec.version,
        "kind": spec.kind,
        "inputs": dict(spec.inputs),
        "outputs": dict(spec.outputs),
        "optional": list(spec.optional),
    }


def _model(entry: CatalogueEntry) -> dict[str, Any]:
    return {
        "id": entry.id,
        "name": entry.name,
        "gives": {task: entry.gives_in(task) for task in entry.tasks},
        "revision": entry.revision,
        "tasks": list(entry.tasks),
        "default_for": list(entry.default_for),
        "backends": list(entry.backends),
        "stacks": list(entry.stacks),
        "license": entry.license.model_dump(mode="json"),
        "training_data": _training_data(entry.training_data),
    }


def _training_data(found: TrainingData | None) -> dict[str, Any]:
    """Return the fields of `found`, `unknown` when None, with `text`, the words the lists and the pages say it in."""
    held = {"known": "unknown"} if found is None else found.model_dump(mode="json")
    return {**held, "text": training_text(found)}


def _companion(companion: Companion, catalogue: Catalogue) -> dict[str, Any]:
    record = catalogue.license_of(companion.resolved)
    return {
        "role": companion.role,
        "model": str(companion.model),
        "when": {name: list(values) for name, values in companion.when.items()},
        "license": None if record is None else record.model_dump(mode="json"),
        "training_data": _training_data(catalogue.training_data_of(companion.resolved)),
    }


def models(task: str | None = None, catalogue: Catalogue | None = None) -> ModelRecords:
    """Return the models of tool `task`, or of the whole catalogue: printed, a table with the default and its reason.

    It is a list of records `{id, name, gives, revision, tasks, default_for, backends, stacks, license,
    training_data}`, in catalogue order; `gives` holds a text for each of its tasks, and `training_data` what is known
    of the data the model was trained on, as fields and as `text`. `sl.video.body_pose.models` prints the same
    table and has each model by its `name`, as `model=` takes it. `catalogue` is the packaged one when None.

    Raises:
        ApiError: `unknown_task`, with the closest declared names.
    """
    if task is not None and catalogue is None:
        task_spec(task)
    found = catalogue or packaged().catalogue
    return ModelRecords(_models(task, found), models_text(task, found))


def _models(task: str | None, catalogue: Catalogue) -> list[dict[str, Any]]:
    return [_model(e) for e in catalogue.entries if task is None or task in e.tasks]


def describe(
    name: str | ConfiguredTask | FunctionPipeline, registry: Registry = REGISTRY, catalogue: Catalogue | None = None
) -> dict[str, Any]:
    """Return the JSON Schema of task `name` with its backends, stacks, devices and models.

    An input that is not in the `required` of `inputs` may be left out. `description` says what the task does and
    `limits` where it fails; each port's description says what it holds, in
    which units and at which resolution, and each setting has its text, default and range. They are the texts of the
    task's page. `limits` is empty for a task of your own.

    The result holds `task`, `version`, `kind`, `description`, `limits`, `call` (the call envelope), the schemas
    `inputs`, `params`, `backend_params` and `outputs` (each input says how a call gives it, and a port of a kernel type
    links to that type's format schema in its `$defs`), `backends` as `{name, version, stack, devices, license,
    companions}` (`license` the code license of the backend's env from its lock's license records, `env_license`; None
    when no records are packaged; `companions` the models it loads that a call does not name, each with its license and
    training data), the sorted `stacks` and `devices` they cover, `callable`, the generated `{class, function}` names,
    `models` (as `models(name)` gives them, licenses and training data included) and `constraints` (the relations
    between inputs or between params that a call must satisfy, as data), `default_model`, the catalogue default as a
    call names it (None for a task with none), and `default_model_why`, why it is the default and which model was
    measured to be more accurate. `catalogue` is the packaged one when None.

    The function and the class run the task on the inputs, given as positional data in the form each port's
    description states (an object, a file path or the text itself; a port that is not a kernel type takes a JSON
    value). The one call shape of
    the CLI and JSON, `{task, inputs, params, model, backend_params}`, validates as a `TaskCall` and runs with
    `calls.call`.

    `name` can be the configured task too, `sl.audio.Diarize()`. Of a pipeline (draft) it returns `task` (its name),
    `kind`, `inputs`, `params` (its settings, with their values), `outputs`, and `steps`, the task and model of each.

    Raises:
        ApiError: `unknown_task`, with the closest declared names.
    """
    from senselab._api.information import ABOUT  # noqa: PLC0415 - importing senselab does not need the texts

    if isinstance(name, FunctionPipeline):
        return _pipeline(name, registry)
    name = name.name if isinstance(name, ConfiguredTask) else name
    spec, about = task_spec(name, registry), ABOUT.get(name)
    schema = json_schema(spec, registry)
    backends = registry.backends(name)
    found = catalogue or packaged().catalogue
    default = _default_model(name, found)
    return {
        "task": spec.name,
        "version": spec.version,
        "kind": spec.kind,
        "description": task_text(name, registry),
        "limits": [] if about is None else limits_of(about, spec, backends),
        "call": _envelope(spec, schema, backends, _refs(name, found), default),
        **schema,
        "params": _with_defaults(schema["params"], spec.params),
        "backend_params": {
            b.name: _with_defaults(schema["backend_params"][b.name], b.params)
            for b in backends
            if b.name in schema["backend_params"]
        },
        "inputs": _say(_link_ports(schema["inputs"], spec.inputs, given=True), input_texts(spec, about), "Give"),
        "outputs": _say(
            _link_ports(schema["outputs"], spec.outputs, given=False),
            {} if about is None else {port: output.text for port, output in about.outputs.items()},
            "Type:",
        ),
        "constraints": [c.model_dump(mode="json") for c in spec.constraints],
        "backends": [
            {
                "name": b.name,
                "version": b.version,
                "stack": b.stack,
                "devices": list(b.devices),
                "license": None if (code := env_license(b)) is None else code.model_dump(mode="json"),
                "supports": {name: list(values) for name, values in b.supports.items()},
                "companions": [_companion(c, found) for c in b.companions],
                "offers": None if b.offers is None else b.offers.model_dump(mode="json"),
            }
            for b in backends
        ],
        "callable": dict(zip(("class", "function"), callable_names(spec), strict=True)),
        "stacks": sorted({b.stack for b in backends}),
        "devices": sorted({d for b in backends for d in b.devices}),
        "models": _models(name, found),
        "default_model": default,
        "default_model_why": None if (chosen := default_model(name, backends, found)) is None else chosen.text,
    }


class _SettingSchema(GenerateJsonSchema):
    """JSON Schema of a pipeline's settings: one whose type has none is described by it."""

    def handle_invalid_for_json_schema(self, schema: Any, error_info: str) -> dict[str, Any]:  # noqa: ANN401, ARG002
        return {"description": f"a Python value: {error_info}"}


def _pipeline(target: FunctionPipeline, registry: Registry) -> dict[str, Any]:
    """Return what `describe` says of a pipeline."""
    graph = target.write().graph
    hints, values = get_type_hints(target.function), dict(target.params)
    fields: dict[str, Any] = {n: (hints.get(n, Any), values.get(n, ...)) for n in target.setting_names}
    config = ConfigDict(extra="forbid", protected_namespaces=(), arbitrary_types_allowed=True)
    outputs = typed_outputs(graph, registry)[0]
    return {
        "task": target.name,
        "kind": "pipeline",
        "description": inspect.getdoc(target.function) or "",
        "inputs": _say(
            _link_ports(
                _ports_schema(f"{target.name} inputs", target.inputs, target.optional), target.inputs, given=True
            ),
            dict.fromkeys(target.optional, OPTIONAL),
            "Give",
        ),
        "params": create_model("Settings", __config__=config, **fields).model_json_schema(
            schema_generator=_SettingSchema
        ),
        "outputs": _link_ports(_ports_schema(f"{target.name} outputs", outputs), outputs, given=False),
        "steps": {
            n.id: {"task": n.task, "model": None if n.model is None else str(n.model)} for n in leaf_graph(graph).nodes
        },
    }


def _refs(task: str, catalogue: Catalogue) -> list[str]:
    """Return how a call names each model of `task`, in catalogue order."""
    return [str(e.ref) for e in catalogue.entries if task in e.tasks]


def _default_model(task: str, catalogue: Catalogue) -> str | None:
    try:
        entry = catalogue.default(task)
    except UnknownModel:
        return None
    return str(entry.ref)


def validate(
    target: Pipeline | Graph | str | Path | Mapping[str, Any], registry: Registry | None = None
) -> list[GraphIssue]:
    """Return the issues of a pipeline, graph, graph JSON text, JSON mapping or JSON file; empty when it is valid.

    Nothing is planned or run. `registry` is the declared tasks, the pipeline's own for a `Pipeline`.

    Raises:
        GraphFormatRetired: if the JSON declares a retired format.
        UnknownGraphKind: if the JSON names a node or edge kind this reader does not know.
        pydantic.ValidationError: if the JSON is not a `graph@2` document.
    """
    if isinstance(target, Pipeline):
        return validate_graph(target.graph(validate=False), registry or target.registry)
    if isinstance(target, Path):
        target = target.read_text(encoding="utf-8")
    return validate_graph(target if isinstance(target, Graph) else read_graph(target), registry or REGISTRY)


def built_pipelines(package: str = "senselab.pipelines") -> Iterator[tuple[str, Pipeline]]:
    """Yield each module of `package` by name with the pipeline it builds, as `packaged_pipelines` says."""
    root = importlib.import_module(package)
    for module in sorted(pkgutil.iter_modules(root.__path__), key=lambda m: m.name):
        if module.ispkg:  # `draft`
            continue
        found_module = importlib.import_module(f"{package}.{module.name}")
        with use(config=RunConfig(settings=getattr(found_module, "EXAMPLE", None) or {})):
            built = found_module.build()
        yield module.name, built


def packaged_pipelines(package: str = "senselab.pipelines") -> list[dict[str, Any]]:
    """Return the pipelines the modules of `package` build, by module name, as `{name, inputs, outputs, ...}`.

    Each also has `optional`, the inputs that may be left out, and `listing`.

    Each module's `build()` is called under an empty run config, or one with its `EXAMPLE` settings when it
    declares some (a pipeline whose settings have no default); `listing` is the pipeline's `listing()`, nothing runs.

    Raises:
        PipelineError: a module's pipeline is not valid.
    """
    found = []
    for name, built in built_pipelines(package):
        graph = built.graph()
        found.append(
            {
                "name": name,
                "inputs": dict(graph.inputs),
                "outputs": typed_outputs(graph, built.registry)[0],
                "optional": list(graph.optional),
                "listing": built.listing(),
            }
        )
    return found
