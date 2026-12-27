"""The task catalogue of the docs site, `tasks.json`: one entry per declared task, read from `describe`."""

import importlib
import inspect
import json
import typing
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_jsonable_python
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry, TaskSpec
from senselab_core.runtime.call import input_binding, input_model
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.license_gate import noncommercial_tools
from senselab_core.runtime.licenses import license_class

from senselab._api.describe import describe, packaged_pipelines
from senselab._api.information import ABOUT, EXAMPLE_DATASET, PIPELINES, QUESTIONS, SAMPLES, Output
from senselab._api.packaged import CATALOGUE, packaged_registry

FORMAT = "senselab-tasks@2"
"""The format tag of `tasks.json`."""

MODALITIES = ("audio", "video", "text", "multimodal", "signal", "labels", "metrics")
"""The task namespaces, in the order the docs list them."""

SUFFIX_UNITS = {"_ns": "ns", "_ppm": "ppm", "_hz": "Hz", "_db": "dB"}
"""Name suffixes that state a unit, and that unit."""

_PLACEHOLDERS = {"path": '"path/to/{port}"', "text": '"{port} text"', "value": "{port}"}


def type_text(prop: Mapping[str, Any]) -> str:
    """Return a JSON Schema property's type in words: its enum values, alternatives, type and bounds."""
    if "enum" in prop:
        return " or ".join(f"`{json.dumps(v)}`" for v in prop["enum"])
    if "anyOf" in prop:
        return " or ".join(type_text(p) for p in prop["anyOf"])
    if "$ref" in prop:
        return str(prop["$ref"]).rsplit("/", 1)[-1]
    kind = str(prop.get("type", "any"))
    if kind == "array" and "items" in prop:
        kind = f"array of {type_text(prop['items'])}"
    bounds = ", ".join(f"{k} {prop[k]}" for k in ("minimum", "maximum", "exclusiveMinimum") if k in prop)
    return f"{kind} ({bounds})" if bounds else kind


def task_class(name: str, registry: Registry = REGISTRY) -> type:
    """Return the class whose declaration is task `name`."""
    spec = next(s for s in registry.tasks() if s.name == name)
    module = importlib.import_module(registry.module(name) or "")
    (found,) = [c for c in vars(module).values() if inspect.isclass(c) and getattr(c, "spec", None) is spec]
    return found


def _params(model: type[BaseModel], schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return each field of a params model as `{type, required, default, description, schema}`, typed by `schema`.

    A default made by a factory is called, so every optional param states its value.
    """
    properties, required = schema.get("properties", {}), schema.get("required", ())
    return {
        name: {
            "type": type_text(properties.get(name, {})),
            "required": name in required,
            "default": None if name in required else to_jsonable_python(field.get_default(call_default_factory=True)),
            "description": field.description,
            "schema": properties.get(name, {}),
        }
        for name, field in model.model_fields.items()
    }


def _example(spec: TaskSpec, described: Mapping[str, Any]) -> str:
    """Return a call of the task, an input read from `EXAMPLE_DATASET` when `SAMPLES` names a file for it."""
    call = described["call"]["example"]
    samples = SAMPLES.get(spec.name, {})
    repo, revision = EXAMPLE_DATASET
    fetches = [
        f'{port} = hf_hub_download("{repo}", "{path}", repo_type="dataset", revision="{revision}")'
        for port, path in samples.items()
    ]
    args = [p if p in samples else _PLACEHOLDERS[input_binding(t)].format(port=p) for p, t in spec.inputs.items()]
    args += [f"{k}={v!r}" for k, v in call["params"].items()]
    values = [p for p, t in spec.inputs.items() if input_binding(t) == "value"]
    given = f"  # {', '.join(values)}: values an earlier call returned\n" if values else "\n"
    first_output = next(iter(spec.outputs))
    imports = "from huggingface_hub import hf_hub_download\n\n" if fetches else ""
    return (
        f"{imports}import senselab as sl\n\n"
        + "".join(f"{f}\n" for f in fetches)
        + f"result = sl.{described['callable']['function']}({', '.join(args)}){given}"
        f'{first_output} = result.outputs["{first_output}"]\n'
    )


def columns(path: str) -> dict[str, str]:
    """Return the `module:ATTRIBUTE` mapping or name-unit pairs at `path` as column to unit.

    A `(group, unit)` value gives its unit.
    """
    module, attribute = path.split(":")
    found = dict(getattr(importlib.import_module(module), attribute))
    return {str(k): str(v[-1] if isinstance(v, tuple) else v) for k, v in found.items()}


def stored_fields(model: object, seen: frozenset[object] = frozenset()) -> dict[str, str]:
    """Return each field, at any depth of a kernel model, whose name ends in a unit suffix, with that unit."""
    if not isinstance(model, type) or not issubclass(model, BaseModel) or model in seen:
        return {}
    found = {n: SUFFIX_UNITS[s] for n in model.model_fields for s in SUFFIX_UNITS if n.endswith(s)}
    for field in model.model_fields.values():
        stack: list[object] = [field.annotation]
        while stack:
            annotation = stack.pop()
            stack.extend(typing.get_args(annotation))
            found |= stored_fields(annotation, seen | {model})
    return found


def output_entry(port_type: str, about: Output) -> dict[str, Any]:
    """Return an output port's entry: its type, what it measures, units, time resolution, columns and stored fields.

    `fields` names each field of the port's kernel type that carries a unit in its name, with that unit.
    """
    item = port_type.removeprefix("list[").removesuffix("]")
    return {
        "type": port_type,
        **about.model_dump(exclude={"columns"}),
        "columns": {backend: columns(path) for backend, path in about.columns.items()},
        "fields": stored_fields(input_model(item)),
    }


def _max_input_s(model_id: str, models: Catalogue) -> float | None:
    entry = next(e for e in models.entries if e.id == model_id)
    return None if entry.max_input is None else entry.max_input.samples / entry.max_input.sampling_rate


def _license(record: dict[str, Any] | None) -> dict[str, Any] | None:
    fields = ("expression", "commercial_use", "copyleft", "gated")
    return None if record is None else {k: record[k] for k in fields}


def _refused(backends: Iterable[BackendSpec], model_ids: Sequence[str], catalogue: Catalogue) -> list[str]:
    """Return the names of the models and tools of a task that a run refuses unless its license policy accepts them."""
    held = [e for e in catalogue.entries if e.id in model_ids]
    names = [e.id for e in held if license_class(e.license, e.unclear)]
    for backend in backends:
        if noncommercial_tools(backend):
            names.append(backend.name)
        for c in backend.companions:
            if license_class(catalogue.license_of(c.resolved), catalogue.unclear(c.resolved)):
                names.append(c.model.id)
    return list(dict.fromkeys(names))


def task_entry(name: str, registry: Registry = REGISTRY, catalogue: Catalogue | None = None) -> dict[str, Any]:
    """Return the catalogue entry of task `name`: what it tells you, its ports, params, backends, models, example."""
    spec = next(s for s in registry.tasks() if s.name == name)
    models = catalogue or CATALOGUE
    d = describe(name, registry, models)
    about = ABOUT[name]
    doc = inspect.getdoc(task_class(name, registry)) or ""
    inputs = d["inputs"]
    by_backend = {
        m: [m_["id"] for m_ in d["models"] if m in m_["backends"]] for m in (b["name"] for b in d["backends"])
    }
    declared = {b.name: b for b in registry.backends(name)}
    return {
        "name": name,
        "version": d["version"],
        "kind": d["kind"],
        "modality": name.split(".", maxsplit=1)[0],
        "summary": doc.split("\n\n")[0].replace("\n", " "),
        "description": doc,
        "questions": list(about.questions),
        "research_use": about.use,
        "limits": list(about.limits),
        "function": f"senselab.{d['callable']['function']}",
        "class": f"senselab.{d['callable']['class']}",
        "inputs": {
            p: {
                "type": spec.inputs[p],
                "required": p in inputs.get("required", ()),
                "given_as": inputs["properties"][p].get("description"),
            }
            for p in spec.inputs
        },
        "outputs": {p: output_entry(spec.outputs[p], about.outputs[p]) for p in spec.outputs},
        "params": _params(spec.params, d["params"]),
        "params_description": inspect.getdoc(spec.params) or "",
        "constraints": d["constraints"],
        "backends": [
            {
                "name": b["name"],
                "choose_when": about.backends[b["name"]],
                "version": b["version"],
                "stack": b["stack"],
                "devices": b["devices"],
                "device_memory_bytes": declared[b["name"]].device_memory_bytes,
                "env": {"kind": declared[b["name"]].env.kind, "name": declared[b["name"]].env.name},
                "license": b["license"],
                "supports": b["supports"],
                "params": _params(declared[b["name"]].params, d["backend_params"].get(b["name"], {})),
                "models": by_backend[b["name"]],
                "companions": [{**c, "license": _license(c["license"])} for c in b["companions"]],
            }
            for b in d["backends"]
        ],
        "models": [
            {
                "id": m["id"],
                "revision": m["revision"],
                "backends": m["backends"],
                "license": _license(m["license"]),
                "unclear": m["unclear"],
                "default": f"{m['id']}@{m['revision']}" == d["default_model"],
                "max_input_s": _max_input_s(m["id"], models),
            }
            for m in d["models"]
        ],
        "default_model": d["default_model"],
        "refused_by_default": _refused(declared.values(), [m["id"] for m in d["models"]], models),
        "example": {"python": about.example or _example(spec, d), "call": d["call"]["example"]},
        "page": f"tasks/{name}.html",
        "schema": f"tasks/{name}.json",
    }


def pipeline_entries() -> list[dict[str, Any]]:
    """Return each packaged pipeline with what it is for, its ports and its graph listing."""
    found = []
    for pipeline in packaged_pipelines():
        about = PIPELINES[pipeline["name"]]
        found.append(
            {
                "name": pipeline["name"],
                "questions": list(about.questions),
                "need": about.need,
                "steps": about.steps,
                "limits": list(about.limits),
                "inputs": pipeline["inputs"],
                "outputs": {p: output_entry(t, about.outputs[p]) for p, t in pipeline["outputs"].items()},
                "listing": pipeline["listing"],
                "page": f"pipelines.html#{pipeline['name']}",
            }
        )
    return found


def catalogue(registry: Registry | None = None, models: Catalogue | None = None) -> dict[str, Any]:
    """Return `tasks.json`: its format, the questions, one `task_entry` per task of `registry` and the pipelines.

    `registry` is by default the packaged tasks alone, whatever else the process has declared.
    """
    registry = packaged_registry() if registry is None else registry
    tasks = [task_entry(s.name, registry, models) for s in registry.tasks()]
    pipelines = pipeline_entries()
    questions = [
        {
            **q.model_dump(),
            "tasks": [t["name"] for t in tasks if q.id in t["questions"]],
            "pipelines": [p["name"] for p in pipelines if q.id in p["questions"]],
            "page": f"index.html#{q.id}",
        }
        for q in QUESTIONS
    ]
    repo, revision = EXAMPLE_DATASET
    return {
        "format": FORMAT,
        "example_dataset": {"repo": repo, "revision": revision},
        "questions": questions,
        "tasks": tasks,
        "pipelines": pipelines,
    }
