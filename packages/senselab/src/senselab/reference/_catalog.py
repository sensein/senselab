"""The task catalogue of the docs site, `tasks.json`: one entry per declared task, read from `describe`."""

import importlib
import inspect
import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_jsonable_python
from senselab_core.kernel.declare import REGISTRY, Registry, TaskSpec
from senselab_core.runtime.call import input_binding
from senselab_core.runtime.catalogue import Catalogue

from senselab._api.describe import describe
from senselab._api.packaged import CATALOGUE

FORMAT = "senselab-tasks@1"
"""The format tag of `tasks.json`."""

MODALITIES = ("audio", "video", "text", "multimodal", "signal", "labels", "metrics")
"""The task namespaces, in the order the docs list them."""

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
    properties = schema.get("properties", {})
    return {
        name: {
            "type": type_text(properties.get(name, {})),
            "required": field.is_required(),
            "default": None
            if field.is_required()
            else to_jsonable_python(field.get_default(call_default_factory=True)),
            "description": field.description,
            "schema": properties.get(name, {}),
        }
        for name, field in model.model_fields.items()
    }


def _example(spec: TaskSpec, described: Mapping[str, Any]) -> str:
    call = described["call"]["example"]
    args = [_PLACEHOLDERS[input_binding(t)].format(port=p) for p, t in spec.inputs.items()]
    args += [f"{k}={v!r}" for k, v in call["params"].items()]
    values = [p for p, t in spec.inputs.items() if input_binding(t) == "value"]
    given = f"  # {', '.join(values)}: values an earlier call returned\n" if values else "\n"
    first_output = next(iter(spec.outputs))
    return (
        "import senselab as sl\n\n"
        f"result = sl.{described['callable']['function']}({', '.join(args)}){given}"
        f'{first_output} = result.outputs["{first_output}"]\n'
    )


def task_entry(name: str, registry: Registry = REGISTRY, catalogue: Catalogue | None = None) -> dict[str, Any]:
    """Return the catalogue entry of task `name`: what it does, its ports, params, backends, models and example."""
    spec = next(s for s in registry.tasks() if s.name == name)
    d = describe(name, registry, catalogue or CATALOGUE)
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
        "outputs": {p: {"type": spec.outputs[p]} for p in spec.outputs},
        "params": _params(spec.params, d["params"]),
        "params_description": inspect.getdoc(spec.params) or "",
        "constraints": d["constraints"],
        "backends": [
            {
                "name": b["name"],
                "version": b["version"],
                "stack": b["stack"],
                "devices": b["devices"],
                "device_memory_bytes": declared[b["name"]].device_memory_bytes,
                "env": {"kind": declared[b["name"]].env.kind, "name": declared[b["name"]].env.name},
                "license": b["license"],
                "supports": b["supports"],
                "params": _params(declared[b["name"]].params, d["backend_params"].get(b["name"], {})),
                "models": by_backend[b["name"]],
            }
            for b in d["backends"]
        ],
        "models": [
            {
                "id": m["id"],
                "revision": m["revision"],
                "backends": m["backends"],
                "license": {k: m["license"][k] for k in ("expression", "commercial_use", "copyleft", "gated")},
                "default": f"{m['id']}@{m['revision']}" == d["default_model"],
            }
            for m in d["models"]
        ],
        "default_model": d["default_model"],
        "example": {"python": _example(spec, d), "call": d["call"]["example"]},
        "page": f"tasks/{name}.html",
        "schema": f"tasks/{name}.json",
    }


def catalogue(registry: Registry = REGISTRY, models: Catalogue | None = None) -> dict[str, Any]:
    """Return `tasks.json`: its format and one `task_entry` per declared task, in declaration order."""
    return {"format": FORMAT, "tasks": [task_entry(s.name, registry, models) for s in registry.tasks()]}
