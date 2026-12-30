"""The JSON Schema of a declared task: `json_schema`."""

from collections.abc import Collection, Mapping
from typing import Any

from pydantic import BaseModel
from pydantic.json_schema import GenerateJsonSchema

from senselab_core.kernel.declare import REGISTRY, WHOLE_KEY, Registry, TaskSpec, blocks

SCHEMA_DIALECT: str = GenerateJsonSchema.schema_dialect
"""The JSON Schema dialect of every generated schema: 2020-12."""


def json_schema(spec: TaskSpec, registry: Registry = REGISTRY) -> dict[str, Any]:
    """Return the JSON Schemas of `spec`'s inputs, params, outputs and each of its backends' params in `registry`.

    The result maps `inputs`, `params` and `outputs` to a schema each, and `backend_params` to a
    mapping of backend name to schema. Every schema names `SCHEMA_DIALECT` in `$schema`. A port's
    schema is titled by its kernel type name; its value's encoding is that type's format. An input that may be left
    out (`TaskSpec.optional`) is not required. A block's settings are
    optional, as a call gives only those that change, except in a block given whole.

    Raises:
        UnknownTask: if `spec` is not declared in `registry`.
    """
    return {
        "inputs": _ports_schema(f"{spec.name} inputs", spec.inputs, spec.optional),
        "params": _model_schema(spec.params),
        "backend_params": {b.name: _model_schema(b.params) for b in registry.backends(spec.name)},
        "outputs": _ports_schema(f"{spec.name} outputs", spec.outputs),
    }


def _model_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    for name in blocks(model):
        schema["properties"][name] = _partial(schema["properties"][name], schema["$defs"])
    return {"$schema": SCHEMA_DIALECT, **schema}


def _partial(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `schema` of a block with nothing required in it at any depth, but in a block given whole."""
    if schema.get(WHOLE_KEY):
        return dict(schema)
    ref = schema.get("$ref", "").rpartition("/")[2]
    out = {k: v for k, v in {**defs.get(ref, {}), **schema}.items() if k not in {"$ref", "required"}}
    if "properties" in out:
        out["properties"] = {n: _partial(p, defs) for n, p in out["properties"].items()}
    if isinstance(out.get("additionalProperties"), Mapping):
        out["additionalProperties"] = _partial(out["additionalProperties"], defs)
    return out


def _ports_schema(title: str, ports: Mapping[str, str], optional: Collection[str] = ()) -> dict[str, Any]:
    return {
        "$schema": SCHEMA_DIALECT,
        "title": title,
        "type": "object",
        "properties": {port: {"title": t} for port, t in ports.items()},
        "required": sorted(set(ports) - set(optional)),
        "additionalProperties": False,
    }
