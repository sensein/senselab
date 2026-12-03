"""What a stored result records: its outputs' identity, its execution context and the agent that computed it.

Outputs are a mapping of JSON values (what `canonical_scalar` accepts, in exact `list`, `tuple` and
`str`-keyed `dict` containers) and plain numpy arrays, nested to any depth. In the encoded form each
array is replaced by `{"$array": <sha256 of its canonical .npy>}`, so `$array` is a reserved key.
The output identity is `"output:" + identity_digest("output@3", encoded form)`.
"""

from collections.abc import Mapping
from typing import cast

import numpy
from senselab_worker import _raw_digest
from senselab_worker.canonical import ARRAY_TOKEN, Walk, canonical_npy_bytes, canonical_scalar
from senselab_worker.digest import identity_digest

from senselab_core.kernel import prov as kprov
from senselab_core.kernel.identity import ExecutionContext, ModelIdentity, OutputIdentity
from senselab_core.runtime.vocabulary import core_vocabulary

CONTEXT_FORMAT = "execution-context@4.0"
"""The format of an execution context as a record holds it."""
ARRAY_TAG = ARRAY_TOKEN
"""The reserved key of an encoded array: `{"$array": <sha256 of its canonical .npy>}`."""


def _encode(value: object, walk: Walk) -> object:
    if type(value) is numpy.ndarray:
        a = value
        return walk.enter(a, lambda: {ARRAY_TAG: _raw_digest.bytes_digest("npy@1", canonical_npy_bytes(a))})
    if type(value) is dict:
        d = cast("dict[str, object]", value)
        if ARRAY_TAG in d:
            raise ValueError(f"{ARRAY_TAG!r} is a reserved key in stored outputs")
        return walk.enter(d, lambda: {k: _encode(v, walk) for k, v in d.items()})
    if type(value) is list or type(value) is tuple:
        items = cast("list[object] | tuple[object, ...]", value)
        return walk.enter(items, lambda: [_encode(v, walk) for v in items])
    return canonical_scalar(value)


def output_identity(outputs: Mapping[str, object]) -> OutputIdentity:
    """Return the output identity of `outputs`: `"output:" + identity_digest("output@3", encoded form)`.

    Raises:
        TypeError: on a value that is neither a canonical JSON value nor a plain numpy array.
        ValueError: on a container that contains itself, a reserved `$array` key, a value `jcs_dumps`
            refuses, or an array dtype `canonical_npy_bytes` refuses.
    """
    return "output:" + identity_digest("output@3", _encode(dict(outputs), Walk()))


def context_record(context: ExecutionContext) -> dict[str, object]:
    """Return `context` as an `execution-context@4.0` record: its format tag and its fields."""
    return {"format": CONTEXT_FORMAT, **context.model_dump(mode="json")}


def agent_record(model: ModelIdentity | None, context: ExecutionContext) -> kprov.Record:
    """Return the software agent that computes a call of `model` in `context`.

    It carries `senselab:envLock`, so an env at another lock is another agent, `senselab:license`, the env's code
    license when the context records one, and, for a call with a model,
    `senselab:modelSource`: `hf:<id>@<commit>` for a hub model, else `url` or `local`.
    """
    attributes: dict[str, object] = {"senselab:envLock": context.env_lock}
    if context.env_license is not None:
        attributes["senselab:license"] = context.env_license.model_dump(mode="json")
    if model is not None and context.model_source is not None:
        hub = context.model_source == "hf"
        attributes["senselab:modelSource"] = f"hf:{model.id}@{model.identity}" if hub else context.model_source
    return kprov.agent(core_vocabulary(), types=["senselab:SoftwareAgent"], attributes=attributes)
