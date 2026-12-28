"""A configured tool as a pydra task class, settled for a plan or a run."""

import functools
import typing
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any

from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import task_node
from senselab_core.kernel.identity import CallIdentity
from senselab_core.kernel.pipeline import Composable
from senselab_core.runtime.call import RunConfig, host_hardware, packaged, pin_model
from senselab_core.runtime.execution import nodes
from senselab_core.runtime.execution.executor import WorkerSpec
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.nodes import NodeInputs, NodeOutputs, port_input
from senselab_core.runtime.execution.providers import WORKER
from senselab_core.runtime.execution.workers import service_of
from senselab_core.runtime.keys import Call, call_identity_of, declared_slices, request_components, slice_identities
from senselab_core.runtime.placement import _params
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.vendor.pydra.compose import python
from senselab_core.vendor.pydra.engine.resident import ProvidedBy
from senselab_core.vendor.pydra.utils.typing import is_lazy

from senselab_core.runtime.execution.pipelines.types import PortParser, port_type


def _checked(declared: str, label: str) -> Callable[[object], object]:
    """Return a converter that lets a lazy value through pydra's check of the connection, and any value as it is."""
    wanted = port_type(declared)
    parser = PortParser(wanted, label=label) if wanted is not Any else None

    def check(value: object) -> object:
        if parser is not None and is_lazy(value) and value._type is not Any:  # type: ignore[attr-defined]
            parser(value)
        return value

    return check


def tool_class(spec: TaskSpec, given: NodeInputs | None = None, joined: frozenset[str] = frozenset()) -> Any:  # noqa: ANN401
    """Return the pydra task class of tool `spec`: `nodes.node_class` with no plan, its connections checked by type.

    A type is in no record, so the class gives the record of today's compiled node.
    """
    register_identity_digests()
    after: dict[str, Callable[[object], object]] = dict.fromkeys(spec.span_keyed, nodes.span_keyed)
    after |= dict.fromkeys(spec.source_keyed, nodes.source_keyed) | dict.fromkeys(joined, nodes.joined_lists)

    def converter(port: str) -> Callable[[object], object]:
        check, then = _checked(spec.inputs[port], f"{port!r} of {spec.name}"), after.get(port, lambda v: v)
        return lambda value: then(check(value))  # type: ignore[no-untyped-call]

    inputs: dict[str, Any] = {
        "worker": Annotated[Any, ProvidedBy(WORKER if given is None else given.provider, keyed=False)],
        "call": python.arg(type=Any, default=None),
        "carried": python.arg(type=Any, keyed=False, default=None),
        **{port_input(p): python.arg(type=Any, absent=spec.absent.get(p), converter=converter(p)) for p in spec.inputs},
    }
    if given is not None and given.environment is not None:
        inputs[nodes.ENVIRONMENT] = Any
    if given is not None and given.absent is not None:
        inputs[nodes.ABSENT_AT_PLAN] = Any

    def define(**batching: Any) -> Any:  # noqa: ANN401
        return python.define(
            nodes.run_node,
            version=nodes.NODE_VERSION,
            code_hash=nodes.CODE_HASH,
            inputs=dict(inputs),
            outputs=NodeOutputs.of(spec).declared(),
            name=nodes.NODE_NAME,
            **batching,
        )

    cls = define(batched=nodes.run_nodes, units=nodes.node_units)
    cls.senselab_unbatched = define()
    return cls


@dataclass(frozen=True)
class Settled:
    """What a tool's record holds beside its inputs: the call, and the worker's keyed part (backend, version, model)."""

    call: CallIdentity
    worker: WorkerSpec


def settled(tool: Composable, config: RunConfig, execution: ExecutionProfile) -> Settled:
    """Return the call `tool` makes, settled when it is configured: its model pinned, its backend chosen, no worker.

    Raises:
        MissingProfileSlice: the task reads a dataset's profile, which is known only when a run is planned.
    """
    spec, catalogue, registry = tool.spec, packaged().catalogue, packaged().registry
    params = spec.params.model_validate(dict(tool.params))
    model, entry = pin_model(spec.name, typing.cast(Any, tool.model), catalogue)
    node = task_node(
        "tool",
        task=spec.name,
        task_version=spec.version,
        params=params,
        backend_params=tool.backend_params,
        model=tool.model,
    )
    read = functools.partial(_params, node)
    here = host_hardware(execution.sizing.device_query_s)
    chosen = resolve_execution(spec, entry, execution, here, registry, catalogue, read)
    placement = replace(chosen, **request_components(chosen.backend))
    cut = declared_slices(spec, config.settings, None, params.model_dump())
    call = Call(spec, params, {}, model, slice_identities(cut), service_of(placement.backend, model))
    identity, backend = call_identity_of(call, placement), placement.backend
    worker = WorkerSpec(
        backend=backend.name, backend_version=backend.version, model=identity.model, env="?", device=placement.device
    )  # fmt: skip - the env and device are in no record
    return Settled(identity, worker)


def tool_task(tool: Composable, given: Settled, **values: object) -> Any:  # noqa: ANN401 - a pydra task
    """Return the pydra task of `tool` on `values` by port, settled as `given`."""
    return tool_class(tool.spec)(worker=given.worker, call=given.call, **{port_input(p): v for p, v in values.items()})
