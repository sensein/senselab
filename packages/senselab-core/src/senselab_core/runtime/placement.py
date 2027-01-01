"""Placing a logical plan: each node's placement under a profile and its license set.

`place_nodes` picks each node's backend, resource class and device (`resolve_execution`) and validates its backend
params; `companion_models` gives the companions a call runs; `node_licenses` gives each node the union of its own
licenses and its upstream nodes'.
"""

import functools
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from typing import Any, Final

from pydantic import BaseModel, ValidationError
from senselab_worker.units import NS_PER_S

from senselab_core.kernel._base import refuse_unknown
from senselab_core.kernel.declare import BackendParams, BackendSpec, Registry, UnsupportedParams
from senselab_core.kernel.graph import NodePath, TaskNode, split
from senselab_core.kernel.graph import order as graph_order
from senselab_core.kernel.identity import ResolvedModel
from senselab_core.kernel.leaves import given_types, leaf_graph
from senselab_core.kernel.license import License, LicenseConflict, LicenseSet
from senselab_core.kernel.plan import LogicalPlan
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.keys import Placement, request_components
from senselab_core.runtime.model_languages import PARAM, refusal
from senselab_core.runtime.precision import PrecisionUnknown, precision_of
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, NoDevice, cpu_fallback, resolve_execution

logger = logging.getLogger("senselab")

_SAID: set[tuple[str, str, int, int]] = set()
"""The CPU fallbacks this process has warned of: task, backend, memory needed and the card's."""

HOUR_S: Final = 3600.0  # invariant: seconds in one hour


class BackendParamsMismatch(ValueError):
    """A node's `backend_params` entry its backend's schema rejects, or one naming a backend its task lacks."""

    def __init__(self, node: str, backend: str, errors: list[str]) -> None:
        """Name the node, the backend and each error."""
        super().__init__(f"node {node!r}: backend params for {backend!r} are refused: {'; '.join(errors)}")
        self.node = node
        self.backend = backend
        self.errors = errors


def check_backend_params(node: TaskNode, registry: Registry) -> None:
    """Validate every entry of `node`'s `backend_params` against its own backend, whichever backend will run.

    Raises:
        BackendParamsMismatch: an entry names a backend the task does not declare, or that backend rejects it.
    """
    _refuse_undeclared(node, registry)
    for backend in registry.backends(node.task):
        if backend.name in node.backend_params:
            _params(node, backend)


def _refuse_undeclared(node: TaskNode, registry: Registry) -> None:
    backends = {b.name: b for b in registry.backends(node.task)}
    for name in sorted(set(node.backend_params) - set(backends)):
        try:
            refuse_unknown("backend", [name], backends)
        except ValueError as err:
            errors = [str(err)]
            if owner := next((b.name for b in backends.values() if name in b.params.model_fields), None):
                errors.append(f"the first level is a backend name: write {{{owner!r}: {{{name!r}: ...}}}}")
            raise BackendParamsMismatch(node.id, name, errors) from err


def _problems(err: ValidationError) -> list[str]:
    """Return each error of `err` as its path, what is wrong and a value out of range."""
    out = []
    for error in err.errors():
        path = ".".join(map(str, error["loc"]))
        said = error["msg"] if error["type"] == "missing" else f"{error['msg']}, got {error['input']!r}"
        if error["type"] == "value_error":
            said = str(error["ctx"]["error"])
            if path and said.startswith((f"{error['loc'][-1]} ", f"{error['loc'][-1]}[")):
                out.append(path + said.removeprefix(str(error["loc"][-1])))
                continue
        out.append(f"{path}: {said}" if path else said)
    return out


@contextmanager
def from_store() -> Iterator[None]:
    """Add to a refused backend param how to go on: a stored plan is not changed.

    Raises:
        BackendParamsMismatch: the one raised inside, with that sentence.
    """
    try:
        yield
    except BackendParamsMismatch as err:
        hint = "a stored plan is not changed; plan again with the value corrected, and stored results are reused"
        raise BackendParamsMismatch(err.node, err.backend, [*err.errors, hint]) from err


def _params(node: TaskNode, backend: BackendSpec) -> BackendParams:
    """Return `node`'s params for `backend`: its entry over the backend's defaults, or those defaults."""
    try:
        return backend.params.model_validate(dict(node.backend_params.get(backend.name, {})))
    except ValidationError as err:
        raise BackendParamsMismatch(node.id, backend.name, _problems(err)) from err


def _check_input_bounds(node: Any, spec: Any, entry: CatalogueEntry | None) -> None:  # noqa: ANN401 - a TaskNode, a TaskSpec
    """Refuse a param bounded by the model's input that is above it, naming the node, the param and the limit."""
    if entry is None or entry.max_input is None or not spec.bounded_by_input:
        return
    params = spec.params.model_validate(dict(node.params))
    for name in spec.bounded_by_input:
        value = getattr(params, name)
        if value is not None and round(Fraction(value) * NS_PER_S) > entry.max_input.seconds_ns:
            limit = Fraction(entry.max_input.samples, entry.max_input.sampling_rate)
            raise UnsupportedParams(
                f"node {node.id!r}: {name}={value!r} is above the {float(limit):g} s "
                f"({entry.max_input.samples} samples at {entry.max_input.sampling_rate} Hz) model {entry.id!r} takes"
            )


def _models_that_take(
    task: str, placed: BackendSpec, given: BaseModel, registry: Registry, catalogue: Catalogue
) -> tuple[str, ...]:
    """Return the catalogue model ids of other backends of `task` that take `given`, in declaration order."""
    found: list[str] = []
    for backend in registry.backends(task):
        if backend.name == placed.name:
            continue
        if (backend.supports or backend.offers) and backend.unsupported(given):
            continue
        found += [e.id for e in catalogue.entries if task in e.tasks and backend.name in e.backends]
    return tuple(dict.fromkeys(found))


def place_nodes(
    plan: LogicalPlan, profile: ExecutionProfile, hardware: HardwareInfo, registry: Registry, catalogue: Catalogue
) -> dict[NodePath, Placement]:
    """Return each node's placement under `profile`, its backend params validated against the placed backend.

    A `slurm` substrate places onto the cluster's classes, so `hardware` is not consulted; a `local` one places onto
    the classes this host has. A node with no entry for its placed backend takes that backend's defaults. A node
    placed on the CPU for want of device memory (`cpu_fallback`) is warned of after all nodes are placed.

    Raises:
        BackendParamsMismatch: an entry names a backend the task does not declare, or the placed backend rejects it.
        NoBackend, NoDevice: as `resolve_execution`, naming the node.
        PrecisionUnknown: as `precision_of`, naming the node.
        UnsupportedParams: a param value the placed backend does not support, or a language the model is not for;
            names the node and the backend or the model.
    """
    here = None if profile.substrate.kind == "slurm" else hardware
    placed: dict[NodePath, Placement] = {}
    fallbacks: list[tuple[str, BackendSpec, int, int]] = []
    leaves = leaf_graph(plan.graph)
    wired = given_types(leaves, registry)
    for node in leaves.nodes:
        spec = registry.spec(node.task)
        try:
            placement = resolve_execution(
                spec,
                catalogue.entry_of(plan.models[node.id]),
                profile,
                here,
                registry,
                catalogue,
                functools.partial(_params, node.node),
                wired[node.id],
            )
            precision_of(placement.backend, plan.models[node.id], placement.device, catalogue)
        except (NoBackend, NoDevice, PrecisionUnknown) as err:
            raise type(err)(f"node {node.id!r}: {err}") from err
        entry = catalogue.entry_of(plan.models[node.id])
        if why := refusal(entry, dict(node.params).get(PARAM)):
            raise UnsupportedParams(f"node {node.id!r}: {why}")
        given = spec.params.model_validate(dict(node.params))
        refused = (placement.backend.supports or placement.backend.offers) and placement.backend.unsupported(given)
        if refused:
            others = _models_that_take(node.task, placement.backend, given, registry, catalogue)
            hint = f"; name a model that takes them, such as {', '.join(others)}" if others else ""
            raise UnsupportedParams(
                f"node {node.id!r}: backend {placement.backend.name!r} of {node.task!r} "
                f"does not take {'; '.join(refused)}{hint}"
            )
        _check_input_bounds(node, spec, entry)
        _refuse_undeclared(node.node, registry)
        placed[node.id] = replace(placement, **request_components(placement.backend))
        need = placement.backend_params.needed_device_memory(placement.backend.device_memory_bytes)
        if (
            need is not None
            and (card := cpu_fallback(placement.backend, profile, here, need_bytes=need, device=placement.device))
            is not None
        ):
            fallbacks.append((node.id, placement.backend, need, card))
    _warn_cpu_fallbacks(fallbacks)
    return placed


def _warn_cpu_fallbacks(fallbacks: Sequence[tuple[str, BackendSpec, int, int]]) -> None:
    """Log one warning of the CPU fallbacks for device memory not yet said in this process: a loop makes many calls."""
    new = [f for f in fallbacks if (f[1].task, f[1].name, f[2], f[3]) not in _SAID]
    if not new:
        return
    _SAID.update((backend.task, backend.name, need, card) for _, backend, need, card in new)
    listed = "; ".join(
        f"node {node!r} (task {backend.task!r}, backend {backend.name!r}): needs {need / 1e9:.1f} GB, "
        f"the graphics card has {card / 1e9:.1f} GB"
        for node, backend, need, card in new
    )
    logger.warning(
        "steps will run on the CPU, which may be very slow, because the graphics card has too little device memory: %s",
        listed,
    )


Companions = Mapping[str, ResolvedModel]
"""The companions a call runs, by role."""


def companion_models(backend: BackendSpec, params: BaseModel, catalogue: Catalogue) -> dict[str, ResolvedModel]:
    """Return the companions a call of `backend` with `params` runs, by role, each with its catalogue license if any."""
    return {
        c.role: c.resolved.model_copy(update={"license": catalogue.license_of(c.resolved)})
        for c in backend.companions_for(params)
    }


def companion_subject(backend: BackendSpec, role: str) -> str:
    """Return how a refusal names the companion of `role`, before its reference."""
    return f"{role!r}, a companion model backend {backend.name!r} of {backend.task!r} loads by itself:"


def check_companion_sources(
    profile: ExecutionProfile,
    catalogue: Catalogue,
    backends: Mapping[NodePath, BackendSpec],
    companions: Mapping[NodePath, Companions],
) -> None:
    """Raise `UnlistedSource` when a companion a node runs is not from an allowed source (`check_source`)."""
    for node_id, models in companions.items():
        for role, model in models.items():
            says = f"node {node_id!r}: {companion_subject(backends[node_id], role)} model"
            profile.check_source(model.ref, catalogue, says)


def node_licenses(
    plan: LogicalPlan,
    backends: Mapping[NodePath, BackendSpec],
    companions: Mapping[NodePath, Companions],
    env_license: Callable[[BackendSpec], License | None],
) -> dict[NodePath, LicenseSet]:
    """Return each node's license set: its env's record and its models', joined with every upstream node's.

    `backends` and `companions` give each node's backend and the companions it runs.

    A subject is `env of backend <task>/<name>` or `model <ref>`; one without a record maps to None.

    Raises:
        LicenseConflict: a subject is recorded with two records; names the node.
    """
    graph = leaf_graph(plan.graph)
    upstream: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        source, target = split(edge.source)[0], split(edge.target)[0]
        if source != "input" and target in upstream:
            upstream[target].add(source)
    sets: dict[NodePath, LicenseSet] = {}
    for node_id in graph_order(graph):
        backend = backends[node_id]
        own: dict[str, License | None] = {f"env of backend {backend.task}/{backend.name}": env_license(backend)}
        model = plan.models[node_id]
        for each in (*(() if model is None else (model,)), *companions[node_id].values()):
            own[f"model {each.ref}"] = each.license
        try:
            sets[node_id] = LicenseSet(records=own).union(*(sets[u] for u in sorted(upstream[node_id])))
        except LicenseConflict as err:
            raise LicenseConflict(err.subject, node_id) from err
    return sets
