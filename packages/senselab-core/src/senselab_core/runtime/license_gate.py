"""What a run's license policy refuses: each model and backend tool a node uses, with the setting that allows it.

`judge` reads one backend's tool and models under a policy; `plan_refusals` does so for each node of a placed plan, and
`refuse` raises what it found. A model is `non-commercial` when its license forbids commercial use, and `unknown` when
it has no license record, its terms are unclear, or its license sets conditions on use. A backend is `non-commercial`
when a package of its env forbids commercial use.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from pydantic import BaseModel

from senselab_core.kernel.declare import BackendSpec, Registry
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.leaves import leaf_graph
from senselab_core.kernel.placement import PlanPlacement
from senselab_core.kernel.plan import LogicalPlan
from senselab_core.runtime.call import RunConfig, env_license, packaged
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry
from senselab_core.runtime.licenses import (
    NON_COMMERCIAL,
    UNKNOWN,
    LicensePolicy,
    LicenseRefused,
    allow_line,
    license_class,
    sets_conditions,
)
from senselab_core.runtime.placement import companion_models, companion_subject
from senselab_core.runtime.revision import card_license


@dataclass(frozen=True)
class Refusal:
    """One thing a policy refuses: the `name` that allows it (None when a license id is refused), and the text why."""

    name: str | None
    why: str


@dataclass(frozen=True)
class Judged:
    """What a policy says of one call: its refusals, and by the name of each thing it allowed, the entry that did."""

    refused: tuple[Refusal, ...] = ()
    accepted: Mapping[str, str] = field(default_factory=dict)


def terms_of(ref: ModelRef) -> str:
    """Return the address where the terms of the model `ref` are found: its repository, its package or its URL."""
    if ref.source == "hf":
        return f"https://huggingface.co/{ref.id}/tree/{ref.ref}"
    if ref.source == "package":
        name, _, rest = ref.id.partition("==")
        return f"https://pypi.org/project/{name}/{rest.partition('/')[0]}/"
    return ref.id


def _stated(model: ResolvedModel, unclear: str | None) -> str:
    """Return what is known of the license of `model`, for a person to read."""
    record = model.license
    if record is not None:
        return f"license {record.expression}; {unclear or record.source}"
    card = card_license(model.ref.id, model.identity) if model.ref.source == "hf" else None
    said = "" if card is None else f"; the model's card says {card}, which senselab has not checked"
    return f"senselab has no license record of it{said}"


def noncommercial_tools(backend: BackendSpec) -> tuple[str, ...]:
    """Return the packages of the env of `backend` whose license forbids commercial use, each with its license."""
    code = env_license(backend)
    records = packaged().lock_records
    if code is None or records is None or code.commercial_use != "no":
        return ()
    held = records(backend).items()
    return tuple(f"{n} ({r.expression}, {r.source})" for n, r in held if r is not None and r.commercial_use == "no")


def _of_tool(backend: BackendSpec, policy: LicensePolicy) -> tuple[Refusal | None, str | None]:
    if not (tools := noncommercial_tools(backend)):
        return None, None
    if (by := policy.accepted_by(backend.name, NON_COMMERCIAL)) is not None:
        return None, by
    why = f"backend {backend.name!r} of {backend.task!r} is {NON_COMMERCIAL}: it runs {', '.join(tools)}"
    return Refusal(backend.name, why), None


def judge(
    policy: LicensePolicy,
    backend: BackendSpec,
    params: BaseModel,
    model: ResolvedModel | None,
    catalogue: Catalogue,
) -> Judged:
    """Return what `policy` refuses and what it allowed of a call of `backend` with `params` and `model`."""
    models = {} if model is None else {f"model {model.ref}": model}
    for role, companion in companion_models(backend, params, catalogue).items():
        models[f"{companion_subject(backend, role)} model {companion.ref}"] = companion
    return judge_models(policy, backend, models, catalogue)


def judge_models(
    policy: LicensePolicy, backend: BackendSpec, models: Mapping[str, ResolvedModel], catalogue: Catalogue
) -> Judged:
    """Return what `policy` refuses and what it allowed of `backend` with `models`, each by how a refusal names it."""
    tool, by = _of_tool(backend, policy)
    refused = [] if tool is None else [tool]
    accepted = {} if by is None else {backend.name: by}
    if (
        policy.names_ids
        and (why := policy.refusal(f"the env of backend {backend.name!r}", env_license(backend))) is not None
    ):
        refused.append(Refusal(None, why))
    for subject, each in models.items():
        unclear = catalogue.unclear(each)
        kind = license_class(each.license, unclear)
        entry = None if kind is None else policy.accepted_by(each.ref.id, kind)
        if entry is not None:
            accepted[each.ref.id] = entry
        elif kind is not None:
            stated = f"{_stated(each, unclear)}. Terms: {terms_of(each.ref)}"
            if kind != UNKNOWN:
                held = f"{kind} terms"
            elif unclear is None and each.license is not None and sets_conditions(each.license.expression):
                held = "conditions on use"
            else:
                held = "unclear terms"
            why = f"{subject} has {held}: {stated}"
            refused.append(Refusal(each.ref.id, why))
            continue
        if policy.names_ids and (each.license is not None or entry is None):
            if (why := policy.refusal(subject, each.license)) is not None:
                refused.append(Refusal(None, why))
    return Judged(tuple(refused), accepted)


def allowed_choices(
    policy: LicensePolicy, task: str, params: Mapping[str, object], registry: Registry, catalogue: Catalogue
) -> tuple[str, ...]:
    """Return each backend of `task`, with each of its models, that takes `params` and that `policy` allows."""
    found = []
    given = registry.spec(task).params.model_validate(dict(params))
    for backend in registry.backends(task):
        if (backend.supports or backend.offers) and backend.unsupported(given):
            continue
        entries = [e for e in catalogue.entries if task in e.tasks and backend.name in e.backends]
        named: dict[str, CatalogueEntry | None] = {f"{e.id} ({backend.name})": e for e in entries}
        named = named or {backend.name: None}
        for name, e in named.items():
            model = None if e is None else ResolvedModel(ref=e.ref, identity=e.revision, license=e.license)
            if not judge(policy, backend, given, model, catalogue).refused:
                found.append(name)
    return tuple(found)


def plan_refusals(policy: LicensePolicy, logical: LogicalPlan, placement: PlanPlacement) -> tuple[Refusal, ...]:
    """Return what `policy` refuses of a placed plan, by node in graph order, with each task's allowed choices."""
    registry, catalogue = packaged().registry, packaged().catalogue
    found: list[Refusal] = []
    for node in leaf_graph(logical.graph).nodes:
        name = placement.nodes[node.id].backend
        backend = next((b for b in registry.backends(node.task) if b.name == name), None)
        if backend is None:
            continue
        params = registry.spec(node.task).params.model_validate(dict(node.params))
        refused = judge(policy, backend, params, logical.models[node.id], catalogue).refused
        if refused:
            others = ", ".join(allowed_choices(policy, node.task, node.params, registry, catalogue))
            said = f"Allowed for {node.task}: {others or 'no other backend'}"
            found += [Refusal(r.name, f"node {node.id!r}: {r.why}. {said}") for r in refused]
    return tuple(found)


def refusal_text(run: RunConfig, refusals: Iterable[Refusal]) -> str:
    """Return what the license policy of `run` refuses as text, one a line, and the setting that allows it.

    The setting is a whole `sl.use` line when `run` is the default but for what it accepts, else `accept` alone, so that
    it changes no other setting.
    """
    found = tuple(refusals)
    lines = [f"- {r.why}" for r in found]
    if names := {r.name for r in found if r.name is not None}:
        policy = run.license_policy
        names |= policy.accept
        if replace(run, licenses=None) == RunConfig() and replace(policy, accept=frozenset()) == LicensePolicy():
            lines += [
                "If your use meets the terms, allow it for what follows with this line, or give its `config=` to one "
                "`sl.run`; if you have set a run config, add this `accept` to its `LicensePolicy` instead:",
                allow_line(names),
            ]
        else:
            lines += [
                "If your use meets the terms, set this in the `LicensePolicy` of your own run config, and keep the "
                "other settings of both:",
                allow_line(names, run_config=False),
            ]
    return "\n".join(lines)


def refuse(run: RunConfig, refusals: Iterable[Refusal]) -> None:
    """Raise `LicenseRefused` with every one of `refusals`; do nothing when there is none."""
    if found := tuple(refusals):
        raise LicenseRefused(f"refused by the run's license policy:\n{refusal_text(run, found)}")


__all__ = [
    "Judged",
    "Refusal",
    "allowed_choices",
    "judge",
    "judge_models",
    "noncommercial_tools",
    "plan_refusals",
    "refusal_text",
    "refuse",
    "terms_of",
]
