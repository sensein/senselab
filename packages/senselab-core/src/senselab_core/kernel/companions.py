"""The companion models a backend loads beside the model of a call, and the rules for declaring them."""

from typing import TYPE_CHECKING, Annotated

from pydantic import AfterValidator, BaseModel, BeforeValidator

from senselab_core.kernel._base import Frozen, FrozenMapping, NonEmptyStr
from senselab_core.kernel._param_values import ParamValues, check_values, one_of
from senselab_core.kernel.identity import ModelRef, ResolvedModel

if TYPE_CHECKING:
    from senselab_core.kernel.declare import BackendSpec, TaskSpec


def _pinned(ref: ModelRef) -> ModelRef:
    ResolvedModel(ref=ref, identity=ref.ref)
    return ref


PinnedRef = Annotated[
    ModelRef,
    BeforeValidator(lambda v: ModelRef.parse(v) if isinstance(v, str) else v),
    AfterValidator(_pinned),
]
"""A reference, given as its text or itself, whose `ref` pins the weights: a commit, or the sha256 of a file."""


class Companion(Frozen):
    """A model a backend loads that a call does not name: its `role` in the worker, its pinned `model` and when it runs.

    `when` maps task params to the values the worker loads the companion for, all of which must hold; a companion loaded
    whatever the params has none. A worker reads it from `init["companions"][role]`, and names no commit or URL itself.
    """

    role: NonEmptyStr
    model: PinnedRef
    when: ParamValues = FrozenMapping({})

    @property
    def resolved(self) -> ResolvedModel:
        """The model as a call's is held: its reference and the identity of its weights."""
        return ResolvedModel(ref=self.model, identity=self.model.ref)

    def runs(self, params: BaseModel) -> bool:
        """Whether a call with `params` runs it."""
        return all(one_of(getattr(params, name), values) for name, values in self.when.items())


def check_companions(backend: "BackendSpec", task: "TaskSpec") -> None:
    """Refuse a role declared twice or a `when` that is not of `task`'s params."""
    seen: set[str] = set()
    for companion in backend.companions:
        if companion.role in seen:
            raise ValueError(f"backend {backend.name!r} declares companion role {companion.role!r} twice")
        seen.add(companion.role)
        says = f"backend {backend.name!r} runs companion {companion.role!r} for"
        check_values(says, companion.when, task.name, task.params)
