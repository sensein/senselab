"""Why a task has the default model it has: the one text of the task pages, the model reference, and `describe`."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from senselab_core.kernel.declare import BackendSpec
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry, UnknownModel, WhyDefault
from senselab_core.runtime.license_gate import noncommercial_tools
from senselab_core.runtime.licenses import license_class

RULE = "A default model is chosen because most people can use it, not for best performance."
NOT_COMPARED = "No more accurate model is recorded here."


@dataclass(frozen=True)
class DefaultModel:
    """The default model of a task, and what it asks of a user by its records.

    `refused` names what a run refuses until its terms are accepted: the model, a model its backend loads, or a tool.
    """

    entry: CatalogueEntry
    said: WhyDefault
    sign_up: bool
    needs_gpu: bool
    refused: tuple[str, ...]

    @property
    def exceptions(self) -> tuple[str, ...]:
        """What keeps some people from using it, one phrase each."""
        named = " and ".join(f"`{name}`" for name in self.refused)
        parts = {
            "it needs a sign-up on Hugging Face": self.sign_up,
            f"a run refuses {named} until you accept the terms": self.refused,
            "it needs an NVIDIA GPU": self.needs_gpu,
        }
        return tuple(text for text, holds in parts.items() if holds)

    @property
    def compared(self) -> str:
        """The more accurate model with its numbers, or that none is recorded."""
        if (better := self.said.more_accurate) is None:
            return NOT_COMPARED
        return f"More accurate where it was measured: `{better.model}`, {better.measured} ([source]({better.source}))."

    @property
    def text(self) -> str:
        """The rule, where this default departs from it, why it is the default, and how it compares."""
        departs = f"This one is an exception: {', and '.join(self.exceptions)}." if self.exceptions else ""
        return " ".join(filter(None, (RULE, departs, f"Why this one: {self.said.why}", self.compared)))


def default_model(task: str, backends: Sequence[BackendSpec], catalogue: Catalogue) -> DefaultModel | None:
    """Return the default model of `task`, None for a task with none or whose catalogue entry does not say why."""
    try:
        entry = catalogue.default(task)
    except UnknownModel:
        return None
    if (said := entry.why_default.get(task)) is None:
        return None
    serving = [b for b in backends if b.name in entry.backends]
    return DefaultModel(
        entry,
        said,
        sign_up=entry.license.gated,
        needs_gpu=gpu_use(serving) == "needed",
        refused=tuple(refused_names(serving[:1], [entry], catalogue)),
    )


def gpu_use(backends: Iterable[BackendSpec]) -> str:
    """Return how the `backends` of a model use a GPU: `needed`, `optional`, or `not used`.

    It is needed when all of them run on an NVIDIA GPU only.
    """
    devices = [set(b.devices) for b in backends]
    if devices and all(d == {"cuda"} for d in devices):
        return "needed"
    return "optional" if any(d - {"cpu"} for d in devices) else "not used"


def refused_names(
    backends: Iterable[BackendSpec], entries: Iterable[CatalogueEntry], catalogue: Catalogue
) -> list[str]:
    """Return the names of the models and tools that a run refuses unless its license policy accepts them.

    They are those of `entries`, the tools of `backends`, and the models these load beside the one a call names.
    """
    names = [e.id for e in entries if license_class(e.license, e.unclear)]
    for backend in backends:
        if noncommercial_tools(backend):
            names.append(backend.name)
        for c in backend.companions:
            if license_class(catalogue.license_of(c.resolved), catalogue.unclear(c.resolved)):
                names.append(c.model.id)
    return list(dict.fromkeys(names))
