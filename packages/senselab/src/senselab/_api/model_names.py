"""The models of a tool by short name (`sl.video.body_pose.models`), and the table that they and `sl.models` print."""

import re
import textwrap
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ParamSpec, Protocol, TypeVar, cast

from senselab_core.kernel._base import closest
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Registry
from senselab_core.runtime.call import packaged
from senselab_core.runtime.catalogue import Catalogue, CatalogueEntry
from senselab_core.runtime.licenses import allow_line
from senselab_core.runtime.training_data import training_text, training_word

from senselab._api.default_models import RULE, default_model, gpu_use, refused_names

LINE_WIDTH = 100
"""The characters of a line of the text under a table."""
GIVES_WIDTH = 44
"""The characters of a line of a table's last column."""

Given = ParamSpec("Given")
Returned = TypeVar("Returned")
Returned_co = TypeVar("Returned_co", covariant=True)
Listed = TypeVar("Listed", bound="Models")
Models_co = TypeVar("Models_co", bound="Models", covariant=True)


def names_of(task: str) -> dict[str, str]:
    """Return the models of `task` in the catalogue as `{short name: the text a call names it by}`."""
    return {e.name: str(e.ref) for e in packaged().catalogue.entries if e.name and task in e.tasks}


class Models:
    """The models of a tool, each a member by its short name.

    A member is the text that `model=` takes: the id of the model and its commit. Print the object for the table of the
    models, with the default and its reason.
    """

    __slots__ = ("_task",)

    def __init__(self, task: str) -> None:
        """Hold the name of the tool."""
        self._task = task

    if not TYPE_CHECKING:  # a type checker knows the members that the generated class declares

        def __getattr__(self, name: str) -> str:
            """Return the model named `name`.

            Raises:
                AttributeError: the tool has no such model; the message has the names there are.
            """
            if name.startswith("_"):
                raise AttributeError(name)
            names = names_of(self._task)
            if name in names:
                return names[name]
            near = closest(name, names)
            meant = f" Did you mean {near[0]!r}?" if near else ""
            raise AttributeError(f"{self._task} has no model {name!r}; its models are {', '.join(names)}.{meant}")

    def __dir__(self) -> list[str]:
        """Return the names."""
        return sorted(names_of(self._task))

    def __repr__(self) -> str:
        """Return the table."""
        return models_text(self._task, packaged().catalogue)


class WithModels(Protocol[Given, Returned_co, Models_co]):
    """The function of a tool that has models: called as before, with the models under `models`."""

    @property
    def models(self) -> Models_co:
        """The models of the tool, by short name."""

    def __call__(self, *args: Given.args, **kwargs: Given.kwargs) -> Returned_co:
        """Run the tool."""


def with_models(
    models: Listed,
) -> Callable[[Callable[Given, Returned]], WithModels[Given, Returned, Listed]]:
    """Return a decorator that gives a generated function its `models`."""

    def decorate(function: Callable[Given, Returned]) -> WithModels[Given, Returned, Listed]:
        plain: Any = function.__func__ if isinstance(function, staticmethod) else function
        plain.models = models
        return cast("WithModels[Given, Returned, Listed]", plain)

    return decorate


@dataclass(frozen=True)
class Choice:
    """A model of a tool, with what it asks of a user.

    `gpu` is `gpu_use` of the backends that serve it. `refused` names what a run with it refuses until its terms are
    accepted: the model, a model its backend loads, or a tool.
    """

    task: str
    entry: CatalogueEntry
    gpu: str
    refused: tuple[str, ...]

    @property
    def name(self) -> str:
        """The short name, or the text a call names the model by when the catalogue states none."""
        return self.entry.name or str(self.entry.ref)

    @property
    def cells(self) -> tuple[str, ...]:
        """The cells of the model's row, in the order of `HEADER`."""
        license_id = self.entry.license.expression.replace("LicenseRef-", "")
        return (
            self.name,
            "yes" if self.task in self.entry.default_for else "",
            f"{license_id} *" if self.refused else license_id,
            training_word(self.entry.training_data),
            "needed" if self.entry.license.gated else "no",
            self.gpu,
            self.entry.gives_in(self.task),
        )


HEADER = ("name", "default", "license", "training data", "sign-up", "GPU", "what it gives")


def choices(task: str, catalogue: Catalogue, registry: Registry = REGISTRY) -> list[Choice]:
    """Return the models of `task`, in catalogue order."""
    found = []
    backends = registry.backends(task) if any(s.name == task for s in registry.tasks()) else ()
    for entry in (e for e in catalogue.entries if task in e.tasks):
        serving = [b for b in backends if b.name in entry.backends]
        refused = tuple(refused_names(serving[:1], [entry], catalogue))
        found.append(Choice(task, entry, gpu_use(serving), refused))
    return found


class ModelRecords(list[dict[str, Any]]):
    """The records of `sl.models`, a list that prints as a table."""

    def __init__(self, records: Iterable[dict[str, Any]], text: str) -> None:
        """Hold the records and the table of them."""
        super().__init__(records)
        self._text = text

    def __repr__(self) -> str:
        """Return the table."""
        return self._text


def runs_alone(backends: Iterable[BackendSpec]) -> str | None:
    """Return the name of the backend that a call without a model runs, when it is one that takes no model."""
    return next((b.name for b in backends if not b.models), None)


def models_text(task: str | None, catalogue: Catalogue) -> str:
    """Return the table of the models of `task`, or of every tool when None, and what to know of them below it."""
    if task is None:
        return _all_text(catalogue)
    found = choices(task, catalogue)
    if not found:
        return f"{task} has no model to choose."
    chosen = default_model(task, REGISTRY.backends(task), catalogue)
    if chosen is not None:
        said = f"The default is {chosen.entry.name or chosen.entry.id}. {_plain(chosen.text, found)}"
    elif any(task in c.entry.default_for for c in found):
        said = RULE
    elif alone := runs_alone(REGISTRY.backends(task)):
        said = f"Name no model and backend {alone} runs, which needs none."
    else:
        said = "There is no default, so name one."
    parts = [_aligned(HEADER, [c.cells for c in found]), _wrapped(said)]
    if refused := [c for c in found if c.refused]:
        lines = [f"  {c.name}: {allow_line(c.refused)}" for c in refused]
        parts.append("\n".join(["* A run refuses it until you accept the terms:", *lines]))
    known = (_wrapped(f"  {c.name}: {training_text(c.entry.training_data)}", "    ") for c in found)
    parts.append("\n".join(["Training data:", *known]))
    if any(c.entry.name for c in found):
        parts.append(f"To take one: model=sl.{task}.models.<name>")
    return "\n\n".join(parts)


def _all_text(catalogue: Catalogue) -> str:
    """Return one table of the models of every tool."""
    found = [c for task in sorted({t for e in catalogue.entries for t in e.tasks}) for c in choices(task, catalogue)]
    below = [RULE]
    if any(c.refused for c in found):
        below.append("* A run refuses it until you accept the terms.")
    below.append(
        "sl.models(<tool>) has the reason of a default, the training data, and how to accept the terms of a model."
    )
    if alone := sum(not e.tasks for e in catalogue.entries):
        below.append(f"Not in the table: {alone} models that a tool loads by itself. They are in the records.")
    return "\n\n".join([_aligned(("tool", *HEADER), [(c.task, *c.cells) for c in found]), "\n".join(below)])


def _plain(text: str, found: Iterable[Choice]) -> str:
    """Return markdown `text` with the address in place of each link, and the models of `found` by short name."""
    for c in found:
        text = text.replace(f"`{c.entry.id}`", c.name)
    return re.sub(r"\[[^]]*\]\((\S+?)\)", r"\1", text)


def _wrapped(text: str, indent: str = "") -> str:
    return textwrap.fill(text, LINE_WIDTH, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)


def _aligned(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Return a table in columns of equal width, its last column wrapped."""
    rows = list(rows)
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header) - 1)]
    lines = []
    for row in [header, ["-" * w for w in [*widths, GIVES_WIDTH]], *rows]:
        last = textwrap.wrap(row[-1], GIVES_WIDTH) or [""]
        lead = "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=False))
        lines += [f"{lead}  {last[0]}".rstrip(), *(" " * (len(lead) + 2) + more for more in last[1:])]
    return "\n".join(lines)
