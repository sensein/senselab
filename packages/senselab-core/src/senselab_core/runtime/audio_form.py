"""The channels and rate a backend takes of audio, and the refusal at planning of recordings in another form."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from senselab_core.kernel.dataset import InputManifest
from senselab_core.kernel.declare import MODEL_RATE, BackendSpec, Registry
from senselab_core.kernel.graph import INPUT, Graph, leaf_graph, split
from senselab_core.kernel.identity import ResolvedModel
from senselab_core.kernel.placement import NodePlacement
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.call import ITEM_ID, ClocksGiven
from senselab_core.runtime.catalogue import Catalogue

Form = tuple[int, float]
"""The number of channels of a recording and its rate in Hz."""


@dataclass(frozen=True)
class Taken:
    """The audio the backend of a task takes from a graph input: its channels and rate in Hz, None for any.

    `name` is the input's; `rate_known` is False when the backend takes one rate and nothing says which.
    """

    name: str
    task: str
    backend: str
    channels: int | None
    rate: float | None
    rate_known: bool = True

    def takes(self, form: Form) -> bool:
        """Return whether a recording of `form` is taken, as far as is known."""
        channels, rate = form
        return self.channels in (None, channels) and self.rate in (None, rate)

    def __str__(self) -> str:
        """Return the sentence that says it."""
        channels = {None: "", 1: "mono "}.get(self.channels, f"{self.channels}-channel ")
        rate = "" if self.rate is None else f" at {self.rate:g} Hz"
        return f"{self.task} ({self.backend}) takes {channels}audio{rate}"


class OtherForm(ValueError, Refused):
    """Recordings in a form the backend of a task does not take.

    `taken` is what it takes, `forms` the other forms found, each with the ids of the recordings that have it, `total`
    how many recordings there are and `found` the sentence that says so; the message adds the way on.
    """

    def __init__(
        self, taken: Taken, forms: Mapping[Form, Sequence[str]], total: int, found: str, way: str | None = None
    ) -> None:
        """Hold the parts; without `way` it names the tasks to put before the task."""
        self.taken, self.forms, self.total, self.found = taken, dict(forms), total, found
        super().__init__(f"{found}. {way or self._steps()}")

    def _steps(self) -> str:
        steps = []
        if any(self.taken.channels not in (None, channels) for channels, _ in self.forms):
            steps.append(
                'signal.channels with op="mean", or op="select" if each channel holds one speaker'
                if self.taken.channels == 1
                else "signal.mask_by_label, which gives each speaker of a recording a channel"
            )
        if any(self.taken.rate not in (None, rate) for _, rate in self.forms):
            steps.append(f"signal.resample with target_rate={self.taken.rate:g}")
        return f"Before it, use {', and '.join(steps)}"

    def going(self, way: str) -> Self:
        """Return the same refusal with `way` as the way on."""
        return type(self)(self.taken, self.forms, self.total, self.found, way)

    def of_one(self, form: Form) -> Self:
        """Return the refusal of one recording of `form`, which names no recording."""
        return type(self)(self.taken, {form: self.forms[form]}, 1, f"{self.taken}; this has {_said(form)}")


def _said(form: Form) -> str:
    return f"{form[0]} channel{'' if form[0] == 1 else 's'} at {form[1]:g} Hz"


def _taken(name: str, backend: BackendSpec, model: ResolvedModel | None, catalogue: Catalogue) -> Taken:
    """Return the audio `backend` takes with `model` from input `name`; a model's rate is its catalogue entry's."""
    if backend.audio_rate != MODEL_RATE:
        return Taken(name, backend.task, backend.name, backend.audio_channels, backend.audio_rate)
    entry = catalogue.entry_of(model)
    stated = None if entry is None or entry.input is None else entry.input.targets().get("audio_rate")
    return Taken(name, backend.task, backend.name, backend.audio_channels, stated, rate_known=stated is not None)


def audio_taken(
    graph: Graph,
    placed: Mapping[str, NodePlacement],
    models: Mapping[str, ResolvedModel | None],
    registry: Registry,
    catalogue: Catalogue,
) -> list[Taken]:
    """Return the audio the placed backend of each node takes from each graph input the node reads.

    A node in a branch of a route is not among them, as only some recordings may reach it.
    """
    leaves = leaf_graph(graph)
    nodes = {n.id: n for n in leaves.nodes if not n.gates}
    found = []
    for (source, name), (node, port) in ((split(e.source), split(e.target)) for e in leaves.edges):
        if source != INPUT or node not in nodes:
            continue
        task = nodes[node].task
        backend = next(b for b in registry.backends(task) if b.name == placed[node].backend)
        if backend.inputs_for(registry.spec(task))[port] == "Audio":
            found.append(_taken(name, backend, models[node], catalogue))
    return found


def refuse_other_forms(taken: Iterable[Taken], manifest: InputManifest, given: ClocksGiven) -> None:
    """Refuse the recordings of `manifest` that a node reads from a graph input and does not take.

    Raises:
        OtherForm: naming the forms found, how many recordings have each, and the first of each.
    """
    for takes in taken:
        others: dict[Form, list[str]] = defaultdict(list)
        for row in manifest.rows:
            _, _, form = given[row.inputs[takes.name]]
            if form is not None and not takes.takes(form):
                others[form].append(row.id)
        if not others:
            continue
        total = len(manifest.rows)
        if [r.id for r in manifest.rows] == [ITEM_ID]:
            raise OtherForm(takes, others, total, "").of_one(next(iter(others)))
        found = ", ".join(f"{len(ids)} with {_said(f)} (such as {ids[0]!r})" for f, ids in sorted(others.items()))
        having = f"{sum(map(len, others.values()))} of {total} recordings have another form: {found}"
        raise OtherForm(takes, others, total, f"{takes}; {having}")
