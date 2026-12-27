"""The values of a plan's graph inputs and the clocks each record gave its own on."""

from collections.abc import Iterator, Mapping

from senselab_core.kernel.identity import InputIdentity
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.execution.outputs import InputClocks, presented

ANCHORED = "anchored"
"""The key a source in memory has when a recording of its input was given a clock or a start of its own."""


def memory_of(source: object) -> str | None:
    """Return the identity a source in memory names (`GraphInputs.source`), None for a path or a JSON value."""
    if isinstance(source, Mapping) and set(source) - {ANCHORED} == {"memory"} and isinstance(source["memory"], str):
        return source["memory"]
    return None


class GraphInputs(Mapping[InputIdentity, object]):
    """The graph inputs of a run: each value once, by its content identity, and the clocks of each record's input.

    A value is held as a worker reads it (`outputs.presented`), so inputs of equal content on different clocks share
    it and it names none of them. The clock and the absolute start an input was given on belong to its record and
    port (`clocks`); a broadcast input's record is None, and every record reads it.
    """

    def __init__(self) -> None:
        """Hold no input."""
        self._values: dict[InputIdentity, object] = {}
        self._clocks: dict[tuple[str | None, str], tuple[InputClocks, ...]] = {}

    def add(self, record: str | None, port: str, identity: InputIdentity, value: object) -> None:
        """Hold `value`, of content `identity`, as input `port` of `record`."""
        self._values[identity] = presented(value, {})
        self._clocks[record, port] = tuple(InputClocks.of_port(value))

    def take(self, other: "GraphInputs", record: str | None, port: str, identity: InputIdentity) -> bool:
        """Hold input `port` of `record` as `other` holds it; return False when it lacks the value or its clocks."""
        clocks = other.clocks(record, port)
        if clocks is None or identity not in other:
            return False
        self._values[identity], self._clocks[record, port] = other[identity], clocks
        return True

    def clocks(self, record: str | None, port: str) -> tuple[InputClocks, ...] | None:
        """Return the clocks input `port` of `record` was given on, one per member of a list; None when not held."""
        return self._clocks.get((record, port), self._clocks.get((None, port)))

    def source(self, record: str | None, port: str, identity: InputIdentity) -> dict[str, object]:
        """Return what input `port` of `record`, held here, is read from in the run's record: `{"memory": identity}`.

        `ANCHORED` is added when a recording of it is on another clock than its own content's, or its start is known.
        """
        given = [(c.clocks.recording, c.frame) for c in self.clocks(record, port) or ()]
        own = any(r and f.anchors[r] != TimeAnchor(clock_id=r, absolute_start_ns=None) for r, f in given)
        return {"memory": identity, ANCHORED: True} if own else {"memory": identity}

    def __getitem__(self, identity: InputIdentity) -> object:
        """Return the value of content `identity`."""
        return self._values[identity]

    def __iter__(self) -> Iterator[InputIdentity]:
        """Iterate over the identities held."""
        return iter(self._values)

    def __len__(self) -> int:
        """Return the number of values held."""
        return len(self._values)
