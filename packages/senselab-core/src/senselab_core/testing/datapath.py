"""Meters of a coordinator's data path: the payload bytes its pool encodes and the entry bytes its store's reads open.

`metered(session)` puts both on a `PoolSession` for a block. Only this process is metered: a pool worker decodes and
reads with its own codec and store.
"""

import contextlib
import json
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

ENTRY_JSON = "entry.json"
"""The member every entry read opens first, whose `members` list the rest."""
CONTEXT_JSON = "context.json"
"""The member every entry read opens after `ENTRY_JSON`."""


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def opened_bytes(doc: Mapping[str, Any], outputs: Collection[str] | None, entry_json: int) -> int:
    """Return the bytes a read of the entry whose `entry.json` is `doc` (`entry_json` bytes) opens for `outputs`.

    None opens every member; otherwise `context.json` and the members the named outputs' encodings refer to.
    """
    members = doc["members"]
    if outputs is None:
        names = set(members)
    else:
        names = {CONTEXT_JSON} | {n for o in outputs for n in _strings(doc["outputs"][o]) if n in members}
    return entry_json + sum(int(members[n]["size"]) for n in names)


class PayloadMeter:
    """A pool's job codec that counts the bytes and jobs it encodes; it decodes and is named as the one it wraps."""

    def __init__(self, codec: Any) -> None:  # noqa: ANN401 - a pydra JobCodec
        """Wrap `codec`."""
        self.inner = codec
        self.name = codec.name
        self.bytes = 0
        self.jobs = 0

    def encode(self, job: Any) -> tuple[bytes, str]:  # noqa: ANN401 - a pydra Job
        """Return the wrapped codec's encoding of `job`, counted."""
        data, media = self.inner.encode(job)
        self.bytes += len(data)
        self.jobs += 1
        return data, media

    def decode(self, data: bytes, store: Any) -> Any:  # noqa: ANN401 - a pydra Job and store
        """Return the wrapped codec's job of `data`."""
        return self.inner.decode(data, store)


class ReadMeter:
    """A store's entry format that counts the bytes its reads open (`opened_bytes`) and its context reads."""

    def __init__(self, entry_format: Any) -> None:  # noqa: ANN401 - a bound pydra EntryFormat
        """Wrap `entry_format`."""
        self.inner = entry_format
        self.bytes = 0
        self.reads = 0
        self.contexts = 0

    def read(self, entry: Any, *args: Any, outputs: Collection[str] | None = None, **kwargs: Any) -> Any:  # noqa: ANN401
        """Return the wrapped format's read of `entry`, its opened bytes counted from its `entry.json`."""
        stored = self.inner.read(entry, *args, outputs=outputs, **kwargs)
        with entry.open_read(ENTRY_JSON) as f:
            raw = f.read()
        self.bytes += opened_bytes(json.loads(raw), outputs, len(raw))
        self.reads += 1
        return stored

    def context(self, entry: Any) -> Any:  # noqa: ANN401 - a pydra StorageDir and its context
        """Return the wrapped format's context of `entry`, its `context.json` bytes counted."""
        found = self.inner.context(entry)
        self.bytes += len(found[1])
        self.contexts += 1
        return found

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - the wrapped format's
        """Return the wrapped format's attribute."""
        return getattr(self.inner, name)


@dataclass(frozen=True)
class Meters:
    """The meters of one block: the pool's payloads and the store's reads."""

    payloads: PayloadMeter
    reads: ReadMeter


@contextlib.contextmanager
def metered(session: Any) -> Iterator[Meters]:  # noqa: ANN401 - a PoolSession
    """Meter `session`'s pool codec and store reads for the block, then restore them."""
    pool, store = session.pool, session.store
    codec, entry_format = pool.codec, store.format
    meters = Meters(PayloadMeter(codec), ReadMeter(entry_format))
    pool.codec, store.format = meters.payloads, meters.reads
    try:
        yield meters
    finally:
        pool.codec, store.format = codec, entry_format
