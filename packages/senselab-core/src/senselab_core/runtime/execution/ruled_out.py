"""Which stored results a run cannot reuse because the identity rules of a type they use changed (`other_slice`)."""

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.runtime.execution.portable import other_slice, refuses
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

logger = logging.getLogger("senselab")

REASON = "the identity rules of a type they use changed, or they were stored without the types they use"
"""Why a stored result is ruled out."""


class RuledOut:
    """The keys among those asked for whose every result in a store is of other identity rules than a policy's.

    A key is asked for once, on up to `threads` threads: the store lists its entries and reads their recorded contexts.
    """

    def __init__(self, store: PortableStore, policy: IdentityPolicy, threads: int) -> None:
        """Hold what the keys are asked under."""
        self._store, self._policy, self._threads = store, policy, threads
        self._asked: set[str] = set()
        self._told = 0
        self._nodes: set[str] = set()
        self.keys: set[str] = set()

    def ask(self, keys: Iterable[str]) -> None:
        """Add to `keys` each of the given keys that is ruled out."""
        new = [k for k in dict.fromkeys(keys) if k not in self._asked]
        self._asked.update(new)
        if new:
            with ThreadPoolExecutor(max_workers=self._threads) as pool:
                self.keys.update(k for k, out in zip(new, pool.map(self._ruled_out, new), strict=True) if out)

    def _ruled_out(self, key: str) -> bool:
        """Whether `key` has results, all of other rules; False when the store cannot be read, which its job meets."""
        try:
            stored = self._store.stored(key)
        except OSError:
            return False
        results = [context for _, context, _ in stored if not refuses(context)]
        return bool(results) and all(other_slice(context, self._policy) for context in results)

    def before(self, node: str, keys: Iterable[str]) -> None:
        """Ask for the `keys` of jobs of `node` about to be sent, and log it once when one is ruled out."""
        known = len(self.keys)
        self.ask(keys)
        if len(self.keys) > known and node not in self._nodes:
            self._nodes.add(node)
            logger.warning("node %s: stored results cannot be reused and are computed again: %s", node, REASON)

    def tell(self) -> None:
        """Log how many keys are ruled out, when that is another number than this logged last."""
        if len(self.keys) != self._told:
            self._told = len(self.keys)
            logger.warning("%d stored results cannot be reused and are computed again: %s", self._told, REASON)
