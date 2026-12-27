"""`Env.host`: a backend's `handle` called in this process, on the state it loaded, held until `close`."""

import contextlib
import gc
import importlib
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from senselab_worker.codec import validate_message
from senselab_worker.device_check import require_device
from senselab_worker.device_peak import cuda_in_use, torch_meter
from senselab_worker.faults import PASS_THROUGH, FaultClass, ProtocolError, error_record, item_error_record
from senselab_worker.serve import Loaded

from senselab_core.runtime import request_reports
from senselab_core.runtime.worker_client import WorkerFatal, item_error


class HostWorkerClosed(RuntimeError):
    """A request to a host worker whose state `close` released."""


class Tally:
    """The requests a loaded state has answered, and the seconds its first load took: what each request reports."""

    def __init__(self) -> None:
        """Count no request and no load."""
        self._lock = threading.Lock()
        self.answered = 0
        self.load_s: float | None = None

    def loaded(self, seconds: float) -> None:
        """Record a load of `seconds`, unless one is recorded."""
        with self._lock:
            if self.load_s is None:
                self.load_s = seconds

    def next(self) -> tuple[int, float | None]:
        """Return the requests answered before this one, and the load's seconds while none was answered."""
        with self._lock:
            return self.answered, self.load_s if not self.answered else None

    def count(self) -> None:
        """Count one request answered."""
        with self._lock:
            self.answered += 1


class HostWorker:
    """`Env.host`: the backend module's `handle` called in this process on the state its `load` returned.

    `run` returns what `WorkerClient.run` returns for the same module, `init`, items and params, except that values
    are passed as they are rather than through their wire form. The state is loaded at construction, after torch's
    allocator cache is emptied with CUDA in use, and released by `close`; requests are counted in `tally` (a new one
    when None). What the load added is kept: this process's resident bytes by `resident_bytes` (`load_host_bytes`,
    None where it or the reader is None) and torch's reserved device bytes (`load_device_bytes`).
    """

    def __init__(
        self,
        module: str,
        *,
        init: dict[str, Any],
        size_of: Callable[[object], int],
        tally: Tally | None = None,
        resident_bytes: Callable[[], int | None] | None = None,
    ) -> None:
        """Check `init["device"]` (`require_device`), import `module` and load `init`; `size_of` gives its bytes.

        Raises:
            ValueError: if `init` uses the reserved key `array_dir`.
            WorkerFatal: if importing `module` or loading fails, as a worker reports it.
        """
        if "array_dir" in init:
            raise ValueError("init key 'array_dir' is reserved")
        self.device: str = init.get("device") or "cpu"
        self._size_of = size_of
        self._tally = tally if tally is not None else Tally()
        with _fatal():
            require_device(init.get("device"))
            backend = importlib.import_module(module)
            read = resident_bytes or (lambda: None)
            began = time.perf_counter()
            if (cuda := cuda_in_use()) is not None:
                cuda.empty_cache()
            rss, reserved = read(), _reserved()
            self._loaded: Loaded | None = Loaded(backend.load, backend.handle, dict(init))
            self._tally.loaded(time.perf_counter() - began)
            grown = read()
            self.load_host_bytes = None if rss is None or grown is None else max(0, grown - rss)
            self.load_device_bytes = max(0, _reserved() - reserved)
        self.closed = False

    @property
    def state(self) -> object:
        """The loaded state; None once closed, or once its model was refused."""
        return None if self._loaded is None else self._loaded.state

    def state_bytes(self) -> int:
        """Return the bytes the held state counts (`size_of`); 0 once closed, or once its model was refused.

        Raises:
            ValueError: `size_of` returns anything but a non-negative int.
        """
        if self._loaded is None or self._loaded.refused is not None:
            return 0
        size = self._size_of(self._loaded.state)
        if type(size) is not int or size < 0:
            raise ValueError(f"state_bytes must return a non-negative int, got {size!r}")
        return size

    def run(self, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
        """Run one request in this process and return one result per item, in order, as `WorkerClient.run` does.

        Raises:
            ValueError: if `items` or `params` are malformed.
            HostWorkerClosed: the state was released.
        """
        held = self._loaded
        if held is None:
            raise HostWorkerClosed("the host worker's state was released by close; load it again")
        try:
            validate_message({"id": "in-process", "items": items, "params": params}, "request")
        except ProtocolError as exc:
            raise ValueError(f"malformed request: {exc}") from exc
        since_load, load_s = self._tally.next()
        entries, device = torch_meter(lambda: held.answer(items, params))
        self._tally.count()
        request_reports.record(len(items), since_load=since_load, load_s=load_s, device=device)
        return [
            item_error(item["id"], item_error_record(entry["error"]))
            if "error" in entry
            else {"id": item["id"], **entry}
            for item, entry in zip(items, entries)
        ]

    def close(self) -> None:
        """Release the state, and the device memory torch caches for it."""
        if self.closed:
            return
        self.closed, self._loaded = True, None
        gc.collect()
        if (cuda := cuda_in_use()) is not None:
            cuda.empty_cache()


def _reserved() -> int:
    """Return the device bytes torch's caching allocator reserves; 0 without CUDA in use."""
    cuda = cuda_in_use()
    return 0 if cuda is None else int(cuda.memory_reserved())


@contextlib.contextmanager
def _fatal() -> Iterator[None]:
    """Raise a failure to import or load the backend as the `WorkerFatal` a worker reports for it."""
    try:
        yield
    except PASS_THROUGH:
        raise
    except BaseException as exc:  # noqa: BLE001 - every import or load failure is fatal, as in a worker
        record = error_record(exc)
        raise WorkerFatal({**record, "fault": FaultClass(record["fault"])}) from exc
