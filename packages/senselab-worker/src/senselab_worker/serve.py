"""The worker side of the wire protocol: handshake, request loop and per-item result lines."""

import os
import platform
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy

from senselab_worker import WIRE_VERSION, runtime_identity
from senselab_worker.codec import (
    MAX_LINE_BYTES,
    LineTooLarge,
    dump_line,
    from_wire,
    parse_line,
    to_wire,
    validate_message,
)
from senselab_worker.device_check import require_device
from senselab_worker.device_peak import Meter, torch_meter
from senselab_worker.faults import (
    PASS_THROUGH,
    ArrayIntegrityError,
    ProtocolError,
    ResponseTooLarge,
    ValueTooLarge,
    error_record,
    item_error_record,
)
from senselab_worker.model_key import ModelKey, check_model_key
from senselab_worker.precision import PrecisionMismatch, computing, forwards, weights_dtype

Load = Callable[[dict[str, Any]], object]
Handle = Callable[[object, list[dict[str, Any]], dict[str, Any]], list[dict[str, Any]]]

EXIT_FATAL = 1


def model_key(backend: str, init: dict[str, Any]) -> ModelKey | None:
    """Return the `ModelKey` `init` names for `backend`: its model's identity, device and dtype; None without.

    Raises:
        ProtocolError: `init` names a model without a string `identity`, `device` and `dtype`.
    """
    if "model" not in init:
        return None
    model, device, dtype = init["model"], init.get("device"), init.get("dtype")
    identity = model.get("identity") if isinstance(model, dict) else None
    if not (isinstance(identity, str) and isinstance(device, str) and isinstance(dtype, str)):
        raise ProtocolError(
            "an init naming a model names its identity, device and dtype as strings; "
            f"got model {type(model).__name__}, device {type(device).__name__}, dtype {type(dtype).__name__}"
        )
    return (backend, identity, device, dtype)


def checked_load(load: Load, backend: str) -> Load:
    """Return `load` given `init`, once the model key `init` names (`model_key`) is checked.

    An init naming no model loads directly. The returned load raises `ProtocolError` for a partial or malformed
    model, device or dtype, and `ValueError` when the model identity is not a commit or weights digest.
    """

    def through(init: dict[str, Any]) -> object:
        key = model_key(backend, init)
        if key is not None:
            check_model_key(key)
        return load(init)

    return through


class Loaded:
    """A backend's loaded state, answering requests in the precision its init names.

    The backend is given the dtype of its weights as `init["dtype"]`; TF32 is allowed as the precision says while it
    loads and answers (`computing`). The first request that runs a forward has its forwards read (`forwards`), and on
    CUDA the flags every request leaves are compared. A model found not to run in that precision, by `load` or a
    request, is refused: that request and every later one answer each item with the `PrecisionMismatch`; the state is
    dropped and neither is called again. A state whose `reads_forwards` is False runs a model that refuses hooks on its
    modules: its forwards are not read.
    """

    def __init__(self, load: Load, handle: Handle, init: dict[str, Any]) -> None:
        """Load the state from `init`; raises what `load` does, a `PrecisionMismatch` aside."""
        self.precision: str | None = init.get("dtype")
        self.refused: PrecisionMismatch | None = None
        self._handle = handle
        self._read = False
        self._cuda = str(init.get("device")).startswith("cuda")
        self.state: object = None
        given = init if self.precision is None else {**init, "dtype": weights_dtype(self.precision)}
        with computing(self.precision):
            try:
                self.state = load(given)
            except PrecisionMismatch as refused:
                self._refuse(str(refused))

    def answer(self, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
        """Return one entry per item: `call_handle`'s, or the refusal."""
        entries: list[dict[str, Any]] = []
        if self.refused is None:
            watch = None if self._read or not getattr(self.state, "reads_forwards", True) else self.precision
            with computing(self.precision) as left, forwards(watch) as ran:
                entries = call_handle(self._handle, self.state, items, params)
            self._read = self._read or bool(ran)
            other = sorted((ran | left if self._cuda else ran) - {self.precision})
            found = [str(e["error"]) for e in entries if isinstance(e.get("error"), PrecisionMismatch)]
            if other:
                found = [
                    f"the model computed in {', '.join(other)}, but its backend declares {self.precision}: correct the "
                    "backend's `precision` for this device, or undo in its worker what the library set"
                ]
            if found:
                self._refuse(found[0])
        return entries if self.refused is None else [{"error": self.refused} for _ in items]

    def _refuse(self, why: str) -> None:
        """Drop the state and hold the refusal as a new exception: a raised one's frames hold the model."""
        self.refused, self.state = PrecisionMismatch(why), None


def serve(load: Load, handle: Handle, rx: BinaryIO, tx: BinaryIO, meter: Meter[Any] = torch_meter) -> int:
    """Serve the protocol, reading from `rx` and writing to `tx`; return the process exit code.

    `load(init)` is called once, after `require_device(init["device"])`, and returns the state (`Loaded`).
    `handle(state, items, params)` gets the decoded items (`{"id", "inputs"}`) and returns one `{"outputs": dict}`
    or `{"error": exception}` per item, in order. Each item's result is written as its own line, then `done`, which
    carries the request's device allocation peak and what stays allocated after it (`device_peak_bytes`,
    `device_allocated_bytes`) when `meter` measures them (CUDA in use), the requests the state answered before it
    (`since_load`) and, on the first one, the seconds the load took (`load_s`). Nothing an item or `handle` does ends
    the loop, except `KeyboardInterrupt` and `SystemExit`. Returns 0 on stop or EOF, and `EXIT_FATAL` after reporting
    a fatal error: a failed load, a granted device the env cannot use, or a line from the host
    that is not a valid message.
    """
    hello = {
        "wire": WIRE_VERSION,
        "runtime": runtime_identity(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pid": os.getpid(),
    }
    _write(tx, dump_line({"hello": hello}, "hello"))
    try:
        msg = _receive(rx)
        if msg is None or _is_stop(msg):
            return 0
        array_dir, init = _init(msg)
        require_device(init.get("device"))
        start = time.perf_counter()
        loaded = Loaded(load, handle, init)
        loaded_s = time.perf_counter() - start
        _write(tx, dump_line({"ready": {"load_s": loaded_s}}, "ready"))
        answered = 0
        while (msg := _receive(rx)) is not None and not _is_stop(msg):
            report = {"since_load": answered} | ({"load_s": loaded_s} if not answered else {})
            _respond(loaded, validate_message(msg, "request"), array_dir, tx, (meter, report))
            answered += 1
    except Exception as exc:
        _write(tx, dump_line({"error": error_record(exc), "fatal": True}, "fatal"))
        return EXIT_FATAL
    return 0


def _write(tx: BinaryIO, line: bytes) -> None:
    tx.write(line)
    tx.flush()


def _receive(rx: BinaryIO) -> dict[str, Any] | None:
    line = rx.readline(MAX_LINE_BYTES + 1)
    return parse_line(line) if line else None


def _is_stop(msg: dict[str, Any]) -> bool:
    """Whether `msg` is a stop; a `stop` key with any value but `true` is a `ProtocolError`."""
    return "stop" in msg and validate_message(msg, "stop") is msg


def _init(msg: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    init = validate_message(msg, "init")["init"]
    array_dir = Path(init["array_dir"])
    return array_dir, from_wire(init, array_dir=array_dir)


def _respond(
    loaded: Loaded, msg: dict[str, Any], array_dir: Path, tx: BinaryIO, measured: tuple[Meter[Any], dict[str, Any]]
) -> None:
    meter, report = measured
    items: list[dict[str, Any]] = msg["items"]
    entries: list[dict[str, Any]] = [{} for _ in items]
    shared: dict[str, numpy.ndarray] = {}
    device: tuple[int, int] | None = None
    try:
        params = from_wire(msg["params"], array_dir=array_dir, shared=shared)
    except ArrayIntegrityError as exc:
        entries = [{"error": exc} for _ in items]
    else:
        decoded: list[tuple[int, dict[str, Any]]] = []
        for i, item in enumerate(items):
            try:
                inputs = from_wire(item["inputs"], array_dir=array_dir, shared=shared)
                decoded.append((i, {"id": item["id"], "inputs": inputs}))
            except ArrayIntegrityError as exc:
                entries[i] = {"error": exc}
        if decoded:
            results, device = meter(lambda: loaded.answer([item for _, item in decoded], params))
            for (i, _), entry in zip(decoded, results):
                entries[i] = entry
    for item, entry in zip(items, entries):
        _write(tx, _result(msg["id"], item["id"], entry, array_dir))
    done: dict[str, Any] = {"id": msg["id"], "done": len(items), **report}
    if device is not None:
        done |= {"device_peak_bytes": device[0], "device_allocated_bytes": device[1]}
    _write(tx, dump_line(done, "done"))


def call_handle(
    handle: Handle, state: object, items: list[dict[str, Any]], params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return `handle(state, items, params)` as one `{"outputs": dict}` or `{"error": exception}` per item; total.

    Whatever `handle` raises becomes every item's error; a wrong-length result or a malformed entry becomes a
    `ProtocolError`. `KeyboardInterrupt` and `SystemExit` propagate. Workers and the host's in-process path both
    call it.
    """
    try:
        entries = handle(state, items, params)
    except PASS_THROUGH:
        raise
    except BaseException as exc:  # noqa: BLE001 - whatever handle raises is every item's error
        return [{"error": exc} for _ in items]
    if not (type(entries) is list and len(entries) == len(items)):
        error = ProtocolError("handle must return a list with one entry per item, in order")
        return [{"error": error} for _ in items]
    malformed = ProtocolError("handle's entry for this item is not one {'outputs': dict} or {'error': exception}")
    return [entry if _well_formed(entry) else {"error": malformed} for entry in entries]


def _well_formed(entry: object) -> bool:
    if type(entry) is not dict or len(entry.keys() & {"outputs", "error"}) != 1:
        return False
    if "notes" in entry and ("outputs" not in entry or type(entry["notes"]) is not list):
        return False
    return type(entry["outputs"]) is dict if "outputs" in entry else isinstance(entry["error"], BaseException)


def _result(request_id: str, item_id: str, entry: dict[str, Any], array_dir: Path) -> bytes:
    """Return the item's result line; total: a failure to encode or frame it becomes the item's error line."""
    head = {"id": request_id, "item": item_id}
    try:
        if "error" in entry:
            return dump_line({**head, "error": item_error_record(entry["error"])}, "result")
        wired = to_wire(entry["outputs"], array_dir=array_dir, at="outputs")
        notes = {"notes": entry["notes"]} if "notes" in entry else {}
        return dump_line({**head, "outputs": wired, **notes}, "result")
    except PASS_THROUGH:
        raise
    except (LineTooLarge, ValueTooLarge) as exc:
        record = error_record(ResponseTooLarge(f"result for item {item_id!r} exceeds {MAX_LINE_BYTES} bytes: {exc}"))
    except BaseException as exc:  # noqa: BLE001 - an item's encoding failure is that item's error
        record = error_record(exc)
    return dump_line({**head, "error": record}, "result")
