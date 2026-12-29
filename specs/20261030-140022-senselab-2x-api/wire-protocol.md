# Wire protocol v3

The protocol between a host (`WorkerClient` in core) and a worker (`senselab_worker.serve`) in an
isolated env. `WIRE_VERSION = 3`. Closes R-37; implements I-2 (design §4.12) and the typed faults of
ADR-009.

**v3 against v2 (Phase 3 Task 15a; R-119, R-161, R-189).** The `init` record carries the
backend's device, its dtype and, for a call with a model, the model's identity, so a worker loads
through its process's `ModelCache` under `(backend module, identity, device, dtype)` (R-161); `dtype` is
removed before a backend's `load`, so no backend's `init` changes. A host
timeout is `WorkerTimeout`, a typed `resource` fault rather than a fallback-table `TimeoutError`, and
a worker killed by SIGKILL while its cgroup records an out-of-memory kill is `WorkerOOMKilled`, a
`resource` fault rather than `WorkerLost` (R-189, R-119). An error record's traceback holds 8 frames
in total across the cause chain, not 8 per exception (R-119). A v2 worker and a v3 host refuse each
other at the handshake.

**v2 against v1.** A response is one line per item result, then a `done` line, instead of one line
holding every result. The line budget therefore applies per item, and one large result can no
longer fail its batch-mates (R-68). Every message is checked by one validator on both sides, and
the error path is total (R-92). There is no migration: a v1 worker and a v2 host refuse each other
at the handshake.

A worker in an isolated env is given inputs as wire forms and answers wire forms as plain dicts, because it cannot import `senselab_core`; its module reaches the env by placement (ADR-009, worker placement), not by installing `senselab`.

## Framing

- One JSON object per line, UTF-8, terminated by `\n`. Wire JSON is not canonical (JCS is used
  only where something is hashed). It is written without `NaN` or `Infinity`; non-finite values
  travel in arrays. Numpy scalars are written as their `.item()`.
- The channel is private in both directions. The host starts
  `python -m senselab_worker.launch <backend_module>` with pipes on fd 0 and fd 1. Before the hello
  and before any backend code is imported, the launcher duplicates fd 0 and fd 1 to private,
  non-inheritable descriptors and serves the protocol on those; it then points fd 0 and `sys.stdin`
  at `/dev/null` and fd 1 and `sys.stdout` at stderr. A backend's prints cannot reach the protocol
  stream, and a child it starts with the default stdin (`subprocess.run(["ffmpeg", ...])`) reads
  `/dev/null`, not requests. A child made by `fork` without `exec` still holds the private
  descriptors. The backend module is imported during load.
- **Closed standard descriptors.** Whether fd 0, 1 or 2 was closed when the worker started is read
  from the interpreter's own record (`sys.__stdin__`, `__stdout__`, `__stderr__` is `None`), never
  from the descriptor table later: any file opened at start or during an import lands on the lowest
  free descriptor, so a closed fd 0 can be taken before the launcher runs. On Linux at 97cddd8b a
  worker started with fd 0 closed read a file held there as the channel (`'utf-8' codec can't
  decode byte 0xde`). H9d had added `importlib.resources`, and with it `tempfile` and `random`, to
  the import graph; the likely holder is `random`'s seed falling back to a cached `/dev/urandom`
  descriptor, which CPython keeps only where `getrandom` is refused (ENOSYS on kernels before
  3.17, EPERM under a restrictive seccomp profile, EAGAIN at early boot). That is unconfirmed: no
  Linux host was at hand, and `strace -f -e trace=openat,getrandom` beside a `readlink
  /proc/self/fd/0` probe would settle it. A `sitecustomize` holding files on the closed
  descriptors reproduces the class on every platform. As its first act the launcher opens
  `/dev/null` on each fd closed at start, replacing whatever was opened there since, and only then
  claims the channel. A start-time holder whose descriptor was replaced and that later closes it
  frees fd 0 again, so a backend's child could then inherit some later file as its stdin; the
  channel is unaffected. The package's `__init__`
  imports nothing, so the claim precedes every senselab and numpy import. A worker started with
  fd 0 closed reads end of file and exits 0 after its hello; one started with fd 1 closed writes
  its replies to `/dev/null`.
- stderr is never parsed. The host drains it continuously and keeps the last 100 lines, which it
  attaches to every fault it raises itself.
- A line longer than 16 MiB (`MAX_LINE_BYTES`, newline included), or one that is not a JSON
  object, or one holding a lone surrogate (an escaped `U+D800`-`U+DFFF` without its pair) in any
  key or string, is a protocol violation. The budget is per line, and so per item result; there is no
  aggregate budget for a response.
- **Strict values.** The reader (`parse_line`) refuses, as a protocol violation: a key repeated
  within one object; a number that is `NaN`, `Infinity` or overflows to infinity (`1e999`); and
  nesting deeper than 64 containers (`MAX_DEPTH`, counting the line's own object as depth 1).
- **One depth mechanism.** Every encoder and both sides of the wire count depth the same way, by
  entering each container through `canonical.entered` (which also refuses a container that
  contains itself) and checking it with `canonical.require_depth`: `parse_line`, `dump_line`,
  `to_wire` and `jcs_dumps`. Depth is always counted from the root of the line the value will sit
  on. `to_wire(value, at=slot)` therefore takes the slot it encodes for, and starts from that
  slot's envelope (`ENVELOPE`): `outputs` and `params` and `init` sit inside one container
  (`{"outputs": v}`, `{"params": v}`, `{"init": v}`), `inputs` inside three
  (`{"items": [{"inputs": v}]}`), and `line` is a whole message. An array reference is three
  containers tall (`ARRAY_REF_HEIGHT`: the `__array__` object, the reference object, its `shape`
  list). So a value that passes `to_wire` always passes `dump_line` and the reader's
  `parse_line` on that line, and a value that is too deep fails in `to_wire`, as that item's
  `WireValueError` (`content`), never later as a `ProtocolError`. Without the offset the band
  between the value's own bound and the line's bound (two levels for outputs, four for inputs)
  passed `to_wire` and then failed the line as infrastructure, or escaped `run()` on the host.
  *Amendment 2026-11-10 (R-113, the first full matrix run).* The reader also counts depth over the line's
  bytes before any parser runs (`canonical.require_json_depth`: the brackets outside strings, bound 64,
  root at depth 1), so the refusal is the same on every Python and no parser recursion limit is consulted;
  CPython 3.14's `json` no longer raises `RecursionError` at a fixed depth. It is the same `ProtocolError`,
  the same `fatal` and `EXIT_FATAL`, the message `wire line nests deeper than 64 containers`. The value walk
  above still bounds what is written. Not a protocol change: no version bump.
- **Bounded work.** `to_wire` encodes each distinct container and array once and charges every
  further use of it again, against a lower bound on the encoded bytes (one byte per value, a
  string's or key's length plus its quotes, brackets and separators). Once the charge exceeds
  `MAX_LINE_BYTES`, the value cannot fit one line, and `to_wire` raises `ValueTooLarge`
  (a `resource` fault). A shared subtree is therefore linear work however many paths reach it:
  `l = [l, l]` sixty times is 2^60 nodes as a tree, and is refused after about 22 levels and
  61 containers entered. On the worker an output refused this way, like one whose framed line is
  over budget, is that item's `ResponseTooLarge`; on the host an item whose inputs are refused
  this way is that item's `ValueTooLarge` and is not sent. Every container is entered through
  `canonical.entered`; `_Encoder` holds the open path, the finished containers and the bytes
  charged. `dump_line`'s depth check is linear in the same way: it records each container's height
  the first time it walks it and, on meeting it again, checks only the current depth plus that
  height, so a shared subtree is walked once however many paths reach it.
- **Aggregate budget on the host.** When the encodable items of a request do not fit one line
  together, the host measures the line's frame (the request with `params` and one empty item) and
  each item's wire size (`codec.wire_size`). An item whose own request line would exceed the budget
  is that item's `ValueTooLarge` (`resource`) and is left off; if `params` alone cannot fit, or the
  remaining items fit only one at a time, `run` raises `ValueTooLarge`, a `ValueError`, and sends
  nothing. No oversize path raises a plain `ValueError`.
- **One validator.** `validate_message(msg, kind)` is the schema of every message kind (`hello`,
  `init`, `ready`, `request`, `result`, `done`, `fatal`, `stop`). The writer calls it, through
  `dump_line(msg, kind)`, before every send, and the reader after every parse. Field types are
  exact: an integer is `type(v) is int`, so `true` and `1.0` are not integers; ids are strings of
  valid Unicode (no lone surrogates) of at most 1024 characters (`MAX_ID_CHARS`).
- Unknown keys inside a known message are ignored. A line that is not a valid message of the
  kind expected at that point is a protocol violation.
- One request is outstanding at a time. The host sends the next request only after it has read
  the response to the previous one; a second concurrent `run` on one client raises
  `ConcurrentUse` and sends nothing.

## Messages

| Direction | Kind | Shape |
|---|---|---|
| W → H | hello (first line) | `{"hello": {"wire": 3, "runtime": "<sha256>", "python": "3.10.14", "numpy": "1.23.5", "pid": 123}}`; `wire` and `pid` are ints, the others strings |
| H → W | init | `{"init": {"array_dir": "<abs path>", "device": "cpu", "dtype": "default", "model": {"source": "...", "id": "...", "identity": "<40 or 64 hex>"}, ...}}`; `model` only for a call with a model |
| W → H | ready | `{"ready": {"load_s": <int or float>}}` |
| H → W | request | `{"id": "<uuid>", "items": [{"id": "<item>", "inputs": {...}}], "params": {...}}`; item ids unique |
| W → H | result (one per item) | `{"id": "<uuid>", "item": "<item>", "outputs": {...}}` or `{"id": "<uuid>", "item": "<item>", "error": {...}}`; exactly one of `outputs` and `error`; the error is a complete error record |
| W → H | done | `{"id": "<uuid>", "done": <number of items>}`, with `"device_peak_bytes"` and `"device_allocated_bytes"` (non-negative ints, together) when the worker measured the request on a CUDA device, and `"since_load"` (non-negative int: the requests its model state answered before this one) with `"load_s"` (non-negative number: the load's seconds, only when `since_load` is 0) |
| W → H | fatal | `{"error": <any>, "fatal": true}` |
| H → W | stop | `{"stop": true}` |

## Handshake

1. The worker writes the hello as soon as it starts.
   - `runtime` is `runtime_identity()`: take the `*.py` files under the `senselab_worker` package
     root, as POSIX paths relative to that root, sorted by path. Concatenate, per file, the
     UTF-8 path, `\0`, the file bytes, `\0`; the hex sha256 of the concatenation is the identity.
   - `python`, `numpy` and `pid` are recorded in the execution context (ADR-002 §2); they do not
     gate the connection.
2. Lines that are not JSON objects before the first JSON object (a `.pth` file or
   `sitecustomize` printing at interpreter start, before the launcher claims fd 1) are logged and
   discarded. The first JSON object must be a valid hello (`validate_message`, so `"wire": true`
   or `1.0` is refused). The host accepts only if `wire` is the int `3` and `runtime` equals its
   own. Otherwise, or if the first JSON object is not a valid hello, or none
   arrives within 60 s while the worker is alive, it sends `{"stop": true}` and raises
   `ProtocolMismatch` (an `infrastructure` fault) naming both values. A worker that exits or
   closes its output before its hello is `WorkerLost` with its exit code, like a loss at any later
   point: `ProtocolMismatch` is only for a worker that answered wrongly or stayed silent. Nothing
   else is decoded.
3. The host sends `init`. `array_dir` is reserved; every other key is the backend's. The job engine
   (`workers.worker_init`) sends `device` (the placement's device kind), `dtype` (the precision the job
   records, `default` until a backend declares another) and, for a call with a model,
   `model: {source, id, identity}`, the pinned identity the backend loads by; a request's `params` are the
   task params with the backend params under `backend_params`. `dtype` is the launcher's: it is removed
   before the backend's `load` is called (`serve.backend_init`, `HOST_KEYS`), in a worker and in a host or
   server backend's in-process worker alike, so every backend's `init` is what it was under v2. `device`
   and `model` reach `load` as before. The validator does not type these keys.
4. The worker calls `load(init)` and answers `ready` with the load time in seconds, or `fatal`
   and exits non-zero. When `init` names a `model`, the launcher's load goes through the process's
   `ModelCache` (`serve.cached_load`) under `(backend module, identity, device, dtype)`: a key loaded
   before is served from the cache. An init naming a model whose `identity`, `device` or `dtype` is
   missing or not a string is refused as a `ProtocolError`, and an identity that is not a 40-hex commit
   or a 64-hex weights digest as a `ValueError`; both are `fatal` and nothing is loaded. An init naming
   no model loads directly.

## Requests and responses

- `id` is a UUID string; every reply line carries the same `id`. Item ids are unique within a
  request.
- **Reply.** The worker writes one `result` line per item, in item order, each naming its `item`,
  then `{"id": <request>, "done": <n>}` with `n` the number of items. A request with no items is
  answered by `done` alone. A worker whose backend has initialised CUDA in torch adds the request's device
  allocation peak and what stays allocated after it (`torch.cuda.max_memory_allocated` after a
  `reset_peak_memory_stats`, and `memory_allocated`) to `done`; the host records them for the request's
  thread (`request_reports`). They are optional and additive: a worker without CUDA in use
  sends neither (Phase 3 Task 20e). A worker also adds `since_load`, the requests its loaded state answered before
  this one, and on the first request after the load, `load_s`, the load's seconds as `ready` reported them. Both are
  optional and additive (Phase 3 Task 20R-5); a worker restart starts the count at 0 again, and a host-side model
  cache counts per cache entry, so an eviction and reload does too. A server backend is counted per attested server
  instance, by the consumer: one count for a server's address and attestation across every consumer in the process,
  so a second consumer of a warm server reports no load. A request that raised reports neither field. A fault class travels on each item's error record (`fault`):
  whatever `handle` raises becomes every item's error and the request still ends with its `done`. The host records a
  request's class in its `Observation` as `fault`: the class of the exception the host raised for the request where
  one raised, else the one class every item of the request failed with (Phase 3 Task 20R-7b); no wire field is added. The host reads exactly that sequence; a line with the wrong `id`,
  `item`, kind or count is a protocol violation.
- **Host line limit.** A client may take a `max_line_bytes` below `MAX_LINE_BYTES`. It bounds the
  lines the client sends and, after the hello, the reply lines it accepts: a longer reply is
  `LineTooLarge`, a `ProtocolError`, and the worker is discarded, since the worker budgets its
  items against its own limit and cannot fail that item alone (R-123).
- **Per-item budget.** An item whose result line would exceed `MAX_LINE_BYTES` is sent as that
  item's error, `{"type": "ResponseTooLarge", "fault": "resource", "gap": false, ...}`. Its
  batch-mates are unaffected. Large data travels as arrays.
- **Request budget.** A request is one line. The host leaves out items whose inputs fail to
  encode; if the request with the remaining items still exceeds `MAX_LINE_BYTES`, `run` raises
  `ValueError` and sends nothing, and the worker stays usable. The caller sends fewer items.
- **Totality.** A failure in one item never fails its batch-mates or the worker. Building an
  item's result line is total: any exception from encoding its outputs (`to_wire`) or framing the
  line (`dump_line`) becomes that item's error record, and an error record always fits the budget
  (its text fields are bounded and ids are at most 1024 characters). `serve` loops until stop or
  end of input; nothing an item or `handle` does ends it, except `KeyboardInterrupt` and
  `SystemExit`. This is pinned by a property test that drives the real `serve` with hostile
  `handle` behaviours (`test_serve_is_total_fuzz`).
- **Backend contract.** The backend module defines
  `load: Callable[[dict], object]` and `handle: Callable[[object, list[dict], dict], list[dict]]`;
  the launcher serves them.
  - `load(init)` returns the state, once.
  - `handle(state, items, params)` gets the decoded items (`{"id", "inputs"}`) and returns one dict
    per item, in item order: `{"outputs": {...}}`, or `{"error": exc}` with an exception instance
    for a per-item failure. `serve` adds the ids and classifies each `exc` by the fault table.
  - If `handle` raises any exception other than `KeyboardInterrupt` and `SystemExit`, including
    a `BaseException` subclass, every item gets that error, classified.
  - If it returns anything but exactly a `list` with one entry per item, no entry can be
    attributed to an item, and every item gets an `infrastructure` error of type `ProtocolError`.
  - In a list of the right length, an entry that is not exactly a `dict` with one of `outputs`
    (exactly a `dict`) and `error` (an exception instance) is that item's `ProtocolError`; the
    other entries are sent as they are.
  - Outputs are encoded by `to_wire`, which accepts exact types only: `dict` with `str` keys,
    `list`, `tuple`, the scalars `canonical_scalar` accepts (so a numpy scalar is its `.item()`),
    and exactly `numpy.ndarray`. Anything else, a non-finite float, a string that is not valid
    Unicode, a cycle or nesting past `MAX_DEPTH` is a `WireValueError`, a typed `content` fault.
- A line the worker cannot parse as a valid `init`, `request` or `stop` message is answered with
  `fatal` (`ProtocolError`), and the worker exits `EXIT_FATAL`. In particular a message with a
  top-level `stop` key whose value is not exactly `true` is such a violation, not a stop: the
  worker answers it with a `fatal` `ProtocolError` and exits `EXIT_FATAL`, never 0 and never
  without a reply (ruling H-R13). v3, like v2, has no non-fatal message-level error, so an invalid host
  message cannot be answered without ending the session.

## Kernel values

- An isolated worker never receives a kernel object. `run_call` replaces each kernel value among an item's inputs by
  its wire form (ADR-006, 2026-11-01 wire-forms amendment): a JSON object carrying `format: "<name>@<major>.<minor>"`
  and the value's fields, arrays as references. A file-backed recording arrives as its decoded samples and its file's
  source stamp, with its `identity` and `anchor` as the host holds them, so the worker reads no host file. A host worker is handed the
  values themselves.
- A worker returns an output on a port declared as a kernel type as that type's wire form. The host reads it with
  `from_wire_form` and refuses it, before storing, unless it reads as the declared type.

## Arrays

```json
{"__array__": {"path": "<array_dir>/<sha256>.npy", "sha256": "<hex>", "dtype": "<f4", "shape": [2, 16000]}}
```

- An object whose only key is `__array__` is an array reference; it may appear anywhere inside
  `init`, `inputs`, `params` or `outputs`. Every numpy array travels this way; none is inlined.
- The file is canonical `.npy` (ADR-006): version 1.0, C order, little-endian. The writer
  converts non-contiguous and big-endian arrays to that form, so `dtype` is always `<…` or `|…`.
  `sha256` is over the file bytes and names the file.
- Object and structured dtypes are refused with a `content` error (`WireValueError`): on the worker,
  for that item; on the host, before the request is sent.
- The writer writes to a temporary name `.<uuid4 hex>.tmp` in `array_dir` and renames, so a
  reader never sees a partial file and equal arrays share one file.
- A reference has exactly the four keys `path`, `sha256`, `dtype` and `shape`, and `shape` is a
  list of `int`: before W-7, `shape: [4.0]` or `[true]` read as `[4]` or `[1]` by Python `==`, and
  extra keys were ignored.
- The reader rejects a path that is not `<sha256>.npy` directly in `array_dir`. It opens the file
  with `O_NOFOLLOW | O_NONBLOCK` and requires a regular file, so a symlink or a FIFO is an
  `ArrayIntegrityError` and never blocks. It reads in chunks against the request deadline,
  recomputes the sha256 and checks `dtype` and `shape`, and requires the file to be exactly
  `npy_bytes` of the array it holds: the version 1.0 header the writer writes, C order,
  little-endian, nothing after the data. A big-endian, Fortran-order, version 2.0, re-padded or
  re-ordered header, or a trailing byte, is an `ArrayIntegrityError` even when its sha256 agrees,
  so the reader never returns an array the writer could not have written (XW-5). It loads the
  array into memory; it does not memory-map.
- **Decode failure scope.** On either side, a missing, unreadable or mismatched array fails only
  the item that references it, with an `infrastructure` error of type `ArrayIntegrityError`; on
  the worker, that item is not passed to `handle`. The same failure in `params` fails every item
  of the request; in `init` it is `fatal`.
- **Lifetime and ownership.** The host creates its own `array_dir` before spawning, with
  `mkdtemp(prefix="senselab-arrays-")` under a parent the caller may name; it never adopts an
  existing directory. It deletes only the names the runtime writes there (`<sha256>.npy` and
  `.<uuid4 hex>.tmp`), through the one deletion helper `remove_owned`, which removes a matching
  direct child without following symlinks, and a directory only if its name is a uuid4 hex (a
  staging directory the runtime made); a directory named like an array file is left. After each request it deletes every such file except
  those referenced by `init`, including files written for items that failed to encode. On close
  it deletes the rest and removes `array_dir` if it is then empty; any other name is left, with
  the directory, and logged. Cleanup failures are logged and never replace a result. The worker
  never deletes.

## Errors and faults

```json
{"type": "ContentFault", "message": "...", "fault": "content", "traceback": "...", "raised": {"error": "own", "at": []}, "gap": false}
```

- **Typed at the source (ADR-009).** A backend states a fault's class by raising
  `ContentFault`, `ResourceFault` or `InfrastructureFault` (or a subclass). These decide the class,
  in that precedence when an exception is more than one (`InfrastructureFault`, then
  `ResourceFault`, then `ContentFault`), and the record has `"gap": false`. `ProtocolError`,
  `ArrayIntegrityError` are `InfrastructureFault`s; `WireValueError` is a `ContentFault`;
  `ResponseTooLarge` is a `ResourceFault`.
- **Fallback.** Every other exception is classified by the table, by `isinstance`, first match
  wins, and its record always has `"gap": true`, whatever class it gets:

| Exception | `fault` |
|---|---|
| `ValueError`, `TypeError`, `KeyError` | `content` |
| `MemoryError`, `TimeoutError`, any class whose MRO has a class named `OutOfMemoryError` | `resource` |
| anything else | `infrastructure` |

- `gap: true` marks a classification gap; the host logs it. A gap is not a verdict on the item: a
  `KeyError` from a backend bug is `content` by the table, but its gap says the class was guessed
  (R-83; the executor's rule that a gap fault is never cached is Phase 3).
- **`refusal`** is `true`, and otherwise left out, when a backend itself gave an item a `ContentFault` as its `error`
  (`item_error_record`): it says that it does not take this item. No fault of the worker loop, of the wire, of an
  output or of the pool has it. A host that does not know the key ignores it.
- **The record is total** (`error_record`). `type` is the class name; `message` is `str(exc)`,
  else `repr(exc)`, else `<unprintable TypeName>`; `raised` names the class and the innermost code by installed code alone (ADR-006, 2026-12-29); `traceback` holds the 8 most recent frames in total
  across the cause chain (`TRACEBACK_FRAMES`), formatted under the same guard: the frames are spent
  from the raised exception outward along its causes and contexts, so a wrapped exception whose own
  traceback already has 8 frames shows its causes' messages without their frames (R-119). Each text field has every code point UTF-8 cannot encode, such as a lone
  surrogate from a `surrogateescape` filename, backslash-escaped, and is cut to 65 536 characters
  (`MAX_TEXT_CHARS`), so a record always encodes and always fits the line budget.
- Faults the host raises itself: `ProtocolMismatch`, `ProtocolError`, `WorkerLost` and
  `WorkerFatal` are `infrastructure`; a host timeout is `WorkerTimeout` (a `ResourceFault` and a
  `TimeoutError`, so `resource` with `gap: false`). A worker whose reaped exit code is `-9` (SIGKILL)
  while the cgroup v2 `memory.events` of the host process records more `oom_kill`s than when the
  client started is `WorkerOOMKilled` (`resource`, `gap: false`, carrying `returncode`), not
  `WorkerLost`; where no cgroup v2 file is readable (macOS, cgroup v1) an exit `-9` stays `WorkerLost`.
  `WorkerClient(memory_events=...)` names the file; the tests plant it. Each fails every item of the
  request in flight, and the worker is discarded. A pool worker bisects such a request (`execution.md`
  §3.2).
- **Fatal.** On a `fatal` line, during load or a request, the host raises
  `WorkerFatal(RuntimeError)` carrying the worker's error object; its fault is `infrastructure`,
  whatever the error object's `fault` says. The decode of a fatal's error object is total: `type`
  and `message` are kept when they are strings (else placeholders say what was received), and a
  missing or unknown `fault`, or a `gap` that is not a bool, makes the record `infrastructure`
  with `gap: true`. A fatal never loses the worker's message to a `ProtocolError`.

## Timeouts and shutdown

- Load and request timeouts are arguments to `WorkerClient` (default: none); the job engine passes
  the profile's `timeouts.load_s` and `timeouts.request_s` (R-189). One deadline covers
  each phase end to end: sending `init` and receiving `ready`; sending a request (by non-blocking
  writes, so a worker that has stopped reading cannot hold the host), receiving its response and
  reading its arrays. On expiry the host raises `WorkerTimeout` and stops the worker.
- **Process group.** The worker is started in a new session, so it leads its own process group,
  and the group is the unit of kill. The host notices the worker's exit without reaping it
  (`waitid(WNOWAIT)` on Linux, a kqueue `NOTE_EXIT` on macOS) and reaps it only after the group has
  been signalled, so the group id cannot be reused by another process while the host may still
  signal it. One wait does both: a reaper thread blocks in it, and every shutdown step asks the
  same wait without blocking before trusting the thread's record. The asking covers a reaper
  thread that cannot run, as during interpreter finalisation: at the Phase 1 exit (W-3) a client
  leaked to interpreter exit waited out its stop, term and kill graces, about 15 s, for an exit the
  thread never recorded, and logged the zombie group's EPERM as a survivor. A worker whose exit has
  not been observed is held; after its exit, whether it is still
  unreaped is asked of `waitid(WNOHANG|WNOWAIT)` (Linux) or `ps -o ppid=` within 2 s (macOS). If it
  was reaped by someone else, or that cannot be told, the group is not signalled, which is logged,
  and every wait stays bounded. Signal errors other than "no such process" (and, on macOS, EPERM
  for a group whose members are all zombies or exiting) are logged. Stopping
  the worker: on close, write `{"stop": true}` if the pipe takes it at once and wait for the worker
  to exit, leaving 3 s (`TERM_GRACE_S`) of the 10 s stop window (`STOP_GRACE_S`); then send SIGTERM
  and SIGCONT to the group and wait, for the rest of that window, until no live member remains;
  then SIGKILL the group and wait up to 5 s (`KILL_GRACE_S`); then stop the pipe readers within
  2 s (`JOIN_GRACE_S`). Pipes are closed only after that. `close()` returns within the sum of the
  three (`SHUTDOWN_BOUND_S`), also when called from another thread during a `run`, which then
  raises `WorkerLost`. A host fault skips the stop line.
- **Shutdown is a state machine (R-99).** It has two steps, stopping the group (stop line, closing
  the worker's stdin, signals, reaping the leader, stopping the pipe readers) and then, once no
  `run` is in flight, removing the client's files. Each step is recorded only after it completes,
  so an interrupted step runs again on the next `close()` or at the end of the `run`; every part
  of it is idempotent. On the main thread SIGINT and SIGTERM are held while shutdown runs and
  raised, in arrival order, after their handlers are restored. Held signals are not raised again
  when a wakeup fd is set (`signal.set_wakeup_fd`, as asyncio's signal handlers use), since its
  reader already saw them at arrival. The first SIGINT logs "stopping the worker; press Ctrl-C
  again to kill it now"; a second raises `KeyboardInterrupt` at once. That, or any other exception
  that interrupts the steps (another signal's handler, or one arriving before the handlers are
  swapped), SIGKILLs the group if its leader is still the client's unreaped child and then runs
  the steps again, with signals held, so the leader is reaped and the files removed before the
  exception propagates: a double Ctrl-C ends the shutdown in well under a second. If that
  finishing pass is interrupted too, it is logged, and the client's finaliser finishes the steps
  when it is collected; `__del__` runs every step not yet completed, not only for a client never
  closed. A constructor whose shutdown is cut short runs it again before raising, since its caller
  holds nothing to close.
  The H8c probe (XW-1) set the "terminated" flag before the kill and caught only `Exception`, so a
  second SIGINT during the SIGTERM wait left a SIGTERM-trapping group running with its client
  closed.
- **Re-entry.** `close()` called again on a thread already inside the shutdown, as from a signal
  handler (XW-2: a SIGUSR1 handler deadlocked on the non-reentrant shutdown lock), returns at once
  and the outer call finishes. `close()` called on the thread running `run`, again only possible
  from a signal handler, marks the client closed, wakes the run and returns; the run stops the
  worker on its own frame, never inside the handler, whose interrupted frame may hold a lock the
  shutdown needs; a `run` that has already read its replies returns them. The shutdown lock is
  acquired within the bound. The channel lock and the pipe readers' locks are taken without one,
  but each is held only around a non-blocking write or close. `close()` before the worker has
  started stops its start: the spawn is made under the shutdown lock and refused once the client
  is closed, and the constructor then raises `WorkerLost`.
- **Owner process.** A client records the pid that created it. In a process forked from that one
  (multiprocessing's `fork`, DataLoader workers), the copy is foreign: `close()` and collection
  close only the child's copies of its descriptors, and `run` raises `WorkerLost`. The child
  never writes the stop line into the shared stdin, signals the group or removes the array
  directory, all of which belong to the owner.
- **Closed under a run.** Every write to the worker's stdin is made under one channel lock, and only
  while the client is open; closing the stdin takes the same lock and then wakes a write waiting
  for the pipe. So a write never reaches a closed or recycled descriptor, and a `run` whose client
  is closed under it, at any point, raises `WorkerLost`, never a content fault (XW-3: `ValueError`
  from the closed stdin's `fileno()`).
- **Interruption schedule.** `worker_shutdown_schedule_test` first counts, on four paths, the
  main-thread calls of every boundary: construction, construction over a worker that exits during
  load, a timed-out `run` of a SIGTERM-ignoring worker, and an idle `close()`. The boundaries are
  `to_wire`, the start, handshake, send and receive, `_fail`, `_shutdown` and each of its steps,
  the stop line, the channel close, the leader probe, each group signal, each member wait,
  `_kill_group_now`, file removal, the pipe readers and `Popen.wait`. At every counted call it then
  injects, one case each, SIGINT, a double SIGINT, SIGTERM (whose handler closes the client and
  exits), a SIGUSR1 handler that closes the client, raises `SystemExit` or raises `RuntimeError`,
  `close()` on the same thread and `close()` on another. First calls run in the contract tier
  and later calls (the SIGKILL `_signal_group`, the second member wait) in the limits tier. Each
  case runs in a driver process under `faulthandler`, so a deadlock fails the case. With the graces
  shrunk, each must surface a typed outcome within the request timeout, the exit-code wait and
  two shutdown bounds computed from the shrunk graces. The group must be dead unless the client is
  still open. A constructor that raised must already have left nothing behind. After a final
  `close()`, no group member or grandchild may remain, the leader must be reaped and the array
  directory gone. Deleting the SIGKILL-and-finish fallback, or recording the stop before it
  completes, fails the contract tier.
- **Live member.** A member is live while it can still run user code: it is neither a zombie nor
  exiting. On macOS a member that has taken its fatal signal is first reparented to `launchd` with
  `P_WEXIT` set, still answers `kill(pid, 0)` and is shown with the `E` flag by `ps`, while
  `killpg(pgid, 0)` already answers EPERM for a group holding only such members and zombies. So
  when `close()` returns, members may still be finishing their exit or waiting to be reaped by
  `init`; neither is a survivor. Measured under a 40-60 process CPU load on a 10-core macOS host:
  4 of 80 timed-out forking workers still had a member in that state when `close()` returned, for
  0.6-5 ms. The lifecycle tests' probes (`senselab_core.testing.processes`) therefore read liveness from
  `ps` state, not from `killpg` errors: a test that read EPERM as alive asserted a state the OS
  does not reach by the time `close()` returns.
- **Supervision (Phase 3 Task 15b, R-120, P3-37).** Every process the host starts (a worker, a
  vLLM server) is launched through a `Supervisor` (`runtime/execution/supervisor.py`), which keeps
  a table of the groups it launched. A pool worker (`serve_pool`) enters one for its lifetime;
  any other process uses a process-wide one that supervises by group alone. On Linux the entered
  supervisor sets `PR_SET_CHILD_SUBREAPER`, so a descendant orphaned by its parent's exit (a fork
  that never execs, a `setsid` escapee whose parent has exited) is re-parented to the pool worker
  and enters the table, found in the kernel's list of the pool worker's own children. An orphan in
  a launched group is that group's member; any other is held for the groups launched when it was
  adopted, and is SIGKILLed once each of them is released (at once if there were none). The
  client releases its group after the group is gone and before it reaps the leader. While the
  supervisor adopts, group liveness is read from its table, never from `ps` or a scan of `/proc`:
  a group is live while its leader has not exited or one of its orphans has not, and a group it
  did not launch is never live to it. Orphans are reaped one by one, by pid, and their exit
  statuses recorded. A launched process is never adopted or reaped by the supervisor while its
  `Popen` has no return code, released or not, so its owner reaps it and reads its true status
  (the SIGKILL-under-OOM rule is unchanged). A group is dropped from the table, and from the
  keeper, when it is released or once its owner has reaped its leader by any path. If
  `PR_SET_CHILD_SUBREAPER` cannot be set, the supervisor logs a warning and supervises by group
  alone. Leaving the supervisor
  SIGKILLs every group and orphan it still holds and reaps them. Each launched group and adopted
  orphan is also recorded with a keeper process in its own session, one per supervisor, whether
  entered or process-wide, so a worker or server launched outside any pool worker is kept too;
  it SIGKILLs every group and orphan still recorded once
  the host has died, by any signal, on Linux and macOS. It reads each recorded process's start
  time (`/proc/<pid>/stat` field 22, else `ps -o lstart=`) and kills a pid only while it has that
  start time, and a group only while its leader has it or no process has the group's number, so
  a reused pid or pgid is never killed.
- **Limit.** Without an adopting supervisor (macOS, and any process that is not a pool worker), a
  descendant that calls `setsid` (or `setpgid`) leaves the group and is not reached. On macOS the
  pool worker supervises by process group and kills each launched group when it exits; a `setsid`
  escapee is not caught there. Under an adopting supervisor, an escapee whose parent is still
  alive is not yet the supervisor's child and is reached only once that parent exits, so on a host
  SIGKILL the keeper misses an escapee whose parent was still running. A child that code bypassing
  the supervisor starts in its own session is taken for an orphan and killed with the groups it
  was adopted under. After `setsid` an escapee cannot be attributed to the worker it came from, so
  it is held against every group launched when it was adopted: with several pooled workers, an
  escapee can outlive its own worker until the others are released or the pool worker ends. A
  fork without exec in the pool worker's own process may copy the supervisor's lock while another
  thread holds it. If a descendant holds the worker's stdout or stderr, the host leaves those
  pipes open and logs it rather than block.
- **Worker lost.** EOF on the worker's stdout, or the exit of the worker process (after the
  lines it wrote are read), while a reply is awaited, including after some of a request's result
  lines and before its `done`, is `WorkerLost`, carrying the exit code as `returncode` and the
  stderr tail. A failed write to an idle worker that has died is the same. The exit code is the
  one the client reaps after stopping the group, on every path, and `str()` of a `WorkerLost`
  names it; it is never read from the exit notification, which on macOS has no status for a
  leader that exited before the kqueue event was registered (XW-4). EOF before the hello is
  `WorkerLost` too. Every host fault carries a note with the reaped exit code and the stderr
  tail. A partial last line is discarded, never parsed. A forked descendant holding the
  channel open does not delay it.
- **Stop.** On `{"stop": true}` (exactly `true`), or EOF on stdin, the worker exits 0 without
  replying.

## Declaration schemas

- **Dialect.** Every schema generated from a declaration is JSON Schema 2020-12 and names
  `https://json-schema.org/draft/2020-12/schema` in `$schema` (`kernel.declare.SCHEMA_DIALECT`, the
  dialect pydantic v2 emits; ruling P2-9, R-55, R-131).
- **Shape.** `json_schema(task)` returns `{"inputs", "params", "outputs"}`, a schema each, and
  `"backend_params"`, a schema per backend name. Params schemas forbid unknown keys
  (`additionalProperties: false`). A port's schema is `{"title": "<kernel type name>"}` with every
  port required and no other key; the value's encoding is that type's format (ADR-006), not JSON Schema.
- **Contract.** `test_schema_validates_2020_12` checks every generated schema against the 2020-12
  metaschema (`jsonschema.Draft202012Validator.check_schema`) and validates params instances with it.

## Example

```text
W→H {"hello": {"wire": 3, "runtime": "9f2c…e1", "python": "3.10.14", "numpy": "1.23.5", "pid": 4711}}
H→W {"init": {"array_dir": "/tmp/sl-w-4711", "device": "cpu", "dtype": "default", "model": {"source": "hf", "id": "org/fake", "identity": "0123…cdef"}}}
W→H {"ready": {"load_s": 0.042}}
H→W {"id": "6d1f0c3a-5b7e-4c2d-9a10-3e8f2b7c4d55", "items": [{"id": "a", "inputs": {"x": {"__array__": {"path": "/tmp/sl-w-4711/3b5d…7a.npy", "sha256": "3b5d…7a", "dtype": "<f4", "shape": [1, 16000]}}}}, {"id": "b", "inputs": {}}], "params": {"faults": {"fail_items": ["b"]}}}
W→H {"id": "6d1f0c3a-5b7e-4c2d-9a10-3e8f2b7c4d55", "item": "a", "outputs": {"value": "c0ff…ee"}}
W→H {"id": "6d1f0c3a-5b7e-4c2d-9a10-3e8f2b7c4d55", "item": "b", "error": {"type": "ContentFault", "message": "fake failure for item b", "fault": "content", "traceback": "…", "gap": false}}
W→H {"id": "6d1f0c3a-5b7e-4c2d-9a10-3e8f2b7c4d55", "done": 2}
H→W {"stop": true}
```

## Amendment 2026-12-02 (Phase 4 Task 4d-3): the worker's process is pydra's

The client runs over a started pydra `ProcessGroup` (execution.md, amendment 2026-12-02). What this file says of the
client's own process handling no longer holds: the group is stopped by `ProcessGroup.stop` (SIGTERM, SIGKILL after
the `stop` grace, a wait of `kill`, the leader reaped last); the interruption schedule
(`worker_shutdown_schedule_test`), the held SIGINT and SIGTERM, the leader probe, the per-member wait and the
supervisor's adoption of a worker's orphans are deleted. A worker's orphans are pydra's: on Linux its lifeline shim is a
subreaper and stops an adopted `setsid` escapee with the group; elsewhere such an escapee is not reached. When the
client's process dies, the shim's lifeline ends the group. The channel, the owner process and the closed-under-a-run
rules are unchanged.
