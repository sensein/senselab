"""The step runner: key, skip or claim, run in the sandbox, check, adapt, evaluate, record.

A step's result dir ``R = <results_root>/<step_key>`` is laid out by the driver, where ``results_root`` is the
profile's ``restricted_results_root`` for a restricted step (`results_root_of`):

- ``R/work/``: the only directory the step may write; the ``{out}`` placeholder (argv, ``REPRO_OUT``,
  ``outputs`` patterns, ``{up:<step>}`` of a dependent) names it. Staged files go to ``R/work/stage``.
- ``R/tmp/``: the step's scratch (``{tmp}``, ``TMPDIR``, ``/tmp`` when possible); removed after the
  run, and never read by the driver after the step.
- ``R/up/<step>/``: for each need that is a sharded step, a dir of links ``<i>`` to each shard's ``work/``, made by
  the driver and read-only in the sandbox like the rest of ``R``; ``{up:<step>}`` names it, each shard's ``work/``
  is bound read-only, and ``R/up`` is removed after the run.
- ``R/logs/``, ``R/prov/``, ``R/adapter/``, ``R/metrics.json``, ``R/summary.json`` and ``R/attempts.jsonl``:
  written by the driver only, never writable inside a sandbox.

An **attempt** is a run of a key whose result dir has no ``summary.json`` and whose claim was taken over a
killed holder (`cache.claim`'s ``leftover``), or a work-pool item's run with ``POOL_ATTEMPT`` above 1. An attempt
keeps ``R/attempts.jsonl`` (one line per run start: attempt, start time, host, Slurm job id and restart count) and,
for a ``resumable`` step, ``work/<resume_dir>``; anything else resets the dir whole. The kept store is removed
when the run ends with one of `INTEGRITY_CODES`. The summary carries ``attempt`` (from 1).

`run_step` runs one step:

1. Resolve the prefetched worktree (`source.prefetched_checkout`), open every data root once so an
   automounted root is mounted before the namespace is entered, load the analysis's sources lock and
   check the step's pins against it (`lock.step_findings`), resolve its ``lock_inputs`` to their
   registered trees (`lock.resolve_inputs`; ``{input:<id>}``), digest the declared inputs and the
   selected native dirs, and compute the step key (`cache.step_key`). Pattern inputs are keyed by
   content, so they are hashed before the done check; registered inputs are keyed by the lock's sha256.
2. A done result dir (`cache.is_done`) is linked into the dated run and the step is ``skipped``.
   Otherwise the step's claim is taken and done is checked again.
3. Refuse, before the result dir is reset, when the inputs gate (`gate`) finds a code for a registered
   input. Refuse also unless unprivileged user namespaces work, the prefetched venv passed its checks
   (`env.venv_checked`), and the host meets the GPU and driver floor.
4. Reset the dir, stage files, build the env; for an R step, run ``Rscript`` in the same sandbox and
   compare the session with the prefetch ``SESSION.json`` (``E_R_SESSION``).
5. Run the step in the read-only-by-default sandbox (`sandbox.sandbox_argv`). A preamble in the same
   sandbox reports ``sys.prefix``, Python, torch and its CUDA version and the canary result on a
   driver-held pipe, and the step is exec'd only when the canary's connect failed (a profile whose policy
   does not require a canary and names none skips the connect).
6. Digest the inputs again and repeat the registered inputs' pre-check (``E_INPUT_MUTATED``), verify the
   checkout (``E_SRC_MUTATED``) and the venv (``E_ENV_CHANGED``), and refuse and delete any ``summary.json``,
   ``metrics.json``, ``run.json`` or ``extracted.json`` under ``work/`` (``E_RESERVED_NAME``).
7. Run the adapter in the sandbox with the driver's interpreter; it may import nothing from senselab
   outside ``senselab.utils.reproduce`` (``E_ADAPTER_IMPORT``) and returns its metrics on a pipe.
   Validate, evaluate ``expect`` (`evaluate_expect`), validate again as the driver with the same
   ``policy.min_cell`` of the profile and write ``R/metrics.json``. A step that declares ``extract``
   gets ``{"metrics": ..., "extracted": ...}`` from its adapter; the extracted values are checked
   (`extract.validate_extracted`, then the scan hook over them, which fails closed: ``E_EXTRACT``) and
   written to ``R/work/extracted.json`` and the summary.
8. Remove ``R/tmp``, fix the exit, record provenance with that exit (`provenance.record_step`; with
   ``policy.confidential_provenance`` false it also records each input's paths and the rendered argv). A
   done restricted step's metrics and summary are then released when the scan hook passes both
   (`restricted.release`; ``W_RELEASE_REFUSED`` otherwise, recorded in the summary but not in provenance);
   ``R/summary.json`` is written last, with ``released`` and, for a public step, ``input_closure``.

Only ``E_*`` codes fail a step; ``W_*`` codes are recorded. Driver errors go to ``R/logs/driver.log``;
callers get fixed codes only. `run_steps` runs a set of manifests in DAG order; a step whose need did
not succeed is ``never-ran``. With ``only`` it runs just the named steps, as one batch job does: their
upstream steps are keyed and must already be done (`resolve_step`), never run, and ``run.json`` is
merged under a lock rather than rewritten, so jobs of one analysis can finish in any order.

A sharded step (``shards``) is run shard by shard: shard ``i`` is keyed with ``"shard": [i, count]``, has its own
result dir, is linked as ``<run>/<step>/<i>`` and sees ``REPRO_SHARD=i``; the step taken whole is keyed by
`cache.shards_key` (`_combined`). With ``shard`` set, `run_steps` runs one shard (a work-pool item) and writes no row.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import stat
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

from senselab.utils.reproduce import (
    bands,
    build,
    cache,
    digest,
    engine,
    env,
    extract,
    host,
    inputs,
    lock,
    metrics,
    provenance,
    restricted,
    sandbox,
    source,
    weights,
)
from senselab.utils.reproduce.dag import toposort
from senselab.utils.reproduce.spec import (
    DRIVER_FILE_NAMES,
    Expect,
    InputSpec,
    LockRef,
    Manifest,
    MetricsSchema,
    Profile,
    SourcesRef,
    StepSpec,
    declared_roots,
    render,
    version_tuple,
)

Status = Literal["executed", "skipped", "failed", "never-ran"]

WORK = "work"
TMP = "tmp"
UP = "up"
LOGS = "logs"
STAGE = "stage"
ADAPTER_DIR = "adapter"
ADAPTER_TMP = "adapter-tmp"
R_SESSION_DIR = "rsession"
METRICS = "metrics.json"
EXTRACTED = "extracted.json"
DRIVER_LOG = "driver.log"
RUN_JSON = "run.json"
ATTEMPTS = cache.ATTEMPTS
INTEGRITY_CODES = frozenset(
    {
        "E_INPUT_MUTATED",
        "E_SRC_MUTATED",
        "E_ENV_CHANGED",
        "E_ENV_MISSING",
        "E_ENV_UNCHECKED",
        "E_ADAPTER_CHANGED",
        "E_ENGINE_FIT",
    }
)
"""Codes on which an attempt's kept store is removed before the summary is written."""
RUN_LOCK = ".run.json"  # `build.exclusive_lock(run / RUN_LOCK)` locks `.run.json.lock` beside run.json
PENDING = "pending"
RESERVED_NAMES = DRIVER_FILE_NAMES
NOTEBOOK_KINDS = frozenset({"notebook", "ir_notebook"})
EXIT_DRIVER = 1
EXIT_CWD = 96
EXIT_PREAMBLE = 97
EXIT_INTERPRETER = 95
EXIT_ADAPTER_IMPORT = 86
TRACEBACK_TAIL = 65536
PIPE_LIMIT = 1 << 20
EXACT_RELATIVE = 1e-9

CODES = frozenset(
    {
        "E_SRC_MISSING",
        "E_SRC_MISMATCH",
        "E_SRC_MUTATED",
        "E_ROOT_MISSING",
        "E_ADAPTER_MISSING",
        "E_ADAPTER_CHANGED",
        "E_ADAPTER_FAILED",
        "E_ADAPTER_IMPORT",
        "E_ADAPTER_NO_METRICS",
        "E_EXTRACT",
        "E_R_MISSING",
        "E_R_SESSION",
        "E_KEY_INVALID",
        "E_NO_USERNS",
        "E_NOT_REPORTABLE",
        "E_ENV_MISSING",
        "E_ENV_UNCHECKED",
        "E_ENV_CHANGED",
        "E_ENV_BUILD",
        "E_RENDER_PLACEHOLDER",
        "E_RENDER_BAD",
        "E_CWD",
        "E_STAGE_BAD_DEST",
        "E_STAGE_CONFLICT",
        "E_GPU_MISSING",
        "E_DRIVER_OLD",
        "E_GPU_TORCH_CPU",
        "E_MAX_CUDA",
        "E_CANARY",
        "E_SYS_PREFIX",
        "E_TIMEOUT",
        "E_STEP_FAILED",
        "E_INPUT_MUTATED",
        "E_RESERVED_NAME",
        "E_OUTPUT_MISSING",
        "E_UPSTREAM_METRICS",
        "E_EXPECT",
        "E_BAND_MEAN",
        "E_PROV_REFUSED",
        "E_DRIVER",
        "E_UPSTREAM_NOT_DONE",
        "E_STEP_INTERPRETER",
        "E_SANDBOX_UNAVAILABLE",
        "E_SPEC_BAD_R_LIB",
        "E_OUTPUT_SYMLINK",
        "E_JOB_ENDED_WITHOUT_RECORD",
        "W_HOST_VALUE_DROPPED",
        "W_BAND_AMIN_WIDE",
        "E_SPEC_RESTRICTED",
        "E_SCAN_HOOK_MISSING",
        "E_UPSTREAM_CLOSURE",
        "W_RELEASE_REFUSED",
        "E_WEIGHTS_MISSING",
        "E_WEIGHTS_VIEW",
        "E_WEIGHTS_CHANGED",
        "E_WEIGHTS_UNVERIFIED",
        *engine.CODES,
    }
)
"""The run's own codes. Digest, cache, metrics and stage codes (``E_DIGEST_*``, ``E_KEY_*``,
``E_RESULT_*``, ``E_CLAIM_HELD``, ``E_METRICS_*``, ``E_SPLIT_*``, ``E_STAGE_*``) and sources-lock codes
(``E_LOCK_*``, ``E_INPUT_REGISTRY``) and the inputs gate's codes (``E_INPUT_MISSING``, ``E_INPUT_MISMATCH``,
``E_INPUT_LINK_UNREGISTERED``) pass through as their modules name them."""

_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+!_-]{0,63}$")
_EXC_CLASS = re.compile(
    r"^((?:[A-Za-z_][A-Za-z0-9_]{0,63}\.){0,8}[A-Z][A-Za-z0-9_]{0,63}"
    r"(?:Error|Exception|Interrupt|Exit|Warning|Iteration|Timeout))(?::|$)"
)
_FRAME = re.compile(r'^\s*File "([^"]+)", line ([0-9]+)')
_CODE_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./+-]{0,255}$")
_SITE_DIRS = frozenset({"site-packages", "dist-packages"})
_CODE_FRAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./+-]{0,255}:[0-9]{1,9}$")
_RECORD_CODE = re.compile(r"^[EW]_[A-Z0-9_]{1,64}$")
_JOB_ID = re.compile(r"^[0-9]{1,20}$")
_NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,63}$")
_PREAMBLE_KEYS = frozenset({"sys_prefix", "python", "torch", "torch_cuda", "canary_failed", "interpreter_ok"})
_RESERVED_ROOTS = ("checkout",)
ENGINE_LOG_MAX = 64 << 20
"""The most bytes of one server log copied to ``R/logs``."""
_LOG_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\.log$")

WRAPPER = 'cd -- "$1" || exit 96\nshift\nexec "$@"\n'
"""The script the sandbox execs after its mounts: ``cd`` into the cwd (inside the namespace, so the cwd is on
the read-only bind), then exec its arguments. For the step those are the preamble, which writes to the
driver's pipe, closes it and execs the step itself."""

PROGRAM_RULE_CODE = """\
import os, shutil
def program_allowed(target, path, rule):
    found = target if "/" in target else shutil.which(target, path=path)
    if not found:
        return False
    def inside(p, dirs):
        return any(p == a or p.startswith(a.rstrip("/") + "/") for a in dirs)
    real = os.path.realpath(found)
    where = os.path.realpath(os.path.dirname(os.path.abspath(found)))
    if rule["targets"] is None:
        return inside(real, rule["dirs"]) or inside(where, rule["dirs"])
    return inside(where, rule["dirs"]) and inside(real, rule["dirs"] + rule["targets"])
"""
"""The program check, shared by the preamble (inside the sandbox) and the dry run (on the driver side)."""

NO_CANARY_CODE = 'import json\nprint(json.dumps({"canary_failed": True}))\n'
"""The canary snippet of a profile that names no canary host (its policy does not require one): no connect."""

_PREAMBLE_CODE = """\
import contextlib, io, json, os, platform, shutil, sys
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    exec(compile({canary!r}, "<canary>", "exec"), {{}})
try:
    _canary = json.loads(_buf.getvalue())
except ValueError:
    _canary = None
_failed = _canary.get("canary_failed") if isinstance(_canary, dict) else None
{rule_code}
_rule = json.loads(sys.argv[2])
_launch = json.loads(sys.argv[3])
_target = sys.argv[4]
_ok = program_allowed(_target, os.environ.get("PATH", ""), _rule)
_out = {{"sys_prefix": sys.prefix, "python": platform.python_version(), "torch": None, "torch_cuda": None,
         "canary_failed": _failed, "interpreter_ok": _ok}}
if _failed is True:
    try:
        import torch
        _out["torch"] = str(torch.__version__)
        _cuda = torch.version.cuda
        _out["torch_cuda"] = None if _cuda is None else str(_cuda)
    except Exception:
        pass
with os.fdopen(int(sys.argv[1]), "w") as _f:
    _f.write(json.dumps(_out) + "\\n")
if _failed is not True:
    sys.exit(97)
if not _ok:
    sys.exit(95)
_argv = _launch + sys.argv[4:]
os.execvp(_argv[0], _argv)
"""
"""Run as ``<venv>/bin/python -I -B -c PREAMBLE <pipe fd> <rule JSON> <launcher JSON> <step argv…>``: the canary,
then torch, a JSON line on the driver's pipe (closed before the step starts), then ``execvp`` of the launcher
argv (empty, or `engine.LAUNCHER_CODE` for a ``vllm`` step) followed by the step's, only when the canary's connect
failed and the step's program, found on its ``PATH``, passes the rule. With ``targets`` null
(R kinds) its real path, or the real path of the dir it was found in, lies in ``dirs``; with ``targets`` (Python
kinds) it was found in ``dirs`` and its final target lies in ``dirs`` or ``targets`` (the uv-managed install)."""

ADAPTER_RUNNER = """\
import builtins, importlib, os, pkgutil, runpy, sys, traceback
sys.path.insert(0, sys.argv[1])
_fd = int(sys.argv[2])
ALLOWED = "senselab.utils.reproduce"
import senselab.utils.reproduce as _pkg
for _m in pkgutil.iter_modules(_pkg.__path__):
    importlib.import_module(ALLOWED + "." + _m.name)

def _senselab(name):
    return name == "senselab" or name.startswith("senselab.")

def _allowed(name):
    return name == ALLOWED or name.startswith(ALLOWED + ".")

_before = {n for n in sys.modules if _senselab(n)}
_violations = []
_import = builtins.__import__
_import_module = importlib.import_module

def _refuse(name, fromlist, importer):
    if _senselab(importer) or not _senselab(name) or _allowed(name):
        return False
    if name in ("senselab", "senselab.utils") and fromlist:
        return not all(_allowed(name + "." + f) for f in fromlist)
    return True

def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
    importer = (globals or {}).get("__name__") or ""
    if level == 0 and _refuse(name, fromlist or (), importer):
        _violations.append(name)
        raise ImportError("E_ADAPTER_IMPORT")
    return _import(name, globals, locals, fromlist, level)

def _guarded_module(name, package=None):
    importer = sys._getframe(1).f_globals.get("__name__") or ""
    if not name.startswith(".") and _refuse(name, (), importer):
        _violations.append(name)
        raise ImportError("E_ADAPTER_IMPORT")
    return _import_module(name, package)

builtins.__import__ = _guarded
importlib.import_module = _guarded_module
sys.argv = [sys.argv[3], sys.argv[4], "/proc/self/fd/%d" % _fd]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
    _code = 0
except SystemExit as _exit:
    _code = _exit.code if isinstance(_exit.code, int) else (0 if _exit.code is None else 1)
except BaseException:
    traceback.print_exc()
    _code = 1
try:
    os.close(_fd)
except OSError:
    pass
_new = sorted(n for n in sys.modules if _senselab(n) and n not in _before and not _allowed(n))
if _violations or _new:
    print("E_ADAPTER_IMPORT", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(86)
sys.exit(_code)
"""
"""Runs an adapter as ``__main__`` with ``sys.argv = [adapter, work dir, metrics path]``, where the metrics
path is the driver's pipe. It first imports every ``senselab.utils.reproduce`` module, then refuses any
import, by an adapter, of a senselab module outside that package, and exits 86 if one was attempted or one
was loaded anyway."""


class RunError(Exception):
    """A step refused or failed for a fixed reason; the message is the code only."""

    def __init__(self, code: str, detail: str = "") -> None:
        """Store the code as both the message and ``code``.

        Args:
            code: A fixed ``E_*`` code.
            detail: A path-free note for ``driver.log`` (the sweep's refusal line).
        """
        super().__init__(code)
        self.code = code
        self.detail = detail


class StepOutcome(NamedTuple):
    """What became of one step.

    ``status`` is ``executed`` (the step's own process ran; ``exit`` says how it went), ``skipped`` (a done
    result was reused), ``failed`` (the driver refused the step, or the preamble did not hand over to it:
    a missing cwd or a canary that connected) or ``never-ran`` (a need did not succeed). ``out`` is the
    result dir ``R`` once the key is known. A sharded step taken whole has no ``out``: its key is `cache.shards_key`
    over its shard keys, and ``shards`` lists each shard's result dir, by index, once every shard succeeded.
    """

    step: str
    key: str | None
    status: Status
    exit: int | None
    codes: tuple[str, ...]
    out: Path | None
    shards: tuple[Path, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the step's result can be used downstream: executed or skipped with exit 0."""
        return self.status in ("executed", "skipped") and self.exit == 0


@dataclass
class RunConfig:
    """What every step of a run shares.

    Attributes:
        profile: The caller's site profile.
        cache: The reproduce cache (worktrees, venvs, R libraries, Hugging Face and torch homes).
        base_dir: The manifest repository; adapters and patches are relative to it.
        date: The run date, naming the dated run dir.
        no_netns: Test-only: run without the network namespace. Such a run is never reportable: it
            always carries ``E_NOT_REPORTABLE`` and a non-zero exit, so it is never served as done.
        timeout: Seconds before a step (and separately its adapter) is killed (``E_TIMEOUT``); None waits.
        parent_env: Where the recorded-only job variables are read from; defaults to ``os.environ``.
        host_runner: Runs host probes (`host.host_record`); defaults to subprocesses.
        sources: Each analysis name mapped to its manifest's sources lock reference; `run_steps` and
            `plan_steps` fill it from the manifests they are given.
        manifest_ids: Each analysis name mapped to its manifest file's identity (`manifest_id`), recorded in
            each step's draw so the record names the manifest its key was computed from; an analysis without
            one is recorded with a null manifest.
    """

    profile: Profile
    cache: Path
    base_dir: Path
    date: datetime.date = field(default_factory=lambda: datetime.datetime.now(datetime.UTC).date())
    no_netns: bool = False
    timeout: float | None = None
    parent_env: Mapping[str, str] | None = None
    host_runner: host.Runner | None = None
    sources: Mapping[str, SourcesRef] = field(default_factory=dict)
    manifest_ids: Mapping[str, "ManifestId"] = field(default_factory=dict)


class ManifestId(NamedTuple):
    """A manifest file as a record names it: its path relative to the base dir (None outside it) and sha256."""

    path: str | None
    sha256: str


def manifest_id(path: str | os.PathLike[str], data: bytes, base_dir: Path) -> ManifestId:
    """The identity of a manifest read as ``data`` from ``path``: the sha256 of the bytes, and the path.

    The path is recorded relative to ``base_dir`` (both made absolute, then, failing that, both resolved) when it
    lies there and is made of plain names; otherwise it is None, so no host path reaches a record.
    """
    sha = hashlib.sha256(data).hexdigest()
    for here, base in (
        (os.path.abspath(path), os.path.abspath(base_dir)),
        (os.path.realpath(path), os.path.realpath(base_dir)),
    ):
        try:
            rel = Path(here).relative_to(base).as_posix()
        except ValueError:
            continue
        return ManifestId(rel if provenance.MANIFEST_PATH.fullmatch(rel) else None, sha)
    return ManifestId(None, sha)


def _with_sources(config: RunConfig, manifests: Sequence[Manifest]) -> RunConfig:
    return dataclasses.replace(config, sources={**config.sources, **{m.name: m.sources for m in manifests}})


class _Keyed(NamedTuple):
    key: str
    result: Path
    checkout: source.Checkout
    input_digests: list[tuple[str, int]]
    adapter: Path
    adapter_sha256: str
    paths: dict[str, Path]
    lock_sha256: str
    lock_name: str
    entries: dict[str, inputs.RegisteredInput]
    shard: int | None = None
    gathers: Mapping[str, tuple[Path, ...]] = MappingProxyType({})
    key_inputs: Mapping[str, Any] = MappingProxyType({})
    """The ids and hashes `cache.step_key` took beyond the manifest, the input digests and the lock (`_details`)."""


# --- driver-side file operations under the result dir --------------------------------------------


def _refuse_link(path: Path) -> None:
    if path.is_symlink():
        raise RunError("E_DRIVER")


def _mkdir(path: Path) -> Path:
    """Create a directory the driver owns; an existing entry or a symlink in its place is refused."""
    os.mkdir(path, 0o770)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise RunError("E_DRIVER")
    return path


def _create(path: Path) -> int:
    """Open a new file the driver owns for writing: ``O_CREAT | O_EXCL | O_NOFOLLOW``."""
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o660)


def _write_json(path: Path, obj: object) -> None:
    """Write JSON atomically through a new ``O_EXCL | O_NOFOLLOW`` file renamed over ``path``."""
    _refuse_link(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = _create(tmp)
    try:
        try:
            os.write(fd, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def python_install_root(venv_path: Path) -> str | None:
    """The uv-managed Python install a venv was made from: the parent of ``home`` in ``pyvenv.cfg``, read as text."""
    try:
        lines = (venv_path / "pyvenv.cfg").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and key.strip() == "home" and value.strip():
            return os.path.dirname(value.strip().rstrip("/"))
    return None


def _recorded_kernels(venv_path: Path) -> object:
    try:
        return json.loads((venv_path / env.INSTALLED).read_text()).get("kernels_sha256")
    except (OSError, ValueError, AttributeError):
        return None


def _log_refusal(result: Path, text: str) -> None:
    """Append a refusal's reason to ``R/logs/driver.log``, creating the dirs; the result dir is not reset."""
    logs = result / LOGS
    for path in (result, logs):
        if path.is_symlink():
            return
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, 0o770)
    with contextlib.suppress(OSError):
        fd = os.open(logs / DRIVER_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o660)
        try:
            os.write(fd, (text + "\n").encode())
        finally:
            os.close(fd)


def _empty_file(path: Path) -> None:
    """Make ``path`` an empty regular file the driver owns, replacing anything else there."""
    try:
        st = os.lstat(path)
        if stat.S_ISREG(st.st_mode) and st.st_size == 0:
            return
        if stat.S_ISDIR(st.st_mode):
            raise RunError("E_R_MISSING")
        os.unlink(path)
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o440))


def _under(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def _masks_around(top: str, needed: Sequence[str], stops: Sequence[str]) -> list[Path]:
    """The dirs below ``top`` to mask so that only the way to each ``needed`` path (all under ``top``) stays.

    Each dir entry of ``top`` that is not on the way to a needed path is masked; one that is a needed path is kept;
    one with a needed path below it is entered in turn, unless it lies in a ``stops`` tree (a driver-written tree
    such as the results root), which is kept whole rather than masked entry by entry. Files and links are left:
    a mask cannot cover them, and a link into a masked dir reaches the mask.
    """
    out: list[Path] = []
    try:
        with os.scandir(top) as entries:
            dirs = sorted(os.path.join(top, e.name) for e in entries if e.is_dir(follow_symlinks=False))
    except OSError:
        return out
    for path in dirs:
        below = [n for n in needed if _under(n, path)]
        if not below:
            out.append(Path(path))
        elif path not in below and not any(_under(path, s) for s in stops):
            out += _masks_around(path, below, stops)
    return out


def _read_nofollow(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        return handle.read()


def _remove_tree(path: Path) -> None:
    """Remove a directory without following any symlink in it; a symlink in its place is unlinked."""
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


# --- keys ------------------------------------------------------------------------------------------


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _step_venv(step: StepSpec, analysis: str, cache_dir: Path) -> tuple[Path, LockRef | None]:
    overlay = step.env.notebook_tools if step.kind in NOTEBOOK_KINDS else None
    if overlay is not None:
        return env.derived_venv_dir(cache_dir, analysis, step.env, overlay), overlay
    return env.venv_dir(cache_dir, analysis, step.env), None


def _up_work(upstream: Mapping[str, StepOutcome], name: str) -> Path:
    out = upstream[name].out
    if out is None:
        raise RunError("E_UPSTREAM_METRICS")
    return out / WORK


def _root_dir(root: str, config: RunConfig, upstream: Mapping[str, StepOutcome], checkout: Path) -> Path:
    if root.startswith("up:"):
        return _up_work(upstream, root.split(":", 1)[1])
    if root in _RESERVED_ROOTS:
        return checkout
    if root not in config.profile.roots:
        raise RunError("E_ROOT_MISSING")
    return config.profile.roots[root]


def _touch_roots(profile: Profile) -> None:
    """Open every data root once, so an automounted root is mounted before the namespace is entered."""
    for root in profile.roots.values():
        try:
            with os.scandir(root) as entries:
                next(entries, None)
        except OSError:
            raise RunError("E_ROOT_MISSING") from None


def _r_lib(step: StepSpec, cache_dir: Path) -> Path:
    assert step.env.r_lib is not None
    try:
        return env.confined_r_lib(step.env.r_lib, cache_dir)
    except ValueError:
        raise RunError("E_SPEC_BAD_R_LIB") from None


def _r_digests(step: StepSpec, cache_dir: Path) -> tuple[str | None, str | None]:
    if step.kind not in cache.R_KINDS:
        return None, None
    r_lib = _r_lib(step, cache_dir)
    try:
        return _sha256_file(r_lib / env.SESSION), _sha256_file(r_lib / env.MODULE_ENV)
    except OSError:
        raise RunError("E_R_MISSING") from None


def _sources(
    step: StepSpec, analysis: str, config: RunConfig, co: source.Checkout
) -> tuple[str, dict[str, Path], dict[str, inputs.RegisteredInput]]:
    """Load the analysis's sources lock, check the step's pins against it and resolve its ``lock_inputs``.

    Returns:
        The lock's sha256, ``{"input:<id>": <root>/<relpath>}`` and the registry entries; no file of a
        registered input is read.
    """
    ref = config.sources.get(analysis)
    if ref is None:
        raise RunError("E_LOCK_REF")
    try:
        sources_lock, sha = lock.load_lock(config.base_dir, ref)
        findings = lock.step_findings(step, sources_lock, co.submodules if step.submodules else {})
        if findings:
            raise RunError(findings[0][0], detail=", ".join(f"{c} {d}" for c, d in findings))
        entries = lock.resolve_inputs(config.base_dir, sources_lock, step.lock_inputs)
    except lock.LockError as error:
        raise RunError(error.code) from None
    if any(_roots_missing(e, config.profile) for e in entries.values()):
        raise RunError("E_ROOT_MISSING")
    paths = {f"input:{i}": config.profile.roots[e.root] / e.relpath for i, e in entries.items()}
    return sha, paths, entries


def _roots_missing(entry: inputs.RegisteredInput, profile: Profile) -> bool:
    """Whether the input's root, its manifest's root or its original's root is not a profile root."""
    roots = [entry.root, entry.manifest.root, *([entry.original.root] if entry.original is not None else [])]
    return any(r not in profile.roots for r in roots)


def results_root_of(step: StepSpec, profile: Profile) -> Path:
    """The results root of a step: ``restricted_results_root`` for a restricted step, else ``results_root``.

    Raises:
        RunError: ``E_SPEC_RESTRICTED`` for a restricted step on a profile with no restricted results root.
    """
    if not step.restricted:
        return profile.results_root
    if profile.restricted_results_root is None:
        raise RunError(restricted.CODE)
    return profile.restricted_results_root


def _gathers(step: StepSpec, upstream: Mapping[str, StepOutcome]) -> dict[str, tuple[Path, ...]]:
    """Each need that is a sharded step, with its shards' result dirs."""
    return {n: upstream[n].shards for n in step.needs if upstream[n].out is None and upstream[n].shards}


def _key(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    upstream: Mapping[str, StepOutcome],
    shard: int | None = None,
) -> _Keyed:
    try:
        co = source.prefetched_checkout(step, cache=config.cache)
    except source.ReproduceSourceError as error:
        raise RunError("E_SRC_MISSING" if error.code == source.WORKTREE_MISSING else "E_SRC_MISMATCH") from None
    _touch_roots(config.profile)
    lock_sha, registered, entries = _sources(step, analysis, config, co)
    input_digests = [
        digest.input_set_digest(_root_dir(i.root, config, upstream, co.worktree), i.patterns, require_nonempty=True)
        for i in step.inputs
    ]
    dirs = [] if step.restricted else restricted.restricted_dir_paths(config.profile)
    for spec in step.inputs if dirs else []:
        root = _root_dir(spec.root, config, upstream, co.worktree)
        for rel in digest.matching_files(root, spec.patterns):
            if any(_under(os.path.realpath(root / rel), d) for d in dirs):
                raise RunError(restricted.CODE)
    native = cache.native_digests(step, config.profile)
    adapter = config.base_dir / step.adapter
    try:
        adapter_sha = _sha256_file(adapter)
    except OSError:
        raise RunError("E_ADAPTER_MISSING") from None
    r_session, r_module = _r_digests(step, config.cache)
    key_inputs: dict[str, Any] = {
        "upstream": {name: str(upstream[name].key) for name in step.needs},
        "submodules": dict(co.submodules) if step.submodules else {},
        "adapter_sha256": adapter_sha,
        "adapter_env_sha256": cache.driver_env_sha256(),
        "native": {name: list(digests) for name, digests in native.items()},
        "r_session_sha256": r_session,
        "r_module_env_sha256": r_module,
    }
    try:
        key = cache.step_key(
            step,
            config.profile,
            input_digests=[d for d, _ in input_digests],
            sources_lock_sha256=lock_sha,
            shard=shard,
            **key_inputs,
        )
    except ValueError:
        raise RunError("E_KEY_INVALID") from None
    venv_path, _ = _step_venv(step, analysis, config.cache)
    result = cache.result_dir(results_root_of(step, config.profile), key)
    paths = {
        "out": result / WORK,
        "tmp": result / TMP,
        "checkout": co.worktree,
        "venv": venv_path,
        "cache": config.cache,
    }
    gathers = _gathers(step, upstream)
    paths |= {f"up:{n}": result / UP / n if n in gathers else _up_work(upstream, n) for n in step.needs}
    paths |= registered
    ref_name = PurePosixPath(config.sources[analysis].lock).name
    manifest = config.manifest_ids.get(analysis)
    key_inputs |= {
        "manifest": None if manifest is None else {"path": manifest.path, "sha256": manifest.sha256},
        "reproduce_source_sha256": cache.reproduce_source_sha256(),
        "served_model": None if step.engine is None else f"{step.engine.model.repo}@{step.engine.model.revision}",
        "patch_set_sha256": source.patch_set_sha256(step.patches),
        "policy_sha256": cache.policy_sha256(config.profile),
        "shard": None if shard is None or step.shards is None else [shard, step.shards.count],
    }
    return _Keyed(
        key,
        result,
        co,
        input_digests,
        adapter,
        adapter_sha,
        paths,
        lock_sha,
        ref_name,
        entries,
        shard,
        gathers,
        MappingProxyType(key_inputs),
    )


# --- the inputs gate ---------------------------------------------------------------------------------


class Gate(NamedTuple):
    """The inputs gate of one step: its codes, each registered input's own codes, and what `_after` repeats."""

    codes: tuple[str, ...]
    per_input: dict[str, tuple[str, ...]]
    entries: dict[str, inputs.RegisteredInput]
    overlays: dict[str, dict[str, int] | None]


def _registered(step: StepSpec, analysis: str, config: RunConfig) -> dict[str, inputs.RegisteredInput]:
    """The registry entries of the step's ``lock_inputs``, as the analysis's lock pins them.

    A step without ``lock_inputs`` reads no lock.
    """
    if not step.lock_inputs:
        return {}
    ref = config.sources.get(analysis)
    if ref is None:
        raise RunError("E_LOCK_REF")
    try:
        sources_lock, _ = lock.load_lock(config.base_dir, ref)
        return lock.resolve_inputs(config.base_dir, sources_lock, step.lock_inputs)
    except lock.LockError as error:
        raise RunError(error.code) from None


def gate(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    entries: Mapping[str, inputs.RegisteredInput] | None = None,
) -> Gate:
    """The inputs gate of a step: the submit rule (`inputs.accepted`) and the pre-check (`inputs.precheck`).

    Nothing is written and no input file is read; the pre-check honours the overlay of each input's latest
    record.

    Args:
        step: The step.
        analysis: The name of its manifest.
        config: The run configuration (its ``sources`` must name the analysis's lock).
        entries: The registry entries the step was keyed with (`_Keyed.entries`); read from the lock when
            None.

    Returns:
        The gate; ``codes`` is empty when the step may run: ``E_INPUT_UNVERIFIED`` (no current ``ok`` record
        for the registered manifest), the pre-check's codes, and ``E_WEIGHTS_MISSING`` when a declared
        Hugging Face or URL weights file is absent (`weights.check_hf_present`, `weights.check_url_present`), else
        ``E_WEIGHTS_UNVERIFIED``/``E_WEIGHTS_CHANGED`` when one has no prefetch stamp or no longer matches it
        (`weights.check_stamps`).
        A lock that cannot be used gives its own code,
        and an input naming a root the profile lacks gives ``E_ROOT_MISSING``.
    """
    missing = [*weights.check_hf_present(step, config.profile), *weights.check_url_present(step, config.profile)]
    if not missing:
        missing = weights.check_stamps(step, config.profile, config.cache / weights.STAMPS_DIR)
    if entries is None:
        try:
            entries = _registered(step, analysis, config)
        except RunError as error:
            return Gate(tuple(sorted({error.code, *missing})), {}, {}, {})
    entries = dict(entries)
    per_input: dict[str, tuple[str, ...]] = {}
    overlays: dict[str, dict[str, int] | None] = {}
    now = datetime.datetime.now(datetime.UTC)
    for input_id, entry in entries.items():
        overlays[input_id] = None
        if _roots_missing(entry, config.profile):
            per_input[input_id] = ("E_ROOT_MISSING",)
            continue
        unverified, overlays[input_id] = inputs.accepted(entry, config.profile, now=now)
        found = inputs.precheck(entry, config.profile, entries, overlays[input_id])
        per_input[input_id] = tuple(sorted({*unverified, *found}))
    codes = tuple(sorted({*missing, *(c for found in per_input.values() for c in found)}))
    return Gate(codes, per_input, entries, overlays)


def gate_codes(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    entries: Mapping[str, inputs.RegisteredInput] | None = None,
) -> list[str]:
    """The codes of `gate`; empty when the step may run."""
    return list(gate(step, analysis, config, entries).codes)


# --- logging -----------------------------------------------------------------------------------------


class _Buffer(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []
        self.target: Path | None = None
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        line = self.format(record) + "\n"
        if self.target is None:
            self.lines.append(line)
            return
        try:
            fd = os.open(self.target, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
            try:
                os.write(fd, line.encode())
            finally:
                os.close(fd)
        except OSError:
            self.lines.append(line)

    def open(self, target: Path) -> None:
        fd = _create(target)
        try:
            os.write(fd, "".join(self.lines).encode())
        finally:
            os.close(fd)
        self.lines.clear()
        self.target = target


@contextlib.contextmanager
def _driver_log() -> Iterator[_Buffer]:
    """Route the ``senselab`` logger to one buffer (later ``R/logs/driver.log``) and nowhere else.

    The claim's stale-takeover warning names the lock path under the results tree, so while a step is
    claimed, run and recorded the logger neither propagates nor keeps its own handlers.
    """
    logger = logging.getLogger("senselab")
    saved = (logger.handlers[:], logger.propagate, logger.level)
    buffer = _Buffer()
    logger.handlers[:] = [buffer]
    logger.propagate = False
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    try:
        yield buffer
    finally:
        logger.handlers[:], logger.propagate = saved[0], saved[1]
        logger.setLevel(saved[2])


def _log() -> logging.Logger:
    return logging.getLogger("senselab")


def _withheld(profile: Profile, text: str) -> str:
    """``text`` under an open policy; under confidential provenance only its sha256, since it can name paths."""
    if not profile.policy.confidential_provenance:
        return text
    return f"(withheld under confidential provenance, sha256 {hashlib.sha256(text.encode()).hexdigest()})"


def _trace(profile: Profile) -> str:
    """The traceback being handled, for ``driver.log``; under confidential provenance its exception class and sha256.

    A traceback names files (the driver's, the step's and those in exception messages), so a confidential
    policy logs the class and a digest that an operator re-running the step in the open can match.
    """
    text = traceback.format_exc()
    if not profile.policy.confidential_provenance:
        return text
    error = sys.exc_info()[1]
    name = "None" if error is None else type(error).__name__
    return (
        f"{name} (traceback withheld under confidential provenance, sha256 {hashlib.sha256(text.encode()).hexdigest()})"
    )


# --- readiness, shared by run_step and the dry run ------------------------------------------------------


def _venv_ready(step: StepSpec, analysis: str, config: RunConfig) -> tuple[env.VenvResult, LockRef | None]:
    """The step's prefetched, checked venv, unchanged since prefetch; read only, nothing executed.

    Raises:
        RunError: ``E_ENV_MISSING``, ``E_ENV_UNCHECKED`` or ``E_ENV_CHANGED``.
    """
    venv_path, overlay = _step_venv(step, analysis, config.cache)
    venv = env.load_venv(venv_path, step.env, overlay)
    if venv is None:
        raise RunError("E_ENV_MISSING")
    if not venv.checked:
        raise RunError("E_ENV_UNCHECKED")
    if env.installed_from_metadata(venv_path) != venv.packages:
        raise RunError("E_ENV_CHANGED")
    if step.kind in NOTEBOOK_KINDS and _recorded_kernels(venv_path) != env.kernels_sha256(venv_path):
        raise RunError("E_ENV_CHANGED")
    return venv, overlay


def _ready(
    step: StepSpec, analysis: str, config: RunConfig
) -> tuple[env.VenvResult, LockRef | None, str | None, dict[str, Any]]:
    """The checks a step must pass before its result dir is reset: sandbox, venv, GPU and driver floor.

    Returns:
        ``(venv, overlay, installed_sha256, host record)``.

    Raises:
        RunError: ``E_SANDBOX_UNAVAILABLE`` (with the sweep's line as ``detail``), ``E_NO_USERNS``, a
            `_venv_ready` code, ``E_GPU_MISSING`` or ``E_DRIVER_OLD``.
    """
    status, detail = sandbox.sandbox_status()
    if status == "sweep-refused":
        raise RunError("E_SANDBOX_UNAVAILABLE", detail)
    if status != "ok":
        raise RunError("E_NO_USERNS")
    venv, overlay = _venv_ready(step, analysis, config)
    record = host.host_record(
        None, runner=config.host_runner, hostname=not config.profile.policy.confidential_provenance
    )
    resources = step.resources
    if (resources.gpu_arch or resources.min_driver) and (record.get("gpu_count") or 0) < 1:
        raise RunError("E_GPU_MISSING")
    if resources.min_driver is not None:
        driver = record.get("gpu_driver")
        if not isinstance(driver, str) or version_tuple(driver) < version_tuple(resources.min_driver):
            raise RunError("E_DRIVER_OLD")
    return venv, overlay, env.installed_sha256(venv.path), record


# --- run_step ------------------------------------------------------------------------------------------


def _failed(step: StepSpec, code: str, key: str | None = None, out: Path | None = None) -> StepOutcome:
    return StepOutcome(step.name, key, "failed", EXIT_DRIVER, (code,), out)


def _read_summary(out: Path) -> tuple[str, ...]:
    try:
        data = json.loads((out / cache.SUMMARY).read_text())
    except (OSError, ValueError):
        return ()
    codes = data.get("codes") if isinstance(data, dict) else None
    return tuple(c for c in codes if isinstance(c, str)) if isinstance(codes, list) else ()


def _unlink_run(config: RunConfig, analysis: str, step: str, shard: int | None = None) -> None:
    """Remove a stale same-day ``<runs_root>/<date>/<analysis>/<step>`` link, or a shard's ``<step>/<i>`` link.

    Only symlinks are removed. For a sharded step's dir of shard links, every shard link goes when ``shard`` is
    None.
    """
    with contextlib.suppress(OSError, cache.CacheError):
        link = cache.run_dir(config.profile.runs_root, config.date, analysis) / step
        if shard is not None:
            link = link / str(shard)
        if link.is_symlink():
            link.unlink()
        elif shard is None and link.is_dir():
            for entry in link.iterdir():
                if entry.is_symlink():
                    entry.unlink()


def _link(config: RunConfig, analysis: str, step: StepSpec, shard: int | None, out: Path) -> None:
    """Link ``<run>/<step>`` to a result dir, or ``<run>/<step>/<i>`` for shard ``i`` (replacing a plain link)."""
    run = cache.run_dir(config.profile.runs_root, config.date, analysis)
    if shard is None:
        cache.link_run(run, step.name, out)
        return
    parent = run / step.name
    if parent.is_symlink():
        with contextlib.suppress(FileNotFoundError):
            parent.unlink()
    cache.link_run(parent, str(shard), out)


def _skipped(step: StepSpec, key: str, config: RunConfig, analysis: str, shard: int | None, out: Path) -> StepOutcome:
    try:
        _link(config, analysis, step, shard, out)
    except cache.CacheError as error:
        return _failed(step, error.code, key, out)
    return StepOutcome(step.name, key, "skipped", 0, _read_summary(out), out)


def _combined(step: StepSpec, parts: Sequence[StepOutcome]) -> StepOutcome:
    """A sharded step taken whole: ok only when every shard is, keyed by `cache.shards_key` once every shard is."""
    keys = [p.key for p in parts if p.key is not None]
    key = cache.shards_key(keys) if len(keys) == len(parts) else None
    codes = tuple(sorted({c for p in parts for c in p.codes}))
    if all(p.ok for p in parts):
        status: Status = "skipped" if all(p.status == "skipped" for p in parts) else "executed"
        return StepOutcome(step.name, key, status, 0, codes, None, tuple(p.out for p in parts if p.out is not None))
    failed = [p for p in parts if not p.ok]
    status = "executed" if all(p.status == "executed" for p in failed) else "failed"
    return StepOutcome(step.name, key, status, next((p.exit for p in failed if p.exit), EXIT_DRIVER), codes, None)


def run_step(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    upstream: Mapping[str, StepOutcome] | None = None,
    upstream_schemas: Mapping[str, MetricsSchema] | None = None,
    shard: int | None = None,
) -> StepOutcome:
    """Run one step, or reuse its done result; a sharded step runs shard by shard unless ``shard`` names one.

    Args:
        step: The step.
        analysis: The name of the manifest the step belongs to (it names the venv and the run dir).
        config: The run configuration.
        upstream: The outcome of each of ``step.needs``; each must be `StepOutcome.ok`.
        upstream_schemas: The ``metrics_schema`` of each step an expectation reads (``from_step``,
            ``tolerance_from``), to validate its ``metrics.json`` before a value is taken from it.
        shard: The one shard of a sharded step to run; None runs every shard in order (`_combined`).

    Returns:
        The outcome; ``codes`` are fixed codes only, and no exception, message or path reaches the
        caller (any ``OSError``, ``TypeError`` or ``ValueError`` is ``E_DRIVER``). A run that reached its
        result dir has written ``summary.json`` there when it could, and the dated run links ``<step>``
        (``<step>/<i>`` for shard ``i``) to it.
    """
    upstream = upstream or {}
    if any(name not in upstream or not upstream[name].ok for name in step.needs):
        _unlink_run(config, analysis, step.name, shard)
        return StepOutcome(step.name, None, "never-ran", None, upstream_codes(step, upstream), None)
    if step.shards is not None and shard is None:
        parts = [run_step(step, analysis, config, upstream, upstream_schemas, i) for i in range(step.shards.count)]
        return _combined(step, parts)
    seen: dict[str, Any] = {}
    started = time.monotonic()
    with _quiet_log():
        try:
            outcome = _run_step(step, analysis, config, upstream, upstream_schemas or {}, seen, shard)
        except (OSError, TypeError, ValueError):
            result = seen.get("result")
            _append_driver_log(result, "driver error\n" + _trace(config.profile))
            if result is not None:
                keyed = _failed(step, "E_DRIVER", result.name, out=result)
                _file_failure(step, config, keyed, shard, started, None)
            return _failed(step, "E_DRIVER", out=result)
        _file_failure(step, config, outcome, shard, started, seen.get("summary"))
        return outcome


def _code_only(value: object, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def failure_record(
    step: StepSpec,
    config: RunConfig,
    outcome: StepOutcome,
    shard: int | None,
    elapsed: float,
    summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """A failed step's record: only fields that carry code, never a message, a path outside the code or data.

    ``exc_class``, ``frame``, ``frame_external`` and ``attempt`` come from ``summary``, the one this run wrote
    (None for a step refused before its run or reused, so an earlier run's summary is never read), each
    re-checked against its pattern. ``node`` is null under confidential
    provenance, as in ``R/attempts.jsonl``; the Slurm job id names it.
    """
    summary = summary if isinstance(summary, Mapping) else {}
    attempt = summary.get("attempt")
    exit_code = outcome.exit
    env = _job_env(config)
    node = None if config.profile.policy.confidential_provenance else socket.gethostname()
    return {
        "step": step.name,
        "shard": shard,
        "key": outcome.key,
        "restricted": step.restricted,
        "attempt": attempt if type(attempt) is int else None,
        "exit": exit_code if type(exit_code) is int else None,
        "codes": sorted({c for c in outcome.codes if isinstance(c, str) and _RECORD_CODE.fullmatch(c)}),
        "exc_class": _code_only(summary.get("exc_class"), _EXC_CLASS),
        "frame": _code_only(summary.get("frame"), _CODE_FRAME),
        "frame_external": _code_only(summary.get("frame_external"), _CODE_FRAME),
        "slurm_job_id": _code_only(env.get("SLURM_JOB_ID"), _JOB_ID),
        "node": _code_only(node, _NODE),
        "elapsed_s": round(elapsed, 1),
        "finished": _now(),
    }


def _file_failure(
    step: StepSpec,
    config: RunConfig,
    outcome: StepOutcome,
    shard: int | None,
    started: float,
    summary: Mapping[str, Any] | None,
) -> None:
    """Write a keyed failed step's record (`restricted.write_failure`), or clear an earlier one once it succeeds.

    Only with a ``released_metrics_root`` in the profile. Records are looked up by key, one per shard for a
    sharded step; a record whose key no run uses any more stays until removed by hand. Nothing is written when
    the result is done by then (a concurrent run succeeded). Any failure here goes to ``R/logs/driver.log``
    and never changes the outcome.
    """
    profile = config.profile
    if outcome.key is None or restricted.failure_path(profile, outcome.key) is None:
        return
    try:
        if outcome.ok:
            restricted.clear_failure(profile, outcome.key)
            return
        if outcome.out is not None and cache.is_done(outcome.out):
            return
        record = failure_record(step, config, outcome, shard, time.monotonic() - started, summary)
        logs = outcome.out / LOGS if step.restricted and outcome.out is not None else None
        log = logs / restricted.SCAN_LOG if logs is not None and logs.is_dir() else None
        restricted.write_failure(profile, outcome.key, record, results_root_of(step, profile), log)
    except Exception:
        _append_driver_log(outcome.out, "could not write the failure record\n" + _trace(profile))


@contextlib.contextmanager
def _quiet_log() -> Iterator[None]:
    """Give the ``senselab`` logger a `logging.NullHandler` and no propagation for the whole step.

    Outside `_driver_log` nothing the driver or a library logs may reach a terminal; with no handler at
    all, `logging.lastResort` would print it to stderr.
    """
    logger = logging.getLogger("senselab")
    saved = (logger.handlers[:], logger.propagate)
    logger.handlers[:] = [logging.NullHandler()]
    logger.propagate = False
    try:
        yield
    finally:
        logger.handlers[:], logger.propagate = saved


def _append_driver_log(result: Path | None, text: str) -> None:
    """Append to ``R/logs/driver.log`` when that file exists as a regular file; otherwise drop the text."""
    if result is None:
        return
    with contextlib.suppress(OSError):
        fd = os.open(result / LOGS / DRIVER_LOG, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                os.write(fd, (text + "\n").encode())
        finally:
            os.close(fd)


def _run_step(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    upstream: Mapping[str, StepOutcome],
    schemas: Mapping[str, MetricsSchema],
    seen: dict[str, Any],
    shard: int | None = None,
) -> StepOutcome:
    try:
        keyed = _key(step, analysis, config, upstream, shard)
    except (RunError, digest.DigestError, cache.CacheError) as error:
        _unlink_run(config, analysis, step.name, shard)
        return _failed(step, error.code)
    result = keyed.result
    seen["result"] = result
    if cache.is_done(result):
        return _skipped(step, keyed.key, config, analysis, shard, result)
    with _driver_log() as log:
        try:
            with cache.claim(results_root_of(step, config.profile), keyed.key) as (_, leftover):
                if cache.is_done(result):
                    return _skipped(step, keyed.key, config, analysis, shard, result)
                execution = _Execution(step, analysis, config, upstream, schemas, keyed)
                with _env_locks(step, analysis, config):
                    execution.gate = gate(step, analysis, config, keyed.entries)
                    if execution.gate.codes:
                        return StepOutcome(step.name, keyed.key, "failed", EXIT_DRIVER, execution.gate.codes, None)
                    attempt = _is_attempt(result, leftover, config)
                    try:
                        execution.refusals()
                    except RunError as error:
                        if error.code in INTEGRITY_CODES:
                            try:
                                _discard_store(result, step)
                            except OSError:
                                _log().error("could not remove the resume store\n%s", _trace(config.profile))
                        return _failed(step, error.code, keyed.key)
                    keep = f"{WORK}/{step.resume_dir}" if attempt and step.resume_dir is not None else None
                    cache.reset_result_dir(
                        results_root_of(step, config.profile), keyed.key, keep=keep, keep_attempts=attempt
                    )
                    execution.resumed = os.path.lexists(result / WORK)
                    execution.attempt = _attempt_number(result, attempt)
                    summary = _summary_or_driver_error(execution, log)
                    seen["summary"] = summary
        except cache.CacheError as error:
            return _failed(step, error.code, keyed.key)
    status: Status = "executed" if summary["executed"] else "failed"
    codes, exit_code = tuple(summary["codes"]), summary["exit"]
    try:
        _link(config, analysis, step, shard, result)
    except cache.CacheError as error:
        codes, exit_code = tuple(sorted({*codes, error.code})), exit_code or EXIT_DRIVER
    return StepOutcome(step.name, keyed.key, status, exit_code, codes, result)


def _job_env(config: RunConfig) -> Mapping[str, str]:
    return os.environ if config.parent_env is None else config.parent_env


def _is_attempt(result: Path, leftover: bool, config: RunConfig) -> bool:
    """An attempt: no summary, and a killed holder's leftover claim or a work-pool re-run (``POOL_ATTEMPT > 1``)."""
    try:
        pool_attempt = int(_job_env(config).get("POOL_ATTEMPT", "1"))
    except ValueError:
        pool_attempt = 1
    return (leftover or pool_attempt > 1) and not os.path.lexists(result / cache.SUMMARY)


def _attempt_number(result: Path, attempt: bool) -> int:
    """This run's attempt number: 1, or on an attempt one more than the kept ``R/attempts.jsonl`` lines (at least 2)."""
    previous = 0
    if attempt:
        with contextlib.suppress(OSError):
            previous = len(_read_nofollow(result / ATTEMPTS).splitlines())
    return max(previous + 1, 2) if attempt else 1


def _record_attempt(result: Path, number: int, config: RunConfig) -> None:
    """Append this run's line to ``R/attempts.jsonl``: attempt, start time, host, Slurm job id and restart count.

    The host is null under confidential provenance, as in the step's ``prov/`` record.
    """
    path = result / ATTEMPTS
    env = _job_env(config)
    line = {
        "attempt": number,
        "started": _now(),
        "host": None if config.profile.policy.confidential_provenance else socket.gethostname(),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_restart_count": env.get("SLURM_RESTART_COUNT"),
    }
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o660)
    try:
        os.write(fd, (json.dumps(line, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def _discard_store(result: Path, step: StepSpec) -> None:
    """Remove ``work/<resume_dir>``; a symlink on the way is removed itself, never followed."""
    if step.resume_dir is None:
        return
    path = result / WORK
    parts = PurePosixPath(step.resume_dir).parts
    for index, part in enumerate(parts):
        path = path / part
        if path.is_symlink():
            path.unlink()
            return
        if not path.is_dir():
            if index == len(parts) - 1 and os.path.lexists(path):
                path.unlink()
            return
    shutil.rmtree(path)


@contextlib.contextmanager
def _env_locks(step: StepSpec, analysis: str, config: RunConfig) -> Iterator[None]:
    """Hold shared locks on the step's venv and R library, so a rebuild (exclusive) waits for the step."""
    venv_path, _ = _step_venv(step, analysis, config.cache)
    locks = [venv_path.with_name(venv_path.name + ".lock")]
    if step.kind in cache.R_KINDS:
        r_lib = _r_lib(step, config.cache)
        locks.append(r_lib.with_name(r_lib.name + ".lock"))
    with contextlib.ExitStack() as stack:
        for lock in locks:
            stack.enter_context(build.file_lock(lock, shared=True))
        yield


def _summary_or_driver_error(execution: _Execution, log: _Buffer) -> dict[str, Any]:
    """Run a reset step and write its summary; a driver failure still leaves an ``E_DRIVER`` summary."""
    result = execution.keyed.result
    try:
        _mkdir(result / LOGS)
        log.open(result / LOGS / DRIVER_LOG)
        _record_attempt(result, execution.attempt, execution.config)
        summary = execution.run()
        cache.write_summary(result, summary)
        return summary
    except (OSError, TypeError, ValueError, RunError):
        _log().error("driver error\n%s", _trace(execution.config.profile))
        if execution.released:
            restricted.withdraw(execution.config.profile, execution.keyed.key)
            execution.released = False
        summary = execution.driver_error_summary()
        with contextlib.suppress(OSError, TypeError, ValueError):
            cache.write_summary(result, summary)
        return summary


class _Execution:
    """One claimed run of a step: `refusals` before the reset, then `run`, which returns the summary."""

    def __init__(
        self,
        step: StepSpec,
        analysis: str,
        config: RunConfig,
        upstream: Mapping[str, StepOutcome],
        schemas: Mapping[str, MetricsSchema],
        keyed: _Keyed,
    ) -> None:
        self.step, self.analysis, self.config, self.keyed = step, analysis, config, keyed
        self.upstream, self.schemas = upstream, schemas
        self.result = keyed.result
        self.work = keyed.paths["out"]
        self.tmp = keyed.paths["tmp"]
        self.codes: set[str] = set()
        self.executed = False
        self.rc: int | None = None
        self.preamble: dict[str, Any] | None = None
        self.passed: bool | None = None
        self.verdict: str | None = None
        self.extracted: dict[str, Any] | None = None
        self.frame: tuple[str | None, str | None, str | None] = (None, None, None)
        self.gate: Gate | None = None
        self.venv: env.VenvResult | None = None
        self.overlay: LockRef | None = None
        self.installed: str | None = None
        self.host: dict[str, Any] | None = None
        self.env: dict[str, str] = {}
        self.r_bins: list[str] = []
        self.recorded_sha: str | None = None
        self.argv: list[str] = []
        self.started = _now()
        self.attempt = 1
        self.resumed = False
        self.released: bool | None = False if step.restricted else None
        self.closure: list[str] | None = None
        self.probe = False

    # --- before the reset ----------------------------------------------------------------------

    def refusals(self, log: bool = True) -> None:
        """Refuse without touching the result dir, so a previous run's diagnostics survive.

        Raises:
            RunError: ``E_SCAN_HOOK_MISSING`` (a restricted step whose profile's scan hook cannot run),
                ``E_SANDBOX_UNAVAILABLE`` (a mount refuses the read-only remount; the sweep's line goes
                to ``R/logs/driver.log``), ``E_NO_USERNS``, ``E_ENV_MISSING``, ``E_ENV_UNCHECKED``,
                ``E_ENV_CHANGED`` (the dist-info METADATA in the venv no longer name the installed set, or an
                notebook venv's kernel specs changed), ``E_GPU_MISSING`` or ``E_DRIVER_OLD``.
        """
        if self.step.restricted and restricted.hook_missing(self.config.profile):
            raise RunError(restricted.HOOK_MISSING)
        try:
            ready = _ready(self.step, self.analysis, self.config)
        except RunError as error:
            if error.code == "E_SANDBOX_UNAVAILABLE" and log:
                _log_refusal(self.result, f"sandbox unavailable on this node: {error.detail}")
            raise
        self.venv, self.overlay, self.installed, self.host = ready

    # --- the run -------------------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Run the step and everything after it.

        Returns:
            The summary; provenance carries the same exit.
        """
        try:
            self.closure = self._input_closure()
            self._prepare()
            self._exec()
            self._after()
            if self.executed and self.rc == 0 and not self._failing():
                self._adapt()
        except RunError as error:
            self.codes.add(error.code)
        except (digest.DigestError, cache.CacheError, metrics.MetricsError) as error:
            self.codes.add(error.code)
        except Exception:
            _log().error("driver error\n%s", _trace(self.config.profile))
            self.codes.add("E_DRIVER")
        if self.config.no_netns:
            self.codes.add("E_NOT_REPORTABLE")
        self._closure_recheck()
        if self.codes & INTEGRITY_CODES:
            try:
                _discard_store(self.result, self.step)
            except OSError:
                _log().error("could not remove the resume store\n%s", _trace(self.config.profile))
                self.codes.add("E_DRIVER")
        outputs = self._outputs()
        self._engine_logs()
        for scratch in (self.tmp, self.result / UP, self.result / ADAPTER_TMP, self.result / R_SESSION_DIR):
            try:
                _remove_tree(scratch)
            except OSError:
                _log().error("could not remove a scratch dir\n%s", _trace(self.config.profile))
                self.codes.add("E_DRIVER")
        self._record(outputs)
        self._withdraw_extracted()
        if self.step.restricted:
            self._release()
        return self._summary()

    def _engine_logs(self) -> None:
        """Copy a served step's server logs to ``R/logs/engine-<name>`` (mode 600, at most `ENGINE_LOG_MAX` bytes each).

        Links, other file types and names off `_LOG_NAME` are skipped.
        """
        if not self._served():
            return
        source_dir = self.tmp / engine.LOG_DIR
        try:
            if not stat.S_ISDIR(os.lstat(source_dir).st_mode):
                return
            names = sorted(os.listdir(source_dir))
        except FileNotFoundError:
            return
        except OSError:
            _log().error("could not list the engine logs\n%s", _trace(self.config.profile))
            return
        for name in names:
            if not _LOG_NAME.match(name):
                continue
            try:
                fd = os.open(source_dir / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as source_file:
                    if not stat.S_ISREG(os.fstat(source_file.fileno()).st_mode):
                        continue
                    target = self.result / LOGS / f"engine-{name}"
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                    with os.fdopen(os.open(target, flags, 0o600), "wb") as handle:
                        handle.write(source_file.read(ENGINE_LOG_MAX))
            except OSError:
                _log().error("could not copy an engine log\n%s", _trace(self.config.profile))

    def _make_gathers(self) -> None:
        """``R/up/<step>`` for each sharded need: links ``<i>`` to each shard's ``work/``."""
        if not self.keyed.gathers:
            return
        up = _mkdir(self.result / UP)
        for name, outs in self.keyed.gathers.items():
            gather = _mkdir(up / name)
            for index, out in enumerate(outs):
                os.symlink(os.path.realpath(out / WORK), gather / str(index))

    def _closure_recheck(self) -> None:
        """Fail a public step, and remove its ``work/``, when an input of its closure became restricted mid-run."""
        if self.closure is None or not restricted.closure_now_restricted(
            self.closure, self.config.base_dir, self.config.profile
        ):
            return
        self.codes.add(restricted.CODE)
        try:
            _remove_tree(self.work)
        except OSError:
            _log().error("could not remove a withdrawn work dir\n%s", _trace(self.config.profile))
            self.codes.add("E_DRIVER")

    def _input_closure(self) -> list[str] | None:
        """A public step's registered inputs and its upstream steps' closures (from their summaries), sorted."""
        if self.step.restricted:
            return None
        found = set(self.step.lock_inputs)
        for name in self.step.needs:
            need = self.upstream[name]
            outs = [need.out] if need.out is not None else list(need.shards)
            if not outs:
                raise RunError("E_UPSTREAM_CLOSURE")
            for out in outs:
                try:
                    data = json.loads(_read_nofollow(out / cache.SUMMARY))
                except (OSError, ValueError):
                    data = None
                closure = data.get("input_closure") if isinstance(data, dict) else None
                if not isinstance(closure, list) or not all(isinstance(c, str) for c in closure):
                    raise RunError("E_UPSTREAM_CLOSURE")
                found.update(closure)
        return sorted(found)

    def _scan_log(self) -> Path | None:
        """``R/logs/scan.log`` for a restricted step; a public step keeps no hook output."""
        return self.result / LOGS / restricted.SCAN_LOG if self.step.restricted else None

    def _release(self) -> None:
        """Release a done restricted step's metrics (`restricted.release`), or record ``W_RELEASE_REFUSED``."""
        if self._exit() != 0 or not (self.result / METRICS).is_file():
            return
        self.released = True
        if restricted.release(self.result, self.keyed.key, self.config.profile, self._summary(), self._scan_log()):
            return
        self.released = False
        self.codes.add(restricted.RELEASE_REFUSED)

    def _withdraw_extracted(self) -> None:
        """Remove ``work/extracted.json`` and the summary's values unless the step succeeds."""
        if self.extracted is None or self._exit() == 0:
            return
        self.extracted = None
        try:
            (self.work / EXTRACTED).unlink(missing_ok=True)
        except OSError:
            _log().error("could not remove extracted values\n%s", _trace(self.config.profile))
            self.codes.add("E_DRIVER")

    def driver_error_summary(self) -> dict[str, Any]:
        """The summary of a run the driver could not finish: ``E_DRIVER`` and a non-zero exit."""
        self.codes.add("E_DRIVER")
        return self._summary()

    def _failing(self) -> bool:
        return any(c.startswith("E_") for c in self.codes)

    def _exit(self) -> int:
        if self.rc is not None and self.rc != 0:
            return self.rc
        return EXIT_DRIVER if self._failing() else 0

    def _summary(self) -> dict[str, Any]:
        pre = self.preamble or {}
        return {
            "exit": self._exit(),
            "exc_class": self.frame[0],
            "frame": self.frame[1],
            "frame_external": self.frame[2],
            "codes": sorted(self.codes),
            "pass": self.passed,
            "sys_prefix_ok": None if self.preamble is None else self._prefix_ok(),
            "torch": pre.get("torch"),
            "torch_cuda": pre.get("torch_cuda"),
            "canary_failed": pre.get("canary_failed"),
            "executed": self.executed,
            "verdict": self.verdict,
            "extracted": self.extracted,
            "released": self.released,
            "input_closure": self.closure,
            "attempt": self.attempt,
        }

    # --- before the step ----------------------------------------------------------------------

    def _prepare(self) -> None:
        step, config = self.step, self.config
        if not self.resumed:
            _mkdir(self.work)
        elif not stat.S_ISDIR(os.lstat(self.work).st_mode):
            raise RunError("E_DRIVER")
        _mkdir(self.tmp)
        for sub in ("home", "ipython", "jupyter", "jupyter/runtime", "jupyter/data", "jupyter/config", "cache"):
            _mkdir(self.tmp / sub)
        _mkdir(self.tmp / "cuda-cache")
        self._make_gathers()
        if step.kind in NOTEBOOK_KINDS:
            _mkdir(self.work / "notebooks")
        if step.hf_weights:
            _mkdir(self.tmp / "hf")
            try:
                weights.build_hub_view(self.tmp / "hf-hub", step, config.profile)
            except weights.WeightsError as error:
                raise RunError(error.code) from None
        if step.url_weights:
            _mkdir(self.tmp / "torch")
            try:
                weights.place_url_weights(self.tmp, step, config.profile)
            except weights.WeightsError as error:
                raise RunError(error.code) from None
        if not self.probe:
            self._stage()
        try:
            self.env, _, self.recorded_sha = sandbox.build_env(
                step, config.profile, self._inner_paths(), parent=config.parent_env, shard=self.keyed.shard
            )
        except ValueError:
            raise RunError("E_ENV_BUILD") from None
        if step.kind in cache.R_KINDS:
            _empty_file(Path(self._render(sandbox.R_STARTUP_TEMPLATE)))
            self._r_env()
            self._r_session()

    def _bound_roots(self) -> dict[str, Path]:
        """The data roots the sandbox binds.

        Those behind the step's inputs, stage and lock inputs, and the roots holding the hub cache or the URL
        weights root when the step declares Hugging Face or URL weights.
        """
        profile = self.config.profile
        names = declared_roots(self.step, (e.root for e in self.keyed.entries.values()))
        held = [
            *([profile.hf_hub_cache] if self.step.hf_weights and profile.hf_hub_cache is not None else []),
            *([profile.url_weights_root] if self.step.url_weights and profile.url_weights_root is not None else []),
        ]
        for name, root in profile.roots.items():
            if any(_under(os.path.realpath(p), os.path.realpath(root)) for p in held):
                names.add(name)
        return {n: r for n, r in profile.roots.items() if n in names}

    def _unbound_masks(self, roots: list[Path], rw: list[Path], extra: list[Path]) -> list[Path]:
        """The masks that hide the undeclared roots (`_masks_around`).

        An undeclared root that holds no path the sandbox needs is masked whole. One that holds some (a declared root
        nested in it, the step's result dir, the cache) has every dir masked that is not on the way to one of them,
        level by level (`_masks_around`); the files on the way stay visible. One that lies under a needed path is
        left alone.
        """
        profile = self.config.profile
        needed: list[str | Path] = [*roots, *rw, *extra, self.result, self.config.cache, self.tmp, *self.r_bins]
        needed += [sys.executable, sys.prefix, sys.base_prefix]
        needed += [d for native in profile.native.values() for d in (*native.bin_dirs, *native.lib_dirs)]
        needed += [p for p in (profile.modules_init,) if p is not None]
        real = sorted({os.path.realpath(p) for p in needed})
        stops = [profile.results_root, profile.runs_root, profile.slurm_logs_root, *profile.rw_under_roots]
        stops += [p for p in (profile.restricted_results_root, profile.released_metrics_root) if p is not None]
        stops += [p for p in (profile.job_tmp_root,) if p is not None]
        stop_real = [os.path.realpath(p) for p in stops]
        out: list[Path] = []
        for root in profile.roots.values():
            if root in roots:
                continue
            top = os.path.realpath(root)
            if any(_under(top, p) for p in real):
                continue
            inside = [p for p in real if _under(p, top)]
            out += _masks_around(top, inside, stop_real) if inside else [root]
        return out

    def _sandbox_args(self, rw: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
        gathers = self.keyed.gathers
        ups = [self.keyed.paths[f"up:{n}"] for n in self.step.needs if n not in gathers]
        ups += [out / WORK for outs in gathers.values() for out in outs]
        extra = [self.keyed.checkout.worktree, self.keyed.paths["venv"], *ups]
        return list(self._bound_roots().values()), rw, extra

    def _inner(self, rw: list[Path], tmp: Path) -> str:
        """Where a sandbox with these writable dirs shows ``tmp``: ``/tmp`` or the short fallback."""
        roots, rw_dirs, extra = self._sandbox_args(rw)
        return sandbox.inner_tmp(roots, rw_dirs, extra, tmp=tmp, visible=[self.result, self.config.cache])

    def _inner_paths(self) -> dict[str, str | os.PathLike[str]]:
        """The placeholder values the step sees: the keyed paths with ``tmp`` at its in-sandbox path."""
        return {**self.keyed.paths, "tmp": self._inner([self.work], self.tmp)}

    def _values(self) -> dict[str, str | os.PathLike[str]]:
        values: dict[str, str | os.PathLike[str]] = {k: os.path.realpath(v) for k, v in self._inner_paths().items()}
        values |= {f"root:{n}": os.path.realpath(r) for n, r in self._bound_roots().items()}
        return values

    def _render(self, template: str) -> str:
        try:
            return render(template, self._values())
        except KeyError:
            raise RunError("E_RENDER_PLACEHOLDER") from None
        except ValueError:
            raise RunError("E_RENDER_BAD") from None

    def _r_env(self) -> None:
        assert self.step.env.r_lib is not None
        r_lib = os.path.realpath(_r_lib(self.step, self.config.cache))
        try:
            module_env = json.loads((Path(r_lib) / env.MODULE_ENV).read_text())
        except (OSError, ValueError):
            raise RunError("E_R_MISSING") from None
        if not isinstance(module_env, dict):
            raise RunError("E_R_MISSING")
        system = {os.path.realpath(p) for p in sandbox.SYSTEM_PATH} | set(sandbox.SYSTEM_PATH)
        raw_path = module_env.get("PATH")
        module_path = raw_path if isinstance(raw_path, str) else ""
        self.r_bins = [p for p in module_path.split(":") if p and p not in system and os.path.realpath(p) not in system]
        native = [self.config.profile.native[n] for n in self.step.resources.native]
        self.env |= env.r_env_vars(
            {k: v for k, v in module_env.items() if k in ("PATH", "LD_LIBRARY_PATH") and isinstance(v, str)},
            r_lib,
            path_prefix=[os.path.join(self._render("{venv}"), "bin")],
            path_suffix=[*sandbox.SYSTEM_PATH, *(os.fspath(d) for n in native for d in n.bin_dirs)],
            native_lib_dirs=[os.fspath(d) for n in native for d in n.lib_dirs],
        )
        text = json.dumps(self.env, sort_keys=True, separators=(",", ":"))
        self.recorded_sha = hashlib.sha256(text.encode()).hexdigest()

    def _r_session(self) -> None:
        """Record the R session in the step's own sandbox and env, and compare it with ``SESSION.json``."""
        assert self.step.env.r_lib is not None
        r_lib = Path(os.path.realpath(_r_lib(self.step, self.config.cache)))
        try:
            recorded = json.loads((r_lib / env.SESSION).read_text())
        except (OSError, ValueError):
            raise RunError("E_R_MISSING") from None
        out = _mkdir(self.result / R_SESSION_DIR)
        script = _mkdir(self.result / ADAPTER_DIR) / "session.R"
        fd = _create(script)
        try:
            os.write(fd, env.r_session_script(self.step.env.r_packages).encode())
        finally:
            os.close(fd)
        argv = [sandbox.SH, "-c", WRAPPER, "sh", str(self._cwd()), "Rscript", "--vanilla", str(script), str(r_lib)]
        argv.append(str(out))
        rc, _ = self._spawn(self._sandbox(argv, [out], tmp=self.tmp), self.env, "rsession")
        if rc != 0:
            raise RunError("E_R_SESSION")
        try:
            for name in ("installed.tsv", "lib_paths.txt", "session_info.txt", "r_version.txt"):
                _refuse_link(out / name)
            current = env.read_r_session(out)
        except (OSError, RunError):
            raise RunError("E_R_SESSION") from None
        if not isinstance(recorded, dict) or any(recorded.get(k) != current[k] for k in env.R_SESSION_FIELDS):
            _log().error(
                "R session differs from SESSION.json in: %s",
                [k for k in env.R_SESSION_FIELDS if not isinstance(recorded, dict) or recorded.get(k) != current[k]],
            )
            raise RunError("E_R_SESSION")

    def _stage(self) -> None:
        target_root = _mkdir(self.work / STAGE)
        taken: set[Path] = set()
        for entry in self.step.stage:
            dest = PurePosixPath(self._render(entry.dest)) if entry.dest else PurePosixPath(".")
            if dest.is_absolute() or ".." in dest.parts or "\\" in str(dest):
                raise RunError("E_STAGE_BAD_DEST")
            root = _root_dir(entry.root, self.config, self.upstream, self.keyed.checkout.worktree)
            try:
                files = digest.matching_files(root, entry.patterns, require_nonempty=True)
            except digest.DigestError as error:
                raise RunError(error.code.replace("E_DIGEST_", "E_STAGE_")) from None
            if entry.root.startswith("up:"):
                real_root = os.path.realpath(root)
                if any(not _under(os.path.realpath(root / rel), real_root) for rel in files):
                    raise RunError("E_OUTPUT_SYMLINK")
            dirs = [] if self.step.restricted else restricted.restricted_dir_paths(self.config.profile)
            if any(_under(os.path.realpath(root / rel), d) for rel in files for d in dirs):
                raise RunError(restricted.CODE)
            for rel in files:
                target = target_root / dest / rel
                if target in taken:
                    raise RunError("E_STAGE_CONFLICT")
                taken.add(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with open(root / rel, "rb") as source_file:
                        fd = _create(target)
                        with os.fdopen(fd, "wb") as handle:
                            shutil.copyfileobj(source_file, handle)
                except OSError:
                    raise RunError("E_STAGE_UNREADABLE") from None

    # --- exec ----------------------------------------------------------------------------------

    def _sandbox(self, argv: list[str], rw: list[Path], *, tmp: Path | None) -> list[str]:
        roots, rw_dirs, extra = self._sandbox_args(rw)
        masked = [self.config.cache / "huggingface", *self._unbound_masks(roots, rw_dirs, extra)]
        if not self.step.restricted:
            masked += restricted.mask_dirs(self.config.profile)
        return sandbox.sandbox_argv(
            argv,
            roots,
            rw_dirs,
            extra,
            netns=not self.config.no_netns,
            tmp=tmp,
            visible=[self.result, self.config.cache],
            masked=masked,
        )

    def program_ok(self) -> bool | None:
        """Whether the step's program would pass the preamble's check, judged on the driver side.

        Builds the step env (no write) and applies `PROGRAM_RULE_CODE`. None when the working directory does
        not exist yet (a cwd under ``{out}``), so the check cannot be made before the run.
        """
        try:
            self.env, _, _ = sandbox.build_env(
                self.step, self.config.profile, self._inner_paths(), shard=self.keyed.shard
            )
        except ValueError:
            raise RunError("E_ENV_BUILD") from None
        if self.step.kind in cache.R_KINDS:
            self._r_env()
        try:
            cwd = self._cwd()
        except RunError:
            return None
        target = self._render(self.step.argv[0])
        if "/" in target and not os.path.isabs(target):
            target = os.path.join(cwd, target)
        namespace: dict[str, Any] = {}
        exec(PROGRAM_RULE_CODE, namespace)  # noqa: S102
        return bool(namespace["program_allowed"](target, self.env.get("PATH", ""), self._interpreter_rule()))

    def _cwd(self) -> Path:
        cwd = Path(self._render(self.step.cwd))
        cwd = cwd if cwd.is_absolute() else Path(os.path.realpath(self.keyed.checkout.worktree)) / cwd
        cwd = Path(os.path.realpath(cwd))
        allowed = [os.path.realpath(self.keyed.checkout.worktree), os.path.realpath(self.work)]
        if not cwd.is_dir() or not any(cwd == Path(a) or cwd.is_relative_to(a) for a in allowed):
            raise RunError("E_CWD")
        return cwd

    def _interpreter_rule(self) -> dict[str, list[str] | None]:
        """Where the step's program may live (see `_PREAMBLE_CODE`).

        Python kinds: found in the venv, its final target in the venv or the uv-managed install named by the
        venv's ``pyvenv.cfg``. R kinds: the R module's and native bin dirs (and the venv for ``ir_notebook``).
        """
        step = self.step
        native = [os.fspath(d) for n in step.resources.native for d in self.config.profile.native[n].bin_dirs]
        venv_path = self._render("{venv}")
        if step.kind in ("python", "notebook"):
            root = python_install_root(Path(venv_path))
            targets = [] if root is None else [os.path.realpath(root)]
            return {"dirs": [os.path.realpath(venv_path)], "targets": targets}
        places = [*self.r_bins, *native] if step.kind == "r" else [venv_path, *self.r_bins, *native]
        return {"dirs": [os.path.realpath(p) for p in places], "targets": None}

    def _exec(self) -> None:
        step, config = self.step, self.config
        argv = [self._render(a) for a in step.argv]
        cwd = self._cwd()
        self.argv = argv
        python = os.path.join(self._render("{venv}"), "bin", "python")
        host = config.profile.canary_host
        canary = NO_CANARY_CODE if host is None else sandbox.canary(host)
        preamble = _PREAMBLE_CODE.format(canary=canary, rule_code=PROGRAM_RULE_CODE)
        allowed = json.dumps(self._interpreter_rule())
        served = self._served()
        pipes: list[tuple[int, int]] = []
        try:
            pipes += [os.pipe(), *([os.pipe()] if served else [])]
            launch = json.dumps(self._launcher(pipes[1][1]) if served else [])
            wrapped = [sandbox.SH, "-c", WRAPPER, "sh", str(cwd), python, "-I", "-B", "-c", preamble, str(pipes[0][1])]
            sandboxed = self._sandbox([*wrapped, allowed, launch, *argv], [self.work], tmp=self.tmp)
        except BaseException:
            for fd in (fd for pair in pipes for fd in pair):
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise
        self.rc, reports = self._spawn(sandboxed, self.env, "step", pipes)
        self.preamble = _parse_preamble(reports[0])
        self.executed = (
            self.preamble is not None
            and self.preamble["canary_failed"] is True
            and self.preamble["interpreter_ok"] is True
        )
        if self.preamble is not None and self.host is not None:
            self.host |= {k: self.preamble[k] for k in ("python", "torch", "torch_cuda")}
        engine_code = engine.status_code(reports[1]) if served and self.executed else None
        if engine_code is not None:
            self.codes.add(engine_code)
            self.executed = False
        if self.executed and self.rc != 0:
            self.codes.add("E_STEP_FAILED")
            self.frame = _traceback(self.result / LOGS / "step.stderr.log", self.keyed.checkout.worktree)

    def _served(self) -> bool:
        """Whether the step's engine is served by the launcher (a ``vllm`` engine)."""
        return self.step.engine is not None and self.step.engine.name == "vllm"

    def _launcher(self, report_fd: int) -> list[str]:
        """The `engine.LAUNCHER_CODE` argv the preamble execs before a ``vllm`` step's own argv."""
        spec = self.step.engine
        assert spec is not None
        served = ("model", spec.model.repo, spec.model.revision)
        repo = next(w for w in self.step.hf_weights if (w.repo_type, w.repo, w.revision) == served)
        hub = self._render("{tmp}/hf-hub")
        model_dir = f"{hub}/{weights.repo_dir_name(repo.repo, repo.repo_type)}/snapshots/{repo.revision}"
        config = engine.launcher_config(
            spec, executable=self._render("{venv}/bin/vllm"), model_dir=model_dir, tmp=self._render("{tmp}")
        )
        senselab_root = str(Path(sys.modules["senselab"].__file__ or "").resolve().parent.parent)
        launcher = [sys.executable, "-I", "-B", "-c", engine.LAUNCHER_CODE]
        return [*launcher, senselab_root, str(report_fd), json.dumps(config)]

    def _spawn(
        self, argv: list[str], run_env: Mapping[str, str], name: str, pipes: Sequence[tuple[int, int]] = ()
    ) -> tuple[int, list[bytes]]:
        """Run a sandbox with stdout and stderr on driver-held log files, reading each pipe's ``(read, write)`` pair.

        Returns:
            The exit code and what each pipe carried, in order.
        """
        logs = self.result / LOGS
        out, err = _create(logs / f"{name}.stdout.log"), _create(logs / f"{name}.stderr.log")
        chunks: list[list[bytes]] = [[] for _ in pipes]
        readers: list[threading.Thread] = []
        closed: set[int] = set()
        try:
            proc = subprocess.Popen(
                argv,
                env=dict(run_env),
                cwd=self.result,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                pass_fds=tuple(write for _, write in pipes),
            )
            for (read, write), sink in zip(pipes, chunks):
                closed.add(write)
                os.close(write)
                readers.append(threading.Thread(target=_drain, args=(read, sink), daemon=True))
                readers[-1].start()
            try:
                rc = proc.wait(timeout=self.config.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RunError("E_TIMEOUT") from None
        finally:
            os.close(out)
            os.close(err)
            for _, write in pipes:
                if write not in closed:
                    with contextlib.suppress(OSError):
                        os.close(write)
            for reader in readers:
                reader.join()
            for read, _ in pipes:
                with contextlib.suppress(OSError):
                    os.close(read)
        return rc, [b"".join(sink) for sink in chunks]

    # --- after the step -----------------------------------------------------------------------

    def _prefix_ok(self) -> bool:
        prefix = (self.preamble or {}).get("sys_prefix")
        return isinstance(prefix, str) and os.path.realpath(prefix) == os.path.realpath(self.keyed.paths["venv"])

    def _after(self) -> None:
        pre = self.preamble
        if pre is None and self.rc == EXIT_CWD:
            self.codes.add("E_CWD")
        elif pre is None or pre["canary_failed"] is not True:
            self.codes.add("E_CANARY")
        elif not self._prefix_ok():
            self.codes.add("E_SYS_PREFIX")
        elif pre["interpreter_ok"] is not True:
            self.codes.add("E_STEP_INTERPRETER")
        if pre is not None and pre["canary_failed"] is True:
            self._torch_guard(pre)
        self._reserved_names()
        self._symlinks_out()
        for i, (spec, before) in enumerate(zip(self.step.inputs, self.keyed.input_digests)):
            root = _root_dir(spec.root, self.config, self.upstream, self.keyed.checkout.worktree)
            if not digest.digest_unchanged(before, digest.input_set_digest(root, spec.patterns)):
                _log().error("input %d changed during the step", i)
                self.codes.add("E_INPUT_MUTATED")
        if self.gate is not None:
            for input_id, entry in self.gate.entries.items():
                if inputs.precheck(entry, self.config.profile, self.gate.entries, self.gate.overlays[input_id]):
                    _log().error("a registered input changed during the step")
                    self.codes.add("E_INPUT_MUTATED")
        try:
            source.verify_checkout(self.keyed.checkout)
        except source.ReproduceSourceError as error:
            _log().error(
                "checkout changed during the step: %s\n%s", error.code, _withheld(self.config.profile, error.detail)
            )
            self.codes.add("E_SRC_MUTATED")
        assert self.venv is not None
        again = env.load_venv(self.venv.path, self.step.env, self.overlay)
        if (
            again is None
            or (again.env_key, again.overlay_sha256) != (self.venv.env_key, self.venv.overlay_sha256)
            or env.installed_sha256(self.venv.path) != self.installed
        ):
            self.codes.add("E_ENV_CHANGED")

    def _symlinks_out(self) -> None:
        """Refuse any symlink under ``work/`` that resolves outside ``work/``; none is followed."""
        work = os.path.realpath(self.work)
        for top, dirs, files in os.walk(self.work, followlinks=False):
            for name in [*dirs, *files]:
                path = os.path.join(top, name)
                if os.path.islink(path) and not _under(os.path.realpath(path), work):
                    self.codes.add("E_OUTPUT_SYMLINK")
                    return

    def _reserved_names(self) -> None:
        """Refuse and delete any file or dir under ``work/`` named like a driver-owned file."""
        found = False
        for top, dirs, files in os.walk(self.work, followlinks=False):
            for name in [*dirs, *files]:
                if name not in RESERVED_NAMES:
                    continue
                found = True
                path = Path(top) / name
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                    dirs.remove(name)
                else:
                    path.unlink()
        if found:
            self.codes.add("E_RESERVED_NAME")

    def _torch_guard(self, pre: Mapping[str, Any]) -> None:
        torch_cuda = pre.get("torch_cuda")
        if self.step.resources.gpu_arch and pre.get("torch") is not None and torch_cuda is None:
            self.codes.add("E_GPU_TORCH_CPU")
        max_cuda = self.step.env.max_cuda
        if max_cuda is not None and isinstance(torch_cuda, str) and version_tuple(torch_cuda) > version_tuple(max_cuda):
            self.codes.add("E_MAX_CUDA")

    # --- adapter, expectations -----------------------------------------------------------------

    def _adapt(self) -> None:
        step = self.step
        adapter_dir = self.result / ADAPTER_DIR
        if not adapter_dir.is_dir():
            _mkdir(adapter_dir)
        _refuse_link(adapter_dir)
        copy = adapter_dir / "adapter.py"
        data = self.keyed.adapter.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.keyed.adapter_sha256:
            raise RunError("E_ADAPTER_CHANGED")
        fd = _create(copy)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        scratch = _mkdir(self.result / ADAPTER_TMP)
        _mkdir(scratch / "home")
        senselab_root = str(Path(sys.modules["senselab"].__file__ or "").resolve().parent.parent)
        read, write = os.pipe()
        argv = [sys.executable, "-I", "-B", "-c", ADAPTER_RUNNER, senselab_root, str(write), str(copy), str(self.work)]
        inner = self._inner([scratch], scratch)
        adapter_env = {
            "PATH": ":".join(sandbox.SYSTEM_PATH),
            "HOME": f"{inner}/home",
            "TMPDIR": inner,
            **sandbox.FIXED_KEYED,
            **sandbox.OFFLINE,
            **{v: sandbox.PROXY for v in sandbox.PROXY_VARS},
            **{v.upper(): sandbox.PROXY for v in sandbox.PROXY_VARS},
            **{v: "" for v in sandbox.NO_PROXY_VARS},
        }
        wrapped = [sandbox.SH, "-c", WRAPPER, "sh", str(self.work), *argv]
        rc, [raw] = self._spawn(self._sandbox(wrapped, [scratch], tmp=scratch), adapter_env, "adapter", [(read, write)])
        if rc == EXIT_ADAPTER_IMPORT:
            raise RunError("E_ADAPTER_IMPORT")
        if rc != 0:
            raise RunError("E_ADAPTER_FAILED")
        try:
            obj = json.loads(raw.decode())
        except (UnicodeDecodeError, ValueError):
            raise RunError("E_ADAPTER_NO_METRICS") from None
        extracted: dict[str, Any] | None = None
        if step.extract:
            if not isinstance(obj, dict) or "metrics" not in obj:
                raise RunError("E_ADAPTER_NO_METRICS")
            if set(obj) != {"metrics", "extracted"}:
                raise RunError("E_EXTRACT")
            extracted, found_extract = extract.validate_extracted(
                obj["extracted"], step.extract, min_cell=self._min_cell()
            )
            self.codes.update(found_extract)
            obj = obj["metrics"]
        clean, found = metrics.validate_metrics(obj, step.metrics_schema, min_cell=self._min_cell(), writer="adapter")
        self.codes.update(found)
        if clean is None or (step.extract and extracted is None):
            return
        if extracted is not None:
            if not restricted.scan_values(self.config.profile, extracted, self.result, self._scan_log()):
                self.codes.add("E_EXTRACT")
            if self._failing():
                return
        upstream_metrics = {name: self._upstream_metrics(name) for name in _expect_sources(step)}
        final, passed, codes = evaluate_expect(step, clean, upstream_metrics)
        if final is None:
            self.codes.update(codes)
            return
        final_clean, found = metrics.validate_metrics(
            final, step.metrics_schema, min_cell=self._min_cell(), writer="driver"
        )
        self.codes.update(found)
        if final_clean is None:
            return
        if extracted is not None:
            _write_json(self.work / EXTRACTED, extracted)
            self.extracted = extracted
        _write_json(self.result / METRICS, final_clean)
        self.codes.update(codes)
        if step.expect:
            self.passed = passed
        verdict = final_clean.get("verdict")
        self.verdict = verdict if isinstance(verdict, str) else None

    def _upstream_metrics(self, name: str) -> dict[str, Any]:
        out = self.upstream[name].out
        schema = self.schemas.get(name)
        if out is None or schema is None:
            raise RunError("E_UPSTREAM_METRICS")
        try:
            obj = json.loads(_read_nofollow(out / METRICS))
        except (OSError, ValueError):
            raise RunError("E_UPSTREAM_METRICS") from None
        clean, _ = metrics.validate_metrics(obj, schema, min_cell=self._min_cell(), writer="driver")
        if clean is None:
            raise RunError("E_UPSTREAM_METRICS")
        return clean

    def _min_cell(self) -> int:
        return self.config.profile.policy.min_cell

    # --- provenance ----------------------------------------------------------------------------

    def _outputs(self) -> list[provenance.Artifact]:
        artifacts = []
        if "E_OUTPUT_SYMLINK" in self.codes:
            empty = digest.input_set_digest(self.result, [])
            return [provenance.Artifact(digest=empty[0], count=empty[1]) for _ in self.step.outputs]
        for pattern in self.step.outputs:
            succeeded = self._exit() == 0
            try:
                found = digest.input_set_digest(self.work, [pattern], require_nonempty=succeeded)
            except digest.DigestError as error:
                if succeeded:
                    self.codes.add("E_OUTPUT_MISSING" if error.code == "E_DIGEST_EMPTY" else error.code)
                found = digest.input_set_digest(self.result, [])
            artifacts.append(provenance.Artifact(digest=found[0], count=found[1]))
        return artifacts

    def _paths(self, spec: InputSpec) -> tuple[str, ...]:
        root = _root_dir(spec.root, self.config, self.upstream, self.keyed.checkout.worktree)
        return tuple(os.fspath(root / p) for p in spec.patterns)

    def _details(self) -> dict[str, Any]:
        """The record's details: the sources lock, the engine identity, and the draw's declared part.

        The draw also carries the key's ids and hashes (`_Keyed.key_inputs`: the manifest's base-relative path and
        sha256, the upstream keys, submodule commits, adapter and adapter-env sha256s, native digests, R digests,
        the reproduce source, patch-set and policy sha256s, the served model ``repo@revision`` and the shard), so
        the key can be rebuilt from the record, the manifest and the profile. `provenance.record_step` completes the
        draw with the GPU, CUDA and env lock it records (`provenance.DRAW_KEYS`).
        """
        step = self.step
        identity = None if step.engine is None else engine.engine_identity(step.engine)
        details: dict[str, Any] = {"sources_lock": self.keyed.lock_name, "sources_lock_sha256": self.keyed.lock_sha256}
        if identity is not None:
            details["engine"] = identity
        details["draw"] = {
            "seed": None if step.draw is None else step.draw.seed,
            "data_order_seed": None if step.draw is None else step.draw.data_order_seed,
            "sampling": {} if step.draw is None else dict(step.draw.sampling),
            "engine": identity,
            "concurrency": None if step.engine is None else step.engine.concurrency,
            "batch_size": None if step.engine is None else step.engine.batch_size,
            **self.keyed.key_inputs,
        }
        return details

    def _record(self, outputs: list[provenance.Artifact]) -> None:
        if self.venv is None or self.host is None:
            return
        record, dropped = provenance.drop_unrecordable_host_values(self.host)
        if dropped:
            _log().warning("host values not recorded: %s", ", ".join(dropped))
            self.codes.add("W_HOST_VALUE_DROPPED")
        confidential = self.config.profile.policy.confidential_provenance
        inputs = [
            provenance.Artifact(digest=d, count=n, root=spec.root, paths=None if confidential else self._paths(spec))
            for spec, (d, n) in zip(self.step.inputs, self.keyed.input_digests)
        ]
        argv_sha = hashlib.sha256(json.dumps(self.argv).encode()).hexdigest() if self.argv else None
        try:
            provenance.record_step(
                self.result / "prov",
                step_key=self.keyed.key,
                step=self.step.name,
                commit_sha=self.step.commit,
                venv=self.venv,
                torch_lock_sha256=None if self.step.env.torch is None else self.step.env.torch.lock_sha256,
                body_lock_sha256=self.step.env.body.lock_sha256,
                host=record,
                inputs=inputs,
                outputs=outputs,
                started=self.started,
                ended=_now(),
                exit_code=self._exit(),
                codes=sorted(self.codes),
                env_keys=sorted(self.env),
                env_sha256=self.recorded_sha,
                argv_sha256=argv_sha,
                argv=None if confidential or not self.argv else self.argv,
                details=self._details(),
            )
        except ValueError:
            _log().error("provenance refused\n%s", _trace(self.config.profile))
            self.codes.add("E_PROV_REFUSED")
        except (OSError, TypeError):
            _log().error("provenance failed\n%s", _trace(self.config.profile))
            self.codes.add("E_DRIVER")


def _drain(fd: int, chunks: list[bytes]) -> None:
    total = 0
    while chunk := os.read(fd, 65536):
        total += len(chunk)
        if total <= PIPE_LIMIT:
            chunks.append(chunk)


def _expect_sources(step: StepSpec) -> list[str]:
    names = [e.from_step.step for e in step.expect if e.from_step is not None]
    names += [s for e in step.expect if e.tolerance_from is not None for s in e.tolerance_from.steps]
    names += [s for e in step.expect if e.band is not None for s in e.band.sources()]
    return sorted(set(names))


def _parse_preamble(data: bytes) -> dict[str, Any] | None:
    """The preamble's JSON when it is exactly one object of the expected shape, else None (``E_CANARY``)."""
    try:
        lines = data.decode().splitlines()
        parsed = json.loads(lines[0]) if len(lines) == 1 else None
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != _PREAMBLE_KEYS:
        return None
    if not isinstance(parsed["canary_failed"], bool) or not isinstance(parsed["sys_prefix"], str):
        return None
    if not isinstance(parsed["interpreter_ok"], bool):
        return None
    for key in ("python", "torch", "torch_cuda"):
        value = parsed[key]
        if value is not None and not (isinstance(value, str) and _VERSION.match(value)):
            return None
    return parsed


def _traceback(stderr: Path, checkout: Path) -> tuple[str | None, str | None, str | None]:
    """The exception class, the last checkout-relative ``file:line`` and the last site-packages ``file:line``.

    All three come from the last Python traceback in the stderr tail. The third is the innermost frame outside
    the checkout under a ``site-packages`` or ``dist-packages`` dir, relative to it (``pandas/io/parquet.py:NN``);
    frames elsewhere (the stdlib, ``<frozen ...>``) are not reported. No message text is kept.
    """
    try:
        fd = os.open(stderr, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            handle.seek(max(0, os.fstat(handle.fileno()).st_size - TRACEBACK_TAIL))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None, None, None
    start = text.rfind("Traceback (most recent call last):")
    if start < 0:
        return None, None, None
    lines = text[start:].splitlines()[1:]
    root = os.path.realpath(checkout)
    frame = external = None
    exc = None
    for line in lines:
        match = _FRAME.match(line)
        if match:
            path = os.path.realpath(match.group(1))
            rel = os.path.relpath(path, root)
            if path.startswith(root + os.sep) and _CODE_PATH.match(rel) and ".." not in rel.split("/"):
                frame = f"{rel}:{match.group(2)}"
            else:
                external = _site_frame(match.group(1), match.group(2)) or external
        elif line and not line[0].isspace():
            found = _EXC_CLASS.match(line)
            exc = found.group(1) if found else None
            break
    return exc, frame, external


def _site_frame(path: str, line: str) -> str | None:
    """``<module path>:<line>`` relative to the last ``site-packages``/``dist-packages`` component, or None."""
    parts = os.path.normpath(path).split(os.sep)
    marks = [i for i, part in enumerate(parts) if part in _SITE_DIRS]
    if not marks:
        return None
    module = parts[marks[-1] + 1 :]
    rel = "/".join(module)
    if not module or ".." in module or not _CODE_PATH.match(rel):
        return None
    return f"{rel}:{line}"


# --- expectations ------------------------------------------------------------------------------


def _location(obj: dict[str, Any], address: str) -> dict[str, Any]:
    """The mapping an expectation's results are written into.

    That is its headline or secondary entry, its per-class entry, or the top level for a count or
    confusion cell.
    """
    if address.startswith("per_class."):
        entry: dict[str, Any] = obj["per_class"][address.split(".")[1]]
        return entry
    if address.startswith(("counts.", "confusion.")):
        return obj
    name, _, label = address.partition("@")
    for e in (*obj.get("headline", []), *obj.get("secondary", [])):
        if e.get("name") == name and (e.get("label") == label if label else True):
            found: dict[str, Any] = e
            return found
    return obj


def evaluate_expect(
    step: StepSpec, clean: Mapping[str, Any], upstream: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Evaluate a step's expectations against its validated metrics; only the driver writes the results.

    Each expectation is compared in its ``unit`` when it gives one, otherwise in the unit of the step's
    own metric entry; values in the other unit are converted (``pp`` = 100 × ``fraction``). A target
    is ``value`` or the ``from_step`` metric of an upstream step; a tolerance is ``tolerance`` or
    ``max(a, k * sd)`` over the expectation's own metric in the ``tolerance_from`` steps (sample
    standard deviation). A ``seed_band`` is judged by `bands.evaluate_band`, which also writes its
    ``verdict``; the top level gets the worst verdict over the step's bands. ``abs`` passes when
    ``|value - target| <= tolerance``; ``exact`` when the two are equal, within a relative ``1e-9`` when a
    unit was converted; ``none`` always passes and records the delta when it has a target.

    The results go into the metric's own entry (``target``, ``tolerance``, ``delta``, ``pass``), in that
    entry's own unit (converted back from the comparison unit): its headline or secondary entry, its
    per-class entry, or the top level for a count or confusion cell. A place addressed by several
    expectations gets only ``pass``, true when all of them pass. The top level gets ``pass`` for the
    whole step when there are expectations, so a count or confusion expectation writes only ``target``,
    ``tolerance`` and ``delta`` there, and only when it is the only expectation on the top level.

    Args:
        step: The step.
        clean: Its adapter's output after `metrics.validate_metrics`.
        upstream: For each step named by ``from_step`` or ``tolerance_from``, its driver-validated
            ``metrics.json``.

    Returns:
        ``(metrics, passed, codes)``: a copy of ``clean`` with the results written in, whether every
        expectation passed, and fixed codes. ``metrics`` is None when a value cannot be read, with that
        code (`metrics.ADDRESS_CODES`). Otherwise ``codes`` holds ``E_EXPECT`` when an ``abs`` or ``exact``
        expectation failed or a band's verdict is ``fail`` (an ``uninformative`` or ``characterise`` band
        does not pass, but is no failure), and the band codes of `bands.evaluate_band`.
    """
    final = json.loads(json.dumps(clean))
    results: list[tuple[Expect, Mapping[str, float | bool | str]]] = []
    codes: set[str] = set()
    try:
        for expect in step.expect:
            if expect.kind == "seed_band":
                fields, band_codes = bands.evaluate_band(expect, final, upstream)
                results.append((expect, fields))
                codes.update(band_codes)
            else:
                results.append((expect, _evaluate(expect, final, upstream)))
    except metrics.MetricsError as error:
        return None, False, [error.code]
    places: dict[int, list[Mapping[str, float | bool | str]]] = {}
    objects: dict[int, dict[str, Any]] = {}
    for expect, result in results:
        place = _location(final, expect.metric)
        places.setdefault(id(place), []).append(result)
        objects[id(place)] = place
    for ident, found in places.items():
        place = objects[ident]
        if place is final:
            if len(found) == 1:
                place.update({k: v for k, v in found[0].items() if k != "pass"})
        elif len(found) == 1:
            place.update(found[0])
        else:
            place["pass"] = all(bool(r["pass"]) for r in found)
    passed = all(bool(r["pass"]) for _, r in results)
    if any(r.get("verdict", "fail") == "fail" and not r["pass"] for _, r in results):
        codes.add("E_EXPECT")
    verdict = bands.worst_verdict([str(r["verdict"]) for _, r in results if "verdict" in r])
    if results:
        final["pass"] = passed
    if verdict is not None:
        final["verdict"] = verdict
    return final, passed, sorted(codes)


def _evaluate(
    expect: Expect, own: Mapping[str, Any], upstream: Mapping[str, Mapping[str, Any]]
) -> dict[str, float | bool]:
    raw, unit = metrics.metric_with_unit(own, expect.metric)
    work = expect.unit or unit
    converted = unit != work
    value = metrics.convert_unit(raw, unit, work)
    target: float | None = None
    if expect.value is not None:
        target = expect.value
    elif expect.from_step is not None:
        source_value, source_unit = metrics.metric_with_unit(upstream[expect.from_step.step], expect.from_step.metric)
        converted = converted or source_unit != work
        target = metrics.convert_unit(source_value, source_unit, work)
    tolerance: float | None = expect.tolerance
    if expect.tolerance_from is not None:
        rule = expect.tolerance_from
        spread = []
        for name in rule.steps:
            calibration, calibration_unit = metrics.metric_with_unit(upstream[name], expect.metric)
            converted = converted or calibration_unit != work
            spread.append(metrics.convert_unit(calibration, calibration_unit, work))
        tolerance = max(rule.a, rule.k * statistics.stdev(spread))
    result: dict[str, float | bool] = {}
    if target is None:
        result["pass"] = True
        return result
    delta = value - target
    if expect.kind == "abs":
        assert tolerance is not None
        passed = abs(delta) <= tolerance + 1e-12 * max(1.0, abs(target))
    elif expect.kind == "exact":
        passed = math.isclose(value, target, rel_tol=EXACT_RELATIVE, abs_tol=0.0) if converted else value == target
    else:
        passed = True
    result["target"] = metrics.convert_unit(target, work, unit)
    result["delta"] = metrics.convert_unit(delta, work, unit)
    if tolerance is not None:
        result["tolerance"] = metrics.convert_unit(tolerance, work, unit)
    result["pass"] = bool(passed) and math.isfinite(delta)
    return result


# --- a set of manifests ------------------------------------------------------------------------


def resolve_step(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    upstream: Mapping[str, StepOutcome] | None = None,
    shard: int | None = None,
) -> StepOutcome:
    """Key a step and report its done result, without running, claiming or linking anything.

    A batch job for a downstream step uses this for each upstream step: the upstream job finished first
    (``afterok``), and its key is computed again here from the same inputs, because a key is never
    remembered.

    Args:
        step: The step.
        analysis: The name of the manifest the step belongs to.
        config: The run configuration.
        upstream: The outcome of each of ``step.needs``.
        shard: One shard of a sharded step; None resolves every shard and combines them (`_combined`).

    Returns:
        ``skipped`` with exit 0 and the summary's codes when the result dir is done; ``never-ran`` when a
        need is not `StepOutcome.ok`; otherwise ``failed`` with ``E_UPSTREAM_NOT_DONE`` (the key is known
        but its result is not done) or the keying code.
    """
    upstream = upstream or {}
    if any(name not in upstream or not upstream[name].ok for name in step.needs):
        return StepOutcome(step.name, None, "never-ran", None, upstream_codes(step, upstream), None)
    if step.shards is not None and shard is None:
        return _combined(step, [resolve_step(step, analysis, config, upstream, i) for i in range(step.shards.count)])
    with _quiet_log():
        try:
            keyed = _key(step, analysis, config, upstream, shard)
        except (RunError, digest.DigestError, cache.CacheError) as error:
            return _failed(step, error.code)
        except (OSError, TypeError, ValueError):
            return _failed(step, "E_DRIVER")
    if not cache.is_done(keyed.result):
        return _failed(step, "E_UPSTREAM_NOT_DONE", keyed.key, keyed.result)
    return StepOutcome(step.name, keyed.key, "skipped", 0, _read_summary(keyed.result), keyed.result)


def resolve_steps(manifests: Sequence[Manifest], config: RunConfig, names: Collection[str]) -> dict[str, StepOutcome]:
    """Key the named steps and every step they depend on, in DAG order, without running anything (`resolve_step`).

    Returns:
        The outcome of each of those steps, by name.
    """
    config = _with_sources(config, manifests)
    analysis = {s.name: m.name for m in manifests for s in m.steps}
    specs = {s.name: s for m in manifests for s in m.steps}
    wanted, stack = set(names), list(names)
    while stack:
        for need in specs[stack.pop()].needs:
            if need not in wanted:
                wanted.add(need)
                stack.append(need)
    outcomes: dict[str, StepOutcome] = {}
    for step in toposort(list(specs.values())):
        if step.name in wanted:
            upstream = {n: outcomes[n] for n in step.needs}
            outcomes[step.name] = resolve_step(step, analysis[step.name], config, upstream)
    return outcomes


HOST_PROBE_EXIT: dict[str, int] = {"exec-error": 20, "exit-nonzero": 21, "timeout": 22, "sandbox-unavailable": 23}
"""The exit code of ``run … --step <s> --shard <i> --host-probe`` per failure reason of `host_probe` (0: it passed)."""
HOST_PROBE_SANDBOX_CHECK = "/usr/bin/true"
"""Run in the step's sandbox before the probe."""
HOST_PROBE_DIR = ".host-probe"
"""Under the step's results root: each probe's private result dir, removed after the probe."""
HOST_REFUSALS = frozenset({"E_SANDBOX_UNAVAILABLE", "E_NO_USERNS", "E_GPU_MISSING", "E_DRIVER_OLD"})
"""Refusals (`_ready`) that depend on the host, so a probe reports them as ``sandbox-unavailable``."""


def host_probe(manifests: Sequence[Manifest], config: RunConfig, step_name: str, shard: int) -> str | None:
    """Run a sharded step's ``host_probe`` on this host, in the step's sandbox with its binds, claiming nothing.

    A work-pool worker runs this before its first claim (`slurm.run_pool`). The step is keyed as its shard would be
    (its needs by `resolve_steps`), refused as a run would refuse it (`_Execution.refusals`) and prepared without its
    stage files, in a private result dir under ``<results root>/.host-probe/`` that is removed afterwards; its own
    result dir, claim and run links are never touched. The sandbox is started once with `HOST_PROBE_SANDBOX_CHECK`,
    then with the probe. A failure that does not depend on the host (keying, an upstream not done, an env or
    preparation code) passes, so the shard itself fails with its code.

    Args:
        manifests: The manifests of the submission.
        config: The run configuration.
        step_name: A sharded step with a ``host_probe``.
        shard: The shard index to key it as.

    Returns:
        None when the probe exits 0 or a failure does not depend on the host; otherwise the reason, a key of
        `HOST_PROBE_EXIT`: ``sandbox-unavailable`` (a `HOST_REFUSALS` code, or the sandbox does not start),
        ``exec-error`` (the probe exits 126 or 127), ``timeout`` (``host_probe_timeout_s`` passed; the sandbox is
        killed), ``exit-nonzero`` (any other exit).

    Raises:
        ValueError: If the step is not a sharded step of the manifests with a ``host_probe``.
    """
    config = _with_sources(config, manifests)
    specs = {s.name: s for m in manifests for s in m.steps}
    analysis = {s.name: m.name for m in manifests for s in m.steps}
    step = specs.get(step_name)
    if step is None or step.shards is None or step.host_probe is None:
        raise ValueError("host_probe needs a sharded step with a host_probe")
    try:
        resolved = resolve_steps(manifests, config, step.needs) if step.needs else {}
        upstream = {name: resolved[name] for name in step.needs}
        if not all(o.ok for o in upstream.values()):
            return None
        keyed = _key(step, analysis[step_name], config, upstream, shard)
    except (RunError, digest.DigestError, cache.CacheError, OSError, ValueError, TypeError, KeyError):
        return None
    top = results_root_of(step, config.profile) / HOST_PROBE_DIR
    try:
        top.mkdir(mode=0o770, parents=True, exist_ok=True)
        result = top / f"{keyed.key}-{uuid.uuid4().hex[:12]}"
        _mkdir(result)
    except OSError:
        return None
    try:
        paths = {**keyed.paths, "out": result / WORK, "tmp": result / TMP}
        paths |= {f"up:{name}": result / UP / name for name in keyed.gathers}
        probe = _Execution(step, analysis[step_name], config, upstream, {}, keyed._replace(result=result, paths=paths))
        probe.probe = True
        try:
            probe.refusals(log=False)
        except RunError as error:
            return "sandbox-unavailable" if error.code in HOST_REFUSALS else None
        try:
            _mkdir(result / LOGS)
            probe._prepare()
            check = probe._sandbox([HOST_PROBE_SANDBOX_CHECK], [probe.work], tmp=probe.tmp)
            argv = probe._sandbox([probe._render(a) for a in step.host_probe], [probe.work], tmp=probe.tmp)
        except (RunError, digest.DigestError, cache.CacheError, OSError, ValueError, TypeError):
            return None
        if _probe_exit(check, probe.env, result, step.host_probe_timeout_s) != 0:
            return "sandbox-unavailable"
        rc = _probe_exit(argv, probe.env, result, step.host_probe_timeout_s)
    finally:
        shutil.rmtree(result, ignore_errors=True)
    if rc == 0:
        return None
    if rc == "timeout":
        return "timeout"
    return "exec-error" if rc in (126, 127) else "exit-nonzero"


def _probe_exit(argv: list[str], run_env: Mapping[str, str], cwd: Path, timeout: float) -> int | str:
    """Run one sandbox with no output kept; its exit code, ``timeout`` (the sandbox killed) or 127."""
    try:
        proc = subprocess.Popen(  # noqa: S603
            argv,
            env=dict(run_env),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return 127
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return "timeout"


def step_row(outcome: StepOutcome, spec: StepSpec) -> dict[str, Any]:
    """The ``run.json`` row of a step's outcome.

    A sharded step's row also lists its shard keys (``shards``), or None unless every shard succeeded.
    """
    row = {
        "step": outcome.step,
        "key": outcome.key,
        "status": outcome.status,
        "exit": outcome.exit,
        "codes": list(outcome.codes),
        "restricted": spec.restricted,
    }
    if spec.shards is not None:
        row["shards"] = [out.name for out in outcome.shards] or None
    return row


def upstream_codes(step: StepSpec, upstream: Mapping[str, StepOutcome]) -> tuple[str, ...]:
    """Why a step never ran: the codes of its needs that did not succeed, else ``E_UPSTREAM_NOT_DONE``."""
    codes = {c for name in step.needs if name in upstream and not upstream[name].ok for c in upstream[name].codes}
    return tuple(sorted(codes)) or ("E_UPSTREAM_NOT_DONE",)


def never_ran_row(step: str, codes: Sequence[str] = (), restricted: bool | None = None) -> dict[str, Any]:
    """The ``run.json`` row of a step that did not run and will not: no key, no exit; ``restricted`` when known."""
    row: dict[str, Any] = {"step": step, "key": None, "status": "never-ran", "exit": None, "codes": list(codes)}
    if restricted is not None:
        row["restricted"] = restricted
    return row


def read_run_record(path: Path) -> list[dict[str, Any]]:
    """Read ``run.json``'s rows; an absent file has none.

    Args:
        path: The ``run.json`` file (its last component is not followed if it is a symlink).

    Returns:
        The rows, each a mapping with a string ``step``.

    Raises:
        ValueError: If the file is not ``{"steps": [{"step": <str>, ...}, ...]}``.
        OSError: If it exists and cannot be read.
    """
    try:
        data = json.loads(_read_nofollow(path))
    except FileNotFoundError:
        return []
    rows = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("step"), str) for r in rows):
        raise ValueError("run.json is not a run record")
    return rows


def update_run_record(
    runs_root: Path,
    date: datetime.date,
    analysis: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    order: Sequence[str],
    pending_only: bool = False,
    submission: str | None = None,
    allow_untagged: bool = False,
    untagged_only: bool = False,
    keep_statuses: Collection[str] = (),
) -> None:
    """Merge rows into ``<runs_root>/<date>/<analysis>/run.json`` under an exclusive lock.

    Each row replaces the fields of the same step's row and keeps the others (a submitted job's ``job``
    id survives its result). Rows are kept in ``order``, then by name.

    Args:
        runs_root: The profile's runs root.
        date: The run date.
        analysis: The manifest name.
        rows: Rows with at least ``step``.
        order: Step names in DAG order.
        pending_only: Change only rows that exist and are still ``pending``; others are left as they are.
        submission: Change only rows tagged with this submission id.
        allow_untagged: With ``submission``, also change rows with no submission tag (or no row at all), as a
            job's own row may be one a local run wrote.
        untagged_only: Change only rows with no submission tag (or no row): a local run never rewrites a
            submission's rows.
        keep_statuses: Leave rows whose current status is one of these as they are.

    Raises:
        OSError: If the run dir, the lock or the file cannot be written.
        ValueError: If the existing ``run.json`` is not a run record.
        cache.CacheError: If the analysis name or date cannot name a run dir.
    """
    run = cache.run_dir(runs_root, date, analysis)
    run.mkdir(parents=True, exist_ok=True)
    with build.exclusive_lock(run / RUN_LOCK):
        current = {r["step"]: r for r in read_run_record(run / RUN_JSON)}
        for row in rows:
            old = current.get(row["step"])
            if pending_only and (old is None or old.get("status") != PENDING):
                continue
            if submission is not None and not _tag_matches(old, submission, allow_untagged):
                continue
            if untagged_only and old is not None and old.get("submission") is not None:
                continue
            if old is not None and old.get("status") in keep_statuses:
                continue
            current[row["step"]] = {**(old or {}), **row}
        _write_ordered(run, current, order)


def _tag_matches(old: Mapping[str, Any] | None, submission: str, allow_untagged: bool) -> bool:
    if old is None or old.get("submission") is None:
        return allow_untagged
    return bool(old.get("submission") == submission)


class SubmissionOverlap(Exception):
    """A run dir holds ``pending`` rows of another submission; ``others`` names those submissions."""

    code = "E_SUBMIT_OVERLAP"

    def __init__(self, analysis: str, others: Sequence[str]) -> None:
        """Store the analysis and the other submission ids."""
        self.analysis = analysis
        self.others = tuple(others)
        super().__init__(f"E_SUBMIT_OVERLAP: {analysis}: {', '.join(self.others)}")


def reserve_run_record(
    runs_root: Path,
    date: datetime.date,
    analysis: str,
    order: Sequence[str],
    submission: str,
    restricted_flags: Mapping[str, bool] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Under the record's lock: refuse another submission's ``pending`` rows, then write placeholder rows.

    Every step of ``order`` gets ``{status: pending, job: null, submission}``. The check and the write share
    one lock, so of two submissions racing for one run dir exactly one reserves it.

    Args:
        runs_root: The profile's runs root.
        date: The run date.
        analysis: The manifest name.
        order: The analysis's step names in DAG order.
        submission: This submission's id.
        restricted_flags: Each step's ``restricted`` flag, written into its placeholder row.

    Returns:
        The rows the placeholders replaced (None where there was none), for `release_reservation`.

    Raises:
        SubmissionOverlap: If another submission still has a ``pending`` row there.
    """
    run = cache.run_dir(runs_root, date, analysis)
    run.mkdir(parents=True, exist_ok=True)
    with build.exclusive_lock(run / RUN_LOCK):
        current = {r["step"]: r for r in read_run_record(run / RUN_JSON)}
        others = sorted(
            {
                str(r.get("submission"))
                for r in current.values()
                if r.get("status") == PENDING and r.get("submission") != submission
            }
        )
        if others:
            raise SubmissionOverlap(analysis, others)
        snapshot = {name: current.get(name) for name in order}
        for name in order:
            flag = None if restricted_flags is None else restricted_flags.get(name)
            current[name] = {**never_ran_row(name, (), flag), "status": PENDING, "job": None, "submission": submission}
        _write_ordered(run, current, order)
    return snapshot


def release_reservation(
    runs_root: Path,
    date: datetime.date,
    analysis: str,
    order: Sequence[str],
    submission: str,
    snapshot: Mapping[str, Mapping[str, Any] | None],
    codes: Sequence[str] | None,
) -> None:
    """Undo this submission's still-``pending`` rows: restore the row each replaced, or settle it.

    A row another writer changed since (a job that ran, another submission) is left alone. Where the
    placeholder replaced a row, that row comes back; otherwise the row is removed (``codes`` None) or becomes
    ``never-ran`` with ``codes``, tagged with this submission.
    """
    run = cache.run_dir(runs_root, date, analysis)
    with build.exclusive_lock(run / RUN_LOCK):
        current = {r["step"]: r for r in read_run_record(run / RUN_JSON)}
        for name in order:
            row = current.get(name)
            if row is None or row.get("submission") != submission or row.get("status") != PENDING:
                continue
            before = snapshot.get(name)
            if before is not None:
                current[name] = dict(before)
            elif codes is None:
                del current[name]
            else:
                current[name] = {**row, **never_ran_row(name, codes)}
        _write_ordered(run, current, order)


def _write_ordered(run: Path, current: Mapping[str, Mapping[str, Any]], order: Sequence[str]) -> None:
    position = {name: index for index, name in enumerate(order)}
    steps = sorted(current.values(), key=lambda r: (position.get(r["step"], len(position)), r["step"]))
    _write_json(run / RUN_JSON, {"steps": steps})


def check_no_live_submission(runs_root: Path, date: datetime.date, analyses: Sequence[str]) -> None:
    """Refuse a local run while any submission still has ``pending`` rows in one of the run dirs.

    Raises:
        SubmissionOverlap: Naming the analysis and the submissions.
    """
    for name in analyses:
        rows = read_run_record(cache.run_dir(runs_root, date, name) / RUN_JSON)
        others = sorted({str(r.get("submission")) for r in rows if r.get("status") == PENDING and r.get("submission")})
        if others:
            raise SubmissionOverlap(name, others)


def pending_jobs(manifests: Sequence[Manifest], config: RunConfig, submission: str) -> list[str]:
    """The job ids recorded in a submission's rows that are still ``pending``."""
    jobs = []
    for manifest in manifests:
        rows = read_run_record(cache.run_dir(config.profile.runs_root, config.date, manifest.name) / RUN_JSON)
        jobs += [
            str(r["job"])
            for r in rows
            if r.get("status") == PENDING and r.get("submission") == submission and r.get("job")
        ]
    return jobs


def descendants(specs: Mapping[str, StepSpec], roots: set[str]) -> set[str]:
    """Every step that depends, directly or not, on one of ``roots``."""
    return _descendants(specs, roots)


def _descendants(specs: Mapping[str, StepSpec], roots: set[str]) -> set[str]:
    found: set[str] = set()
    changed = True
    while changed:
        changed = False
        for spec in specs.values():
            if spec.name not in found and any(n in roots or n in found for n in spec.needs):
                found.add(spec.name)
                changed = True
    return found


def finalize_run_records(
    manifests: Sequence[Manifest],
    config: RunConfig,
    submission: str | None = None,
    state_of: Callable[[str], str | None] | None = None,
) -> None:
    """Settle every row still ``pending`` once every job of a submission has ended.

    Steps are taken in DAG order. A placeholder row (a submission's, with no job id) was never submitted:
    ``never-ran`` with ``E_SUBMIT_ABORTED``. A pending step with a need that did not succeed was cancelled with its
    upstream (``--kill-on-invalid-dep``): ``never-ran`` with ``E_UPSTREAM_NOT_DONE``. Otherwise its own job
    ended without writing its row (killed, timed out, node failure): ``never-ran`` with
    ``E_JOB_ENDED_WITHOUT_RECORD`` and, when ``state_of`` knows it, the job's final state as ``slurm_state``.
    A requeued job's later row replaces either.

    Args:
        manifests: The manifests of the submission.
        config: The run configuration (its ``date`` is the submission's run date).
        submission: Only rows tagged with this submission id are touched; None touches every pending row.
        state_of: Maps a job id to its final state word (``TIMEOUT``, ``NODE_FAIL``, ``CANCELLED``), or None.
    """
    ordered = toposort([s for m in manifests for s in m.steps])
    analysis = {s.name: m.name for m in manifests for s in m.steps}
    rows: dict[str, dict[str, Any]] = {}
    for manifest in manifests:
        record = cache.run_dir(config.profile.runs_root, config.date, manifest.name) / RUN_JSON
        rows.update({r["step"]: r for r in read_run_record(record) if r["step"] in analysis})
    settled: dict[str, list[dict[str, Any]]] = {}
    for step in ordered:
        row = rows.get(step.name)
        if row is None or row.get("status") != PENDING:
            continue
        if submission is not None and row.get("submission") != submission:
            continue
        upstream_bad = any(not _row_ok(rows.get(n)) for n in step.needs)
        if row.get("job") is None and row.get("submission") is not None:
            new = never_ran_row(step.name, ("E_SUBMIT_ABORTED",), step.restricted)
        elif upstream_bad:
            new = never_ran_row(step.name, ("E_UPSTREAM_NOT_DONE",), step.restricted)
        else:
            new = never_ran_row(step.name, ("E_JOB_ENDED_WITHOUT_RECORD",), step.restricted)
            job = row.get("job")
            state = state_of(str(job)) if state_of is not None and job else None
            if state is not None:
                new["slurm_state"] = state
        rows[step.name] = {**row, **new}
        settled.setdefault(analysis[step.name], []).append(new)
    for name, new_rows in settled.items():
        order = [s.name for s in ordered if analysis[s.name] == name]
        update_run_record(
            config.profile.runs_root,
            config.date,
            name,
            new_rows,
            order=order,
            pending_only=True,
            submission=submission,
        )


def _row_ok(row: Mapping[str, Any] | None) -> bool:
    return row is not None and row.get("status") in ("executed", "skipped") and row.get("exit") == 0


class Plan(NamedTuple):
    """What a run would do with one step (`plan_steps`); ``codes`` are fixed codes only."""

    step: str
    key: str | None
    status: str
    env: str
    src: str
    codes: tuple[str, ...]


_ENV_STATE = {"E_ENV_MISSING": "missing", "E_ENV_UNCHECKED": "missing", "E_ENV_CHANGED": "changed"}


def plan_steps(manifests: Sequence[Manifest], config: RunConfig) -> list[Plan]:
    """What `run_steps` would do, in DAG order, without executing or writing anything.

    Each step is keyed exactly as a run keys it (its inputs are digested) when every upstream step is done;
    otherwise it waits on its upstream (``will-execute (upstream)``, no key), unless the inputs gate (`gate`)
    blocks it. A keyed step whose result dir is done is ``skipped``. Any other step is checked as a run
    checks it before reset (the inputs gate and `_ready`) and for its program (`_Execution.program_ok`): a
    refusal makes it ``blocked``, otherwise it is ``will-execute``. No claim is taken, no result dir or run
    record is touched, and nothing runs in a sandbox but the ``sandbox_status`` probe.

    Args:
        manifests: The manifests.
        config: The run configuration.

    Returns:
        One plan per step, in DAG order.

    Raises:
        ValueError: ``E_SPEC_RESTRICTED`` (`restricted.check_restricted`).
    """
    config = _with_sources(config, manifests)
    analysis = {s.name: m.name for m in manifests for s in m.steps}
    specs = {s.name: s for m in manifests for s in m.steps}
    ordered = toposort(list(specs.values()))
    restricted.check_manifest_set(manifests, config.base_dir, config.profile)
    plans: dict[str, Plan] = {}
    done: dict[str, StepOutcome] = {}
    with _quiet_log():
        for step in ordered:
            plans[step.name] = _plan(step, analysis[step.name], config, plans, done)
    return [plans[s.name] for s in ordered]


def _plan(
    step: StepSpec,
    analysis: str,
    config: RunConfig,
    plans: Mapping[str, Plan],
    done: dict[str, StepOutcome],
) -> Plan:
    env_state, src_state, codes = "ok", "ok", []
    try:
        _venv_ready(step, analysis, config)
    except RunError as error:
        env_state, codes = _ENV_STATE.get(error.code, "missing"), [error.code]
    try:
        source.prefetched_checkout(step, cache=config.cache)
    except source.ReproduceSourceError as error:
        src_state = "missing"
        codes.append("E_SRC_MISSING" if error.code == source.WORKTREE_MISSING else "E_SRC_MISMATCH")
    blocked_needs = [n for n in step.needs if plans[n].status == "blocked"]
    if blocked_needs:
        upstream = sorted({c for n in blocked_needs for c in plans[n].codes}) or ["E_UPSTREAM_NOT_DONE"]
        return Plan(step.name, None, "blocked", env_state, src_state, tuple(sorted({*codes, *upstream})))
    if any(n not in done for n in step.needs):
        codes += gate_codes(step, analysis, config)
        status = "blocked" if codes else "will-execute (upstream)"
        return Plan(step.name, None, status, env_state, src_state, tuple(sorted(set(codes))))
    if src_state != "ok":
        codes += gate_codes(step, analysis, config)
        return Plan(step.name, None, "blocked", env_state, src_state, tuple(sorted(set(codes))))
    upstream_outcomes = {n: done[n] for n in step.needs}
    shards: list[int | None] = [None] if step.shards is None else list(range(step.shards.count))
    try:
        keyeds = [_key(step, analysis, config, upstream_outcomes, i) for i in shards]
    except (RunError, digest.DigestError, cache.CacheError) as error:
        codes += [error.code, *gate_codes(step, analysis, config)]
        return Plan(step.name, None, "blocked", env_state, src_state, tuple(sorted(set(codes))))
    key = keyeds[0].key if step.shards is None else cache.shards_key([k.key for k in keyeds])
    todo = [k for k in keyeds if not cache.is_done(k.result)]
    if not todo:
        if step.shards is None:
            done[step.name] = StepOutcome(step.name, key, "skipped", 0, (), keyeds[0].result)
        else:
            done[step.name] = StepOutcome(step.name, key, "skipped", 0, (), None, tuple(k.result for k in keyeds))
        return Plan(step.name, key, "skipped", env_state, src_state, ())
    keyed = todo[0]
    codes += gate_codes(step, analysis, config, keyed.entries)
    execution = _Execution(step, analysis, config, upstream_outcomes, {}, keyed)
    try:
        execution.refusals(log=False)
        if execution.program_ok() is False:
            codes.append("E_STEP_INTERPRETER")
    except RunError as error:
        codes.append(error.code)
    status = "blocked" if codes else "will-execute"
    return Plan(step.name, key, status, env_state, src_state, tuple(sorted(set(codes))))


def run_steps(
    manifests: Sequence[Manifest],
    config: RunConfig,
    only: Collection[str] | None = None,
    submission: str | None = None,
    shard: int | None = None,
) -> list[StepOutcome]:
    """Run every step of a set of manifests in DAG order (`dag.toposort`), or only the named ones.

    A step whose need did not succeed (`StepOutcome.ok`) is ``never-ran``; the others run or skip as
    `run_step` decides. Each analysis gets ``<runs_root>/<date>/<analysis>/run.json`` listing its steps'
    keys, statuses, exits, codes and ``restricted`` flags; when it cannot be written, every step of that
    analysis also carries ``E_DRIVER`` and a non-zero exit (its result dirs are unchanged).

    With ``only``, the named steps run and every step they depend on, directly or not, is resolved with
    `resolve_step` (keyed, never run). Only the named steps' rows are written, merged into ``run.json``
    (`update_run_record`); a named step that did not succeed also turns its dependents' ``pending`` rows
    into ``never-ran``.

    Args:
        manifests: The manifests; step names are unique across them.
        config: The run configuration.
        only: Step names to run; None runs every step.
        submission: With ``only``, the submission id whose ``pending`` dependent rows a failure may settle.
        shard: With ``only`` naming one sharded step, run that shard alone (a work-pool item) and write no row:
            the step's row is the pool job's (`slurm.run_pool`).

    Returns:
        One outcome per step run, in run order (with ``only``, the named steps only).

    A local run (``submission`` None) refuses while any submission has ``pending`` rows in one of the run
    dirs, and never rewrites a row a submission tagged; rows of steps it did not run are kept.

    Raises:
        ValueError: If ``only`` names a step outside the manifests, ``shard`` comes without exactly one sharded
            step in ``only`` or is out of its range, or ``E_SPEC_RESTRICTED`` (`restricted.check_restricted`)
            before anything runs.
        SubmissionOverlap: For a local run while a submission is live in one of the run dirs.
    """
    config = _with_sources(config, manifests)
    analysis = {s.name: m.name for m in manifests for s in m.steps}
    specs = {s.name: s for m in manifests for s in m.steps}
    ordered = toposort(list(specs.values()))
    restricted.check_manifest_set(manifests, config.base_dir, config.profile)
    if submission is None:
        check_no_live_submission(config.profile.runs_root, config.date, sorted(set(analysis.values())))
    if shard is not None:
        named = specs.get(next(iter(only or ())), None) if only is not None and len(set(only)) == 1 else None
        shards = None if named is None else named.shards
        if shards is None or not 0 <= shard < shards.count:
            raise ValueError("--shard needs one sharded step and an index in its range")
    if only is not None:
        return _run_only(config, analysis, specs, ordered, set(only), submission, shard)
    outcomes: dict[str, StepOutcome] = {}
    for step in ordered:
        upstream = {name: outcomes[name] for name in step.needs}
        schemas = {name: specs[name].metrics_schema for name in _expect_sources(step)}
        outcomes[step.name] = run_step(step, analysis[step.name], config, upstream, schemas)
    for name in sorted(set(analysis.values())):
        rows = [outcomes[s.name] for s in ordered if analysis[s.name] == name]
        order = [s.name for s in ordered if analysis[s.name] == name]
        try:
            update_run_record(
                config.profile.runs_root,
                config.date,
                name,
                [step_row(o, specs[o.step]) for o in rows],
                order=order,
                untagged_only=True,
            )
        except (OSError, TypeError, ValueError, RunError, cache.CacheError):
            for o in rows:
                outcomes[o.step] = o._replace(codes=tuple(sorted({*o.codes, "E_DRIVER"})), exit=o.exit or EXIT_DRIVER)
    return [outcomes[s.name] for s in ordered]


def _run_only(
    config: RunConfig,
    analysis: Mapping[str, str],
    specs: Mapping[str, StepSpec],
    ordered: Sequence[StepSpec],
    only: set[str],
    submission: str | None,
    shard: int | None = None,
) -> list[StepOutcome]:
    unknown = sorted(only - set(specs))
    if unknown:
        raise ValueError(f"steps not in the manifests: {unknown}")
    wanted, stack = set(only), list(only)
    while stack:
        for need in specs[stack.pop()].needs:
            if need not in wanted:
                wanted.add(need)
                stack.append(need)
    outcomes: dict[str, StepOutcome] = {}
    for step in ordered:
        if step.name not in wanted:
            continue
        upstream = {name: outcomes[name] for name in step.needs}
        if step.name in only:
            schemas = {name: specs[name].metrics_schema for name in _expect_sources(step)}
            outcomes[step.name] = run_step(step, analysis[step.name], config, upstream, schemas, shard)
        else:
            outcomes[step.name] = resolve_step(step, analysis[step.name], config, upstream)
    selected = [outcomes[s.name] for s in ordered if s.name in only]
    if shard is not None:
        return selected
    failed = [o for o in selected if not o.ok]
    dependents = _descendants(specs, {o.step for o in failed}) - only
    why = tuple(sorted({c for o in failed for c in o.codes})) or ("E_UPSTREAM_NOT_DONE",)
    for name in sorted({analysis[o.step] for o in selected} | {analysis[d] for d in dependents}):
        order = [s.name for s in ordered if analysis[s.name] == name]
        own = [step_row(o, specs[o.step]) for o in selected if analysis[o.step] == name]
        gone = [never_ran_row(d, why, specs[d].restricted) for d in order if d in dependents]
        try:
            if own:
                update_run_record(
                    config.profile.runs_root,
                    config.date,
                    name,
                    own,
                    order=order,
                    submission=submission,
                    allow_untagged=True,
                    untagged_only=submission is None,
                )
            if gone:
                update_run_record(
                    config.profile.runs_root,
                    config.date,
                    name,
                    gone,
                    order=order,
                    pending_only=True,
                    submission=submission,
                )
        except (OSError, TypeError, ValueError, RunError, cache.CacheError):
            for o in selected:
                if analysis[o.step] == name:
                    outcomes[o.step] = o._replace(
                        codes=tuple(sorted({*o.codes, "E_DRIVER"})), exit=o.exit or EXIT_DRIVER
                    )
    return [outcomes[s.name] for s in ordered if s.name in only]
