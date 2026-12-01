"""Restricted steps: the declared ``restricted`` flag, checked at load against inputs, patterns and needs.

A step must declare ``restricted: true`` when it has a registered input that is restricted (flagged, or its
tree, manifest or original in a restricted dir), an
``inputs`` or ``stage`` entry on a data root whose pattern can name a path in a restricted dir (followed
through symlinks in the pattern's fixed prefix), or a ``needs`` entry on a restricted step
(`check_restricted`). A restricted step needs a profile with a restricted results root. A public step's
sandbox masks every restricted dir (`mask_dirs`).

A done restricted step's ``metrics.json`` and ``summary.json`` are copied to the profile's release root only
when the scan hook passes both (`release`); the hook fails closed (`run_scan_hook`). A public step's summary
records its ``input_closure``; verifying a restricted input purges every public result whose closure holds it
(`purge_closure`).

A failed step's code-only record goes to ``<released_metrics_root>/failures/<key>.json`` after the same hook passes
it, or as its codes alone when the hook fails (`write_failure`); a later success removes it (`clear_failure`).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from senselab.utils.reproduce import cache, digest, inputs
from senselab.utils.reproduce.spec import (
    POOLS_DIR,
    RESERVED_ROOT_NAMES,
    UNDECLARED_ROOT,
    InputSpec,
    Manifest,
    Profile,
    StageSpec,
    StepSpec,
    undeclared_root_paths,
)

CODE = "E_SPEC_RESTRICTED"
HOOK_MISSING = "E_SCAN_HOOK_MISSING"
RELEASE_REFUSED = "W_RELEASE_REFUSED"
SCAN_TIMEOUT_S = 300.0
SCAN_LOG = "scan.log"
HOOK_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}
RELEASED_FILES = ("metrics.json", "summary.json")
RELEASE_MODE = 0o660
PURGE_CLAIM_TIMEOUT_S = cache.CLAIM_TIMEOUT_S
"""Seconds the purge waits for a result's claim before counting it in flight."""
_CONTENDED_S = 0.5
"""A claim taken after waiting longer than this counts as released by a live holder."""
POOL_CONTROLLER_LOCK = ("controller", "lock")
"""A work pool's controller lock file, under the pool dir (`senselab.utils.work_pool.Controller.run`)."""
_KEY = re.compile(r"^[0-9a-f]{64}$")
PROFILE_FIELDS = ("restricted_dirs", "restricted_results_root", "released_metrics_root", "scan_hook")
_WILD = re.compile(r"[*?\[]")
FAILURES_DIR = "failures"
"""The dir under ``released_metrics_root`` holding failure records (`write_failure`)."""


def _under(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def _spellings(path: str | os.PathLike[str]) -> set[str]:
    return {os.path.normpath(path), os.path.realpath(path)}


def restricted_dir_paths(profile: Profile) -> list[str]:
    """Every restricted dir of the profile, as written and resolved (`inputs.restricted_dir_paths`)."""
    return inputs.restricted_dir_paths(profile)


def mask_dirs(profile: Profile) -> list[Path]:
    """The dirs a public step's sandbox masks; `sandbox.sandbox_script` masks each at its resolved path."""
    return list(profile.restricted_dirs)


def pattern_reaches(top: str | os.PathLike[str], pattern: str, dirs: Iterable[str]) -> bool:
    """Whether ``pattern`` under ``top`` can name a file in one of ``dirs``.

    The pattern's wildcard-free leading components are resolved as `digest` resolves them (a symlink there
    is followed); the rest is matched component by component against each dir below that prefix.
    """
    parts = pattern.split("/")
    fixed: list[str] = []
    for part in parts:
        if part == "**" or _WILD.search(part):
            break
        fixed.append(part)
    rest = parts[len(fixed) :]
    for base in _spellings(os.path.join(os.fspath(top), *fixed)):
        for d in dirs:
            if _under(base, d):
                return True
            if _under(d, base) and digest.reaches_below(rest, os.path.relpath(d, base).split("/")):
                return True
    return False


def input_is_restricted(entry: inputs.RegisteredInput, profile: Profile) -> bool:
    """Whether a registered input is flagged restricted, or its tree, manifest or original is in a restricted dir."""
    return entry.restricted or inputs.in_restricted_dir(entry, profile)


def _pattern_violation(step: StepSpec, profile: Profile, dirs: Sequence[str]) -> bool:
    entries: list[InputSpec | StageSpec] = [*step.inputs, *step.stage]
    for entry in entries:
        if entry.root.startswith("up:") or entry.root in RESERVED_ROOT_NAMES or entry.root not in profile.roots:
            continue
        if any(pattern_reaches(profile.roots[entry.root], p, dirs) for p in entry.patterns):
            return True
    return False


def violations(
    steps: Sequence[StepSpec], registry: Mapping[str, inputs.RegisteredInput], profile: Profile
) -> list[str]:
    """The names of steps whose ``restricted`` declaration is refused (`check_restricted`), sorted."""
    flagged = {s.name for s in steps if s.restricted}
    dirs = restricted_dir_paths(profile)
    bad = set()
    for step in steps:
        if step.restricted:
            if profile.restricted_results_root is None:
                bad.add(step.name)
            continue
        if (
            any(input_is_restricted(registry[i], profile) for i in step.lock_inputs if i in registry)
            or any(n in flagged for n in step.needs)
            or _pattern_violation(step, profile, dirs)
        ):
            bad.add(step.name)
    return sorted(bad)


def check_restricted(
    steps: Sequence[StepSpec], registry: Mapping[str, inputs.RegisteredInput], profile: Profile
) -> None:
    """Refuse a step set whose ``restricted`` declarations do not hold.

    Args:
        steps: Every step of the manifest set.
        registry: The registry entries of the steps' ``lock_inputs``, by id; an id missing here is refused
            later by the step's own lock checks.
        profile: The caller's profile.

    Raises:
        ValueError: ``E_SPEC_RESTRICTED: [<step names>]`` for a public step with a restricted registered
            input, a data-root pattern reaching a restricted dir or a need on a restricted step, and for a
            restricted step on a profile with no restricted results root.
    """
    bad = violations(steps, registry, profile)
    if bad:
        raise ValueError(f"{CODE}: {bad}")


def step_registry(steps: Iterable[StepSpec], base_dir: Path) -> dict[str, inputs.RegisteredInput]:
    """The registry entries of every ``lock_inputs`` id of ``steps`` that can be read; the others are left out."""
    out: dict[str, inputs.RegisteredInput] = {}
    for input_id in sorted({i for s in steps for i in s.lock_inputs}):
        try:
            out[input_id] = inputs.read_registry_entry(base_dir, input_id)[0]
        except inputs.InputError:
            continue
    return out


def undeclared_roots(steps: Sequence[StepSpec], registry: Mapping[str, inputs.RegisteredInput]) -> dict[str, list[str]]:
    """Each step's ``{root:<name>}`` paths that neither its ``inputs`` patterns nor its lock inputs' trees cover.

    A step with a lock input missing from ``registry`` is left out: its own lock checks refuse it later.
    """
    out: dict[str, list[str]] = {}
    for step in steps:
        if any(i not in registry for i in step.lock_inputs):
            continue
        trees: dict[str, list[str]] = {}
        for input_id in step.lock_inputs:
            trees.setdefault(registry[input_id].root, []).append(registry[input_id].relpath)
        uncovered = undeclared_root_paths(step, trees)
        if uncovered:
            out[step.name] = uncovered
    return out


def check_manifest_set(manifests: Sequence[Manifest], base_dir: Path, profile: Profile) -> None:
    """The manifest-set checks that need the registry (read from ``base_dir``).

    Raises:
        ValueError: ``E_SPEC_UNDECLARED_ROOT: {<step>: [<paths>]}`` for a ``{root:<name>}`` path no declared
            pattern or lock input tree covers (`undeclared_roots`); then as `check_restricted`; then
            ``E_INPUT_UNPURGED: [<ids>]`` for a restricted lock input whose public dependants the purge
            (``verify-inputs``) has not removed yet (`unpurged_inputs`).
    """
    steps = [s for m in manifests for s in m.steps]
    registry = step_registry(steps, base_dir)
    uncovered = undeclared_roots(steps, registry)
    if uncovered:
        raise ValueError(f"{UNDECLARED_ROOT}: {uncovered}")
    check_restricted(steps, registry, profile)
    unpurged = unpurged_inputs(steps, registry, profile)
    if unpurged:
        raise ValueError(f"{UNPURGED}: {unpurged}")


# --- the scan hook -----------------------------------------------------------------------------------------


def hook_missing(profile: Profile) -> bool:
    """Whether the scan hook cannot run: none named, `argv[0]` not executable, or an absolute argument absent."""
    hook = profile.scan_hook
    if not hook:
        return True
    program = hook[0]
    if not (os.path.isabs(program) and os.path.isfile(program) and os.access(program, os.X_OK)):
        return True
    return any(os.path.isabs(arg) and not os.path.exists(arg) for arg in hook[1:])


def _log_fd(log: Path | None) -> int:
    if log is None:
        return os.open(os.devnull, os.O_WRONLY)
    return os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o660)


def run_scan_hook(profile: Profile, path: str | os.PathLike[str], log: Path | None = None) -> bool:
    """Run ``scan_hook + [path]`` outside the sandbox; True only when it exits 0 within `SCAN_TIMEOUT_S`.

    The hook gets `HOOK_ENV` only, no stdin, and its own process group (killed on a timeout). Its output goes to
    ``log`` (appended), or nowhere. Fails closed: no hook, a non-zero exit, a timeout, a missing or
    non-executable program or any ``OSError`` is False.
    """
    if not profile.scan_hook:
        return False
    try:
        fd = _log_fd(log)
    except OSError:
        return False
    try:
        child = subprocess.Popen(
            [*profile.scan_hook, os.fspath(path)],
            env=dict(HOOK_ENV),
            stdin=subprocess.DEVNULL,
            stdout=fd,
            stderr=fd,
            start_new_session=True,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    finally:
        os.close(fd)
    try:
        return child.wait(timeout=SCAN_TIMEOUT_S) == 0
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except OSError:
            child.kill()
        child.wait()
        return False


def scan_values(profile: Profile, values: object, directory: Path, log: Path | None = None) -> bool:
    """Write ``values`` as JSON to a temporary file in ``directory``, run the hook on it, remove it."""
    path = directory / f".scan-{uuid.uuid4().hex}.json"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(values, handle, sort_keys=True)
        return run_scan_hook(profile, path, log)
    except (OSError, TypeError, ValueError):
        return False
    finally:
        try:
            path.unlink()
        except OSError:
            pass


# --- the release copy --------------------------------------------------------------------------------------


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, RELEASE_MODE)
    try:
        try:
            os.write(fd, data)
            os.fchmod(fd, RELEASE_MODE)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def release(result: Path, key: str, profile: Profile, summary: dict[str, object], log: Path | None = None) -> bool:
    """Scan a done restricted step's ``metrics.json`` and its final ``summary`` and, when both are clean, copy them.

    Args:
        result: The step's result dir; ``R/metrics.json`` has passed the driver's validator.
        key: The step key, naming ``<released_metrics_root>/<key>/``.
        profile: The profile (its ``scan_hook`` and ``released_metrics_root``).
        summary: The summary the step will write, with ``"released": true``.
        log: Where the hook's output goes.

    Returns:
        True when both files were scanned clean and copied (atomically, mode ``0660``). False otherwise, and
        then an earlier copy for the key is removed (`withdraw`); a symlink in the key's place, or a
        ``metrics.json`` that is a symlink, is refused and left as it is.
    """
    root = profile.released_metrics_root
    if root is None or not _KEY.match(key):
        return False
    target = root / key
    if target.is_symlink():
        return False
    staged = result / f".release-{uuid.uuid4().hex}"
    released = False
    try:
        os.mkdir(staged, 0o700)
        fd = os.open(result / RELEASED_FILES[0], os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            metrics = handle.read()
        data = {RELEASED_FILES[0]: metrics, RELEASED_FILES[1]: _summary_bytes(summary)}
        for name, content in data.items():
            _write(staged / name, content)
        if all(run_scan_hook(profile, staged / name, log) for name in RELEASED_FILES):
            target.mkdir(parents=True, exist_ok=True)
            for name, content in data.items():
                _write(target / name, content)
            released = True
    except OSError:
        released = False
    finally:
        shutil.rmtree(staged, ignore_errors=True)
        if not released:
            withdraw(profile, key)
    return released


def failure_path(profile: Profile, key: str) -> Path | None:
    """``<released_metrics_root>/failures/<key>.json``, or None with no release root or a malformed key."""
    root = profile.released_metrics_root
    if root is None or not _KEY.fullmatch(key):
        return None
    return root / FAILURES_DIR / f"{key}.json"


def write_failure(
    profile: Profile, key: str, record: Mapping[str, object], stage: Path, log: Path | None = None
) -> bool:
    """Scan a failed step's record and write it to `failure_path` (atomically, mode ``0660``).

    Args:
        profile: The profile (its ``scan_hook`` and ``released_metrics_root``).
        key: The step key.
        record: The record; it must hold ``codes``.
        stage: A dir agents do not read, where the hook's temporary copy is written (`scan_values`).
        log: Where the hook's output goes.

    Returns:
        True when the record was scanned clean and written. When the hook fails (closed, as for `release`),
        ``{"codes": ..., "scan_failed": true}`` is written instead and False returned; False also when
        nothing could be written (no release root, a symlink in the failures dir's place, an ``OSError``), and
        then an earlier record for the key is removed, so no stale record outlives a failed write.
    """
    path = failure_path(profile, key)
    if path is None or path.parent.is_symlink():
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = scan_values(profile, dict(record), stage, log)
        data = dict(record) if clean else {"codes": record["codes"], "scan_failed": True}
        _write(path, _summary_bytes(data))
    except (OSError, TypeError, ValueError, KeyError):
        clear_failure(profile, key)
        return False
    return clean


def clear_failure(profile: Profile, key: str) -> None:
    """Remove the key's failure record (a symlink there is removed itself, never followed)."""
    path = failure_path(profile, key)
    if path is not None and not path.parent.is_symlink():
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def withdraw(profile: Profile, key: str) -> None:
    """Remove ``<released_metrics_root>/<key>/`` when it is a directory (a symlink there is left alone)."""
    root = profile.released_metrics_root
    if root is None or not _KEY.match(key):
        return
    target = root / key
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target, ignore_errors=True)


def _summary_bytes(summary: dict[str, object]) -> bytes:
    """The bytes `cache.write_summary` writes for ``summary``."""
    return (json.dumps(dict(summary), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


# --- the closure purge -------------------------------------------------------------------------------------


UNPURGED = "E_INPUT_UNPURGED"
_NO_SUMMARY = "no-summary"
_NO_CLOSURE = "no-closure"
_UNREADABLE = "unreadable"


def _closure_state(out: Path) -> list[str] | str:
    """The summary's ``input_closure``, or why there is none.

    `_NO_SUMMARY` when no summary is readable, `_NO_CLOSURE` when it has no ``input_closure`` list (a summary
    written before A8 recorded closures).
    """
    try:
        fd = os.open(out / cache.SUMMARY, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            data = json.loads(handle.read())
    except (OSError, ValueError):
        return _NO_SUMMARY
    closure = data.get("input_closure") if isinstance(data, dict) else None
    return [c for c in closure if isinstance(c, str)] if isinstance(closure, list) else _NO_CLOSURE


def _closure_of(out: Path) -> list[str] | None:
    """The summary's ``input_closure``; None when it cannot say (no readable summary, or no closure recorded)."""
    state = _closure_state(out)
    return state if isinstance(state, list) else None


def _public_results(profile: Profile) -> list[Path]:
    root = profile.results_root
    if not root.is_dir():
        return []
    return [
        Path(e.path)
        for e in sorted(os.scandir(root), key=lambda e: e.name)
        if _KEY.match(e.name) and e.is_dir(follow_symlinks=False)
    ]


def _dependants(profile: Profile, input_ids: Iterable[str]) -> dict[str, int]:
    """For each id, the public results whose readable summary's closure holds it or has no closure; one read each."""
    wanted = set(input_ids)
    counts = dict.fromkeys(sorted(wanted), 0)
    if not wanted:
        return counts
    for out in _public_results(profile):
        state = _closure_state(out)
        if state == _NO_CLOSURE:
            hit = wanted
        elif isinstance(state, list):
            hit = wanted & set(state)
        else:
            continue
        for input_id in hit:
            counts[input_id] += 1
    return counts


def unpurged_dependants(profile: Profile, input_id: str) -> int:
    """How many public results the purge of ``input_id`` would remove that are not in flight.

    Those are results whose readable summary's ``input_closure`` holds the id, or that has no closure (pre-A8);
    a result with no readable summary yet (a run in flight, or one that died) is not counted here.
    """
    return _dependants(profile, [input_id])[input_id]


def unpurged_inputs(
    steps: Sequence[StepSpec], registry: Mapping[str, inputs.RegisteredInput], profile: Profile
) -> list[str]:
    """The restricted lock inputs of ``steps`` (`input_is_restricted`) that still have unpurged public dependants."""
    ids = sorted({i for s in steps for i in s.lock_inputs if i in registry})
    restricted_ids = [i for i in ids if input_is_restricted(registry[i], profile)]
    return [i for i, n in _dependants(profile, restricted_ids).items() if n]


def _run_links(runs_root: Path) -> list[Path]:
    """Every ``<runs_root>/<date>/<analysis>/<step>`` symlink, and every shard link ``<step>/<i>``.

    The work pools under ``<analysis>/pools`` hold no run links and are not entered.
    """
    found: list[Path] = []
    if not runs_root.is_dir():
        return found
    for day in (p for p in runs_root.iterdir() if p.is_dir() and not p.is_symlink()):
        for analysis in (p for p in day.iterdir() if p.is_dir() and not p.is_symlink()):
            for entry in analysis.iterdir():
                if entry.is_symlink():
                    found.append(entry)
                elif entry.is_dir() and entry.name != POOLS_DIR:
                    found += [p for p in entry.iterdir() if p.is_symlink()]
    return found


class Purge(NamedTuple):
    """What `purge_closure` did: result dirs removed, and results left alone because a run may still own them."""

    purged: int
    skipped_inflight: int


def _fresh_closure_state(out: Path) -> list[str] | str:
    """`_closure_state` read after listing the result dir; a summary listed but unreadable is `_UNREADABLE`."""
    try:
        names = os.listdir(out)
    except OSError:
        return _NO_SUMMARY
    state = _closure_state(out)
    return _UNREADABLE if state == _NO_SUMMARY and cache.SUMMARY in names else state


def _controller_running(pool: Path) -> bool:
    """Whether a work-pool controller holds ``pool``'s controller lock (a shared lock attempt is refused)."""
    try:
        handle = open(pool.joinpath(*POOL_CONTROLLER_LOCK))  # noqa: SIM115
    except OSError:
        return False
    with handle:
        try:
            fcntl.lockf(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.lockf(handle, fcntl.LOCK_UN)
        return False


def live_pools(runs_root: Path) -> int:
    """How many work pools ``<runs_root>/<date>/<analysis>/pools/<step>`` have a running controller."""
    count = 0
    if not runs_root.is_dir():
        return count
    for day in (p for p in runs_root.iterdir() if p.is_dir() and not p.is_symlink()):
        for analysis in (p for p in day.iterdir() if p.is_dir() and not p.is_symlink()):
            pools = analysis / POOLS_DIR
            if not pools.is_dir() or pools.is_symlink():
                continue
            count += sum(_controller_running(p) for p in pools.iterdir() if p.is_dir() and not p.is_symlink())
    return count


def purge_closure(profile: Profile, input_id: str) -> Purge:
    """Remove every public result whose summary's ``input_closure`` holds ``input_id``, and its run links.

    Each candidate is read again under its claim, after listing its dir (`_fresh_closure_state`). A closure that
    holds the id, in either read, removes the result; one without it keeps it. A summary with no
    ``input_closure`` (written before closures were recorded) removes it. A result with no readable summary is
    removed unless a run may still own it, in which case it is counted in ``skipped_inflight``: the claim was
    contended, the summary is listed but unreadable, or a work pool under the runs root has a running
    controller (`live_pools`). A claim that stays held for `PURGE_CLAIM_TIMEOUT_S` is counted the same way.
    Stateless: no earlier record is consulted, so a second call removes nothing.

    Returns:
        The counts (`Purge`).

    Raises:
        OSError: When a dir or link cannot be removed.
    """
    root = profile.results_root
    purged = skipped = 0
    links = None
    pools: int | None = None
    for out in _public_results(profile):
        first = _closure_of(out)
        if first is not None and input_id not in first:
            continue
        started = time.monotonic()
        try:
            with cache.claim(root, out.name, timeout=PURGE_CLAIM_TIMEOUT_S):
                contended = time.monotonic() - started > _CONTENDED_S
                state = _fresh_closure_state(out)
                seen = first is not None or (isinstance(state, list) and input_id in state)
                if not out.is_dir() or (isinstance(state, list) and not seen):
                    continue
                in_flight_state = state in (_NO_SUMMARY, _UNREADABLE) and first is None
                if in_flight_state:
                    pools = live_pools(profile.runs_root) if pools is None else pools
                    if contended or state == _UNREADABLE or pools:
                        skipped += 1
                        continue
                real = os.path.realpath(out)
                links = _run_links(profile.runs_root) if links is None else links
                for link in links:
                    if link.is_symlink() and os.path.realpath(link) == real:
                        link.unlink()
                shutil.rmtree(out)
                purged += 1
        except cache.CacheError:
            skipped += 1
    return Purge(purged, skipped)


def closure_now_restricted(closure: Iterable[str], base_dir: Path, profile: Profile) -> bool:
    """Whether any id of a closure is now restricted (`input_is_restricted`) or its registry entry unreadable."""
    for input_id in closure:
        try:
            entry = inputs.read_registry_entry(base_dir, input_id)[0]
        except inputs.InputError:
            return True
        if input_is_restricted(entry, profile):
            return True
    return False
