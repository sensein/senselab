"""The packaged catalogue, env locks and env licenses; the `senselab.packages` `register`."""

import importlib
from importlib import resources
from pathlib import Path

from senselab_core.kernel.declare import BackendSpec, Env, Registry, declare_module
from senselab_core.runtime.call import EnvUnreadable, Packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import (
    PIXI_LOCK_SUFFIX,
    CudaCompatibilityError,
    EnvGrouping,
    EnvHandle,
    EnvLockError,
    ManagedPythonMissing,
    current_env,
    ensure_env,
    env_built,
)
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile

from senselab._api.declarations import DECLARATION_MODULES

_DATA = resources.files("senselab").joinpath("data")
CATALOGUE = Catalogue.load(_DATA.joinpath("catalogue.yaml").read_text("utf-8"))
"""The packaged catalogue, `senselab/data/catalogue.yaml`."""
GROUPING = EnvGrouping.parse(_DATA.joinpath("env_grouping.yaml").read_text("utf-8"))
"""The packaged env grouping, `senselab/data/env_grouping.yaml`."""


def host_lock() -> Path | None:
    """Return the senselab lock, the `uv.lock` beside the `pyproject.toml` of the checkout this package runs from.

    None when no checkout lies above the package, as in an installed wheel.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "uv.lock").is_file():
            return parent / "uv.lock"
    return None


def open_env(
    backend: BackendSpec,
    profile: ExecutionProfile,
    device: str,
    *,
    grouping: EnvGrouping = GROUPING,
    registry: Registry | None = None,
) -> EnvHandle:
    """Open the env `backend` declares, for workers on `device`.

    A host backend is checked against the senselab lock, or the installed packages when the install ships none; any
    other is built from its group's lock in `data/env_locks/` with the torch build `device` needs.

    Raises:
        As `ensure_env`.
    """
    env = backend.env
    if env.kind == "host":
        lock = host_lock()
        root = Path(".") if lock is None else lock.parent
        return ensure_env(
            env,
            lock,
            root,
            settings=profile.envs,
            lease=profile.lease,
            device=device,
            try_s=_try_s(profile),
            requirements=backend.requirements,
            network=profile.network,
        )
    group, env_lock, workers = _built_from(backend, grouping, registry)
    return ensure_env(
        group,
        env_lock,
        profile.env_root(env.kind),
        settings=profile.envs,
        lease=profile.lease,
        device=device,
        try_s=_try_s(profile),
        workers=workers,
        network=profile.network,
    )


def _try_s(profile: ExecutionProfile) -> float | None:
    """Return the seconds an env's interpreter may take to start here; None when the workers run on other hosts."""
    return profile.worker.hello_s if profile.substrate.kind == "local" else None


def env_lock(backend: BackendSpec, *, grouping: EnvGrouping = GROUPING, registry: Registry | None = None) -> Path:
    """Return the lock `backend`'s env is built or checked from: the senselab lock for a host env, else its own.

    An isolated or server env's lock is its group's, under `data/env_locks/`.

    Raises:
        LookupError: a host env whose install ships no senselab lock.
    """
    if backend.env.kind == "host":
        lock = host_lock()
        if lock is None:
            raise LookupError(f"the host env of backend {backend.name!r} has no senselab lock in this install")
        return lock
    return _built_from(backend, grouping, registry)[1]


def _built_from(
    backend: BackendSpec, grouping: EnvGrouping, registry: Registry | None
) -> tuple[Env, Path, dict[str, Path]]:
    """Return the group env of an isolated or server backend, its lock and the worker modules overlaid on it.

    The overlay holds the worker modules of every backend in the group, so its members share one build.

    Raises:
        EnvLockError: the group's backends are of more than one env kind, or declare one worker module from two files.
    """
    group = grouping.resolve(backend.env)
    env_lock = Path(str(_DATA.joinpath("env_locks", f"{group.name}.txt")))
    pixi_lock = env_lock.with_name(f"{group.name}{PIXI_LOCK_SUFFIX}")
    env_lock = pixi_lock if pixi_lock.exists() else env_lock
    declared = PACKAGED.registry if registry is None else registry
    members = [backend] + [
        b
        for task in declared.tasks()
        for b in declared.backends(task.name)
        if b.env.name is not None and grouping.resolve(b.env).name == group.name
    ]
    if len({b.env.kind for b in members}) > 1:
        raise EnvLockError(f"group {group.name!r} holds backends of more than one env kind; one lock builds one kind")
    workers: dict[str, Path] = {}
    for member in members:
        for module, source in member.worker_sources.items():
            if workers.setdefault(module, Path(source)) != Path(source):
                raise EnvLockError(f"group {group.name!r} declares worker module {module!r} from two files")
    return group, env_lock, workers


def is_built(
    backend: BackendSpec,
    profile: ExecutionProfile,
    device: str,
    *,
    grouping: EnvGrouping = GROUPING,
    registry: Registry | None = None,
) -> bool:
    """Return whether the env `backend` declares is built under `profile` for `device`; a host env always is.

    Raises:
        As `env_built`.
    """
    if backend.env.kind == "host":
        return True
    group, env_lock, workers = _built_from(backend, grouping, registry)
    root = profile.env_root(backend.env.kind)
    return env_built(
        group, env_lock, root, settings=profile.envs, device=device, try_s=_try_s(profile), workers=workers
    )


def read_env(
    backend: BackendSpec,
    profile: ExecutionProfile,
    device: str,
    *,
    grouping: EnvGrouping = GROUPING,
    registry: Registry | None = None,
) -> EnvHandle | None:
    """Return the handle of the env `backend` declares if it is built for `device`, else None; builds nothing.

    A host env is always built: its handle is this interpreter's.

    Raises:
        EnvUnreadable: for any cause `current_env` or, for a host env, `open_env` fails.
    """
    try:
        if backend.env.kind == "host":
            return open_env(backend, profile, device)
        group, env_lock, workers = _built_from(backend, grouping, registry)
        root = profile.env_root(backend.env.kind)
        return current_env(
            group, env_lock, root, settings=profile.envs, device=device, try_s=_try_s(profile), workers=workers
        )
    except (EnvLockError, ManagedPythonMissing, CudaCompatibilityError, OSError, RuntimeError, LookupError) as err:
        raise EnvUnreadable(str(err)) from err


PACKAGED = Packaged(
    CATALOGUE,
    open_env,
    lock_records=packaged_lock_records("senselab", GROUPING.group_of),
    env_built=is_built,
    env_read=read_env,
    env_lock=env_lock,
)


def register(registry: Registry) -> Packaged:
    """Declare the tasks and backends of `DECLARATION_MODULES` in `registry` and return `PACKAGED`.

    Raises:
        As `declare_module`.
    """
    for name in DECLARATION_MODULES:
        declare_module(registry, importlib.import_module(name))
    return PACKAGED


def packaged_registry() -> Registry:
    """Return a new registry of the packaged tasks and backends alone.

    Raises:
        As `register`.
    """
    registry = Registry()
    register(registry)
    return registry
