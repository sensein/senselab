"""What a plan downloads: whether it is on this computer, the refusal of an offline run that lacks some, the fetch.

A plan downloads the env of each backend it uses and each pinned model, companions included. A hub model is kept in the
hub cache at its commit, a model at a URL under `<HF_HOME>/senselab/`. `fetch` keeps a record of each hub model beside
its files: `started` while it downloads, then `complete`, with the files that are there and their sizes.
"""

import contextlib
import errno
import functools
import logging
import os
import shlex
import stat
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, ValidationError
from senselab_worker.faults import without_queries
from senselab_worker.stage import kept_at, stage_url, write_blocks

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.call import packaged
from senselab_core.runtime.license_gate import judge_models
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.network import Offline
from senselab_core.runtime.profiles import ExecutionProfile, packaged_profiles
from senselab_core.runtime.retry import retry_on_transient_error
from senselab_core.runtime.revision import hub_lets
from senselab_core.runtime.storage import write_atomically

if TYPE_CHECKING:
    from huggingface_hub import RepoFile

    from senselab_core.runtime.planner import Plan

logger = logging.getLogger("senselab")

KEPT_DIR = "senselab"
"""The folder of `HF_HOME` for the models at a URL, and of a repository in the hub cache for its record."""
OWN_PROFILE = "YOUR_PROFILE.yaml"
"""What stands in a command for the file of a profile that is not a packaged one."""
_NAMED = 3
"""How many files a message names."""


class NotOnThisComputer(Offline, Refused):
    """An offline run needs a model or an env that is not on this computer."""


class NoAccess(RuntimeError, Refused):
    """The Hub does not let the user download a model of the run, whose owner asks for a sign-up."""


class FetchFailed(RuntimeError, Refused):
    """Some models or envs could not be fetched; the message names each, with the reason."""


@dataclass(frozen=True)
class Used:
    """A backend on a device, with the pinned models it downloads, and the nodes of a plan that use it."""

    backend: BackendSpec
    device: str
    models: tuple[ModelRef, ...] = ()
    nodes: tuple[str, ...] = ()

    @property
    def env(self) -> str:
        """The name of the env, for a person to read."""
        return f"environment {self.backend.env.name!r} for {self.device}"


@dataclass(frozen=True)
class Fetched:
    """What a fetch downloaded or built, and what was there before, each by its name."""

    fetched: tuple[str, ...] = ()
    present: tuple[str, ...] = ()

    def __str__(self) -> str:
        """Return a line for each."""
        return "\n".join([f"fetched: {n}" for n in self.fetched] + [f"already there: {n}" for n in self.present])


class FetchRecord(Frozen):
    """The state of a fetch of one commit.

    Attributes:
        state: `complete` when every file the Hub lists is there, less `unused`.
        unused: The patterns of the files a complete fetch left out.
        files: The size of each file. Of a started fetch, those of a model that was there before; it is there still.
    """

    state: Literal["started", "complete"]
    unused: tuple[str, ...] = ()
    files: Mapping[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)


def uses_of(planned: "Plan") -> tuple[Used, ...]:
    """Return what the nodes of `planned` use, in graph order; a node absent at plan time uses nothing.

    Raises:
        ValueError: as `Plan.model_refs`.
    """
    models: dict[str, list[ModelRef]] = {}
    for model in planned.model_refs():
        if model.ref.source in ("hf", "url"):
            models.setdefault(model.node, []).append(model.ref)
    found: dict[tuple[str, str, str, tuple[ModelRef, ...]], Used] = {}
    for node in planned.graph.nodes:
        if node.id in planned.absent:
            continue
        placed = planned.placement.nodes[node.id]
        refs = tuple(models.get(node.id, ()))
        key = (node.task, placed.backend, placed.device, refs)
        nodes = (*found[key].nodes, node.id) if key in found else (node.id,)
        found[key] = Used(backend_of(node.task, placed.backend), placed.device, refs, nodes)
    return tuple(found.values())


def backend_of(task: str, name: str) -> BackendSpec:
    """Return the backend `name` of `task`.

    Raises:
        UnknownTask: the task is not declared.
        ValueError: it has no such backend; the message names those it has.
    """
    backends = {b.name: b for b in packaged().registry.backends(task)}
    if name not in backends:
        raise ValueError(f"task {task!r} has no backend {name!r}; it has {', '.join(sorted(backends)) or 'none'}")
    return backends[name]


def _hub_closed(profile: ExecutionProfile) -> bool:
    from huggingface_hub import constants  # noqa: PLC0415 - keeps the Hub client out of import

    return profile.network == "offline" or bool(constants.HF_HUB_OFFLINE)


def missing(uses: Iterable[Used], profile: ExecutionProfile) -> dict[str, tuple[str, ...]]:
    """Return what `uses` need that is not on this computer and cannot be downloaded, by name, with the nodes using it.

    It is empty when `profile` is online, unless `HF_HUB_OFFLINE` is set, which keeps models alone from downloading.
    """
    if not _hub_closed(profile):
        return {}
    found: dict[str, tuple[str, ...]] = {}
    for used in uses:
        names = [name for ref in used.models if (name := _missing_model(ref))]
        if profile.network == "offline" and not _built(used, profile):
            names.append(used.env)
        for name in names:
            found[name] = (*found.get(name, ()), *used.nodes)
    return found


def _missing_model(ref: ModelRef) -> str:
    """Return the name of the model `ref` if it is not here or cannot be read, else empty.

    One that is accepted without a completed fetch, and may lack a file, is warned of.
    """
    try:
        if not is_there(ref):
            return f"model {ref}"
        doubt = _doubt(ref)
    except PermissionError as error:
        return f"model {ref}, which another user may have downloaded: this one cannot read {error.filename}"
    if doubt:
        warnings.warn(f"model {ref} was not fetched whole and may lack {doubt}; if it does not load, fetch it")
    return ""


def missing_text(planned: "Plan", profile: ExecutionProfile, only: frozenset[str] | None = None) -> str:
    """Return what an offline run of `planned` under `profile` lacks, a line each, then how to fetch it; else empty.

    With `only`, a model that no node of `only` uses is not named: the store holds the results of the others.
    """
    if not _hub_closed(profile):
        return ""
    uses = uses_of(planned)
    found = {
        name: nodes
        for name, nodes in missing(uses, profile).items()
        if only is None or name.startswith("environment") or only.intersection(nodes)
    }
    if not found:
        return ""
    policy = planned.config.license_policy if planned.config is not None else LicensePolicy()
    line = command(uses, profile, policy)
    own = (
        f" (with your file for {OWN_PROFILE}; a profile without a file needs `sl.fetch`)" if OWN_PROFILE in line else ""
    )
    return "\n".join(
        [
            *(f"- {name} (used by {', '.join(repr(n) for n in nodes)})" for name, nodes in found.items()),
            f"Fetch it once with `sl.fetch(plan)`, or with the command below{own}, on a computer with internet access "
            "that keeps these files in the same folders:",
            line,
        ]
    )


def refuse_missing(planned: "Plan", profile: ExecutionProfile, computed: Callable[[], frozenset[str]]) -> None:
    """Refuse a run of `planned` that cannot get what the nodes it computes need.

    `computed` gives those nodes; it is called only when something is missing.

    Raises:
        NotOnThisComputer: the run is offline and lacks an env, or a model of such a node.
        NoAccess: such a node downloads a model behind a sign-up, and the Hub does not let the user have it.
    """
    if missing_text(planned, profile) and (text := missing_text(planned, profile, computed())):
        raise NotOnThisComputer(f"this run is offline, and needs what is not on this computer:\n{text}")
    _refuse_no_access(planned, profile, computed)


def _refuse_no_access(planned: "Plan", profile: ExecutionProfile, computed: Callable[[], frozenset[str]]) -> None:
    """Raise `NoAccess` as `refuse_missing` says; the Hub is asked only of a model that is not on this computer."""
    unrecorded = any(placed.companions is None for placed in planned.placement.nodes.values())
    if _hub_closed(profile) or unrecorded:  # the run itself refuses, in its own words, a plan it cannot use
        return
    needed: dict[ModelRef, tuple[str, ...]] = {}
    for used in uses_of(planned):
        for ref in used.models:
            license_ = packaged().catalogue.license_of(ResolvedModel(ref=ref, identity=ref.ref))
            if ref.source == "hf" and license_ is not None and license_.gated and not _is_here(ref):
                needed[ref] = (*needed.get(ref, ()), *used.nodes)
    if not needed:
        return
    only = computed()
    refused = {ref: nodes for ref, nodes in needed.items() if only.intersection(nodes) and not hub_lets(ref.id)}
    if not refused:
        return
    said = [planned.without.get(node) for nodes in refused.values() for node in nodes]
    lines = [
        "this run downloads what the Hugging Face Hub does not let you have. Its owner asks for a sign-up:",
        *(
            f"- model {ref} (used by {', '.join(repr(n) for n in nodes)}): https://huggingface.co/{ref.id}"
            for ref, nodes in refused.items()
        ),
        "Sign in, accept the terms on that page, and give your access token as HF_TOKEN or by `hf auth login`.",
        *dict.fromkeys(s for s in said if s),
    ]
    raise NoAccess("\n".join(lines))


def _is_here(ref: ModelRef) -> bool:
    try:
        return is_there(ref)
    except PermissionError:
        return True


def command(uses: Iterable[Used], profile: ExecutionProfile, policy: LicensePolicy) -> str:
    """Return the `senselab fetch` command that gets all of `uses`: names and commits, and no path of the user's."""
    items: dict[str, None] = {}
    accepted: set[str] = set()
    for used in uses:
        backend = used.backend
        at = f"{backend.task}/{backend.name}:{used.device}"
        items |= dict.fromkeys(f"{at}={ref}" for ref in used.models) if used.models else {at: None}
        accepted |= set(judge_models(policy, backend, models_of(used), packaged().catalogue).accepted.values())
    words = [*items, "--profile", _profile_name(profile)]
    for name in sorted(accepted):
        words += ["--accept", name]
    return shlex.join(["senselab", "fetch", *words])


def models_of(used: Used) -> dict[str, ResolvedModel]:
    """Return the models of `used` by how a refusal names them, each with its catalogue license, if any."""
    catalogue = packaged().catalogue
    found = [ResolvedModel(ref=ref, identity=ref.ref) for ref in used.models]
    return {f"model {m.ref}": m.model_copy(update={"license": catalogue.license_of(m)}) for m in found}


def _profile_name(profile: ExecutionProfile) -> str:
    """Return the name of the packaged profile that `profile` is but for its network, else `OWN_PROFILE`."""
    if profile.name in packaged_profiles():
        same = ExecutionProfile.load(profile.name).model_copy(update={"network": profile.network})
        if same.identity_digest() == profile.identity_digest():
            return profile.name
    return OWN_PROFILE


def fetch(uses: Iterable[Used], profile: ExecutionProfile) -> Fetched:
    """Download each model and build each env of `uses` that is not on this computer, whatever `profile.network` says.

    A model is its whole repository at the commit, less the files its catalogue entry calls `unused`. One that cannot be
    fetched does not keep the others from it. What is made in the hub's folders gets the group and the group's rights
    of their top folder. What a fetch completed is not asked for again.

    Raises:
        Offline: `HF_HUB_OFFLINE` is set.
        FetchFailed: some could not be fetched; the message names them, and what was fetched stays.
    """
    from huggingface_hub import constants  # noqa: PLC0415 - keeps the Hub client out of import

    if constants.HF_HUB_OFFLINE:
        raise Offline("a fetch needs the Hugging Face Hub, and HF_HUB_OFFLINE is set; unset it for the fetch")
    online = profile.model_copy(update={"network": "online"})
    steps: dict[str, tuple[Callable[[], bool], Callable[[], object]]] = {}
    for used in uses:
        for ref in used.models:
            steps[f"model {ref}"] = functools.partial(_settled, ref), functools.partial(_download, ref, online)
        if used.backend.env.kind != "host":
            steps[used.env] = (
                functools.partial(_built, used, online),
                functools.partial(packaged().open_env, used.backend, online, used.device),
            )
    fetched, present, failed = [], [], []
    for name, (there, get) in steps.items():
        try:
            if there():
                present.append(name)
                continue
            logger.info("fetching %s", name)
            get()
            fetched.append(name)
        except Exception as error:  # noqa: BLE001 - each cause is named, and the others are fetched
            said = without_queries(str(error))
            failed.append(f"- {name}: {type(error).__name__}: {said}")
    if failed:
        done = f"\n{len(fetched)} fetched and {len(present)} already there; run it again for the rest"
        raise FetchFailed("could not be fetched:\n" + "\n".join(failed) + done)
    return Fetched(tuple(fetched), tuple(present))


def _built(used: Used, profile: ExecutionProfile) -> bool:
    return used.backend.env.kind == "host" or packaged().env_built(used.backend, profile, used.device)


def is_there(ref: ModelRef) -> bool:
    """Return whether the model `ref` is on this computer, asking no one.

    A hub model is when the files its record names are there; the record of a started fetch may name none, and then
    all of the Hub's kept list are. With no record, as when a worker downloaded it, it is when the folder of its commit
    holds files, unless one is lost or the Hub's kept list shows that one was cut off.
    A model at a URL is when its file is.

    Raises:
        PermissionError: this user cannot read a file of it.
    """
    if ref.source == "url":
        return _url_file(ref).is_file()
    held, record = _files(_snapshot(ref)), _read_record(ref)
    if record is None:
        return bool(held) and None not in held.values() and not _cut_off(ref)
    if record.state == "started" and not record.files:
        return (listed := _kept_list(ref)) is not None and not _lacking(ref, listed)
    if not set(record.unused) <= set(_unused(ref)):
        return False
    return all(held.get(name) == size for name, size in record.files.items())


def _settled(ref: ModelRef) -> bool:
    """Whether a fetch has nothing to do for `ref`: it is there, by the record or in a folder this user cannot write."""
    if not is_there(ref):
        return False
    return ref.source == "url" or _is_complete(ref) or not os.access(_repository(ref), os.W_OK)


def _is_complete(ref: ModelRef) -> bool:
    record = _read_record(ref)
    return record is not None and record.state == "complete"


def _repository(ref: ModelRef) -> Path:
    from huggingface_hub import constants  # noqa: PLC0415 - as above

    return Path(constants.HF_HUB_CACHE) / f"models--{ref.id.replace('/', '--')}"


def _snapshot(ref: ModelRef) -> Path:
    return _repository(ref) / "snapshots" / ref.ref


def _url_file(ref: ModelRef) -> Path:
    from huggingface_hub import constants  # noqa: PLC0415 - as above

    return kept_at(ref.id, ref.ref, Path(constants.HF_HOME) / KEPT_DIR)


def _unused(ref: ModelRef) -> tuple[str, ...]:
    return packaged().catalogue.unused_files(ref.id, ref.ref)


def _files(folder: Path) -> dict[str, int | None]:
    """Return the size of each file under `folder` by its path in it, None for a link that points nowhere.

    Raises:
        PermissionError: this user cannot read one, or a folder.
    """

    def refuse(error: OSError) -> None:
        if not isinstance(error, FileNotFoundError):
            raise error

    found: dict[str, int | None] = {}
    for here, _, names in os.walk(folder, onerror=refuse):
        for path in (Path(here) / name for name in names):
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = None
            if size is not None and not os.access(path, os.R_OK):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            found[path.relative_to(folder).as_posix()] = size
    return found


def _parts(ref: ModelRef) -> dict[str, str]:
    """Return the names of the files cut off in the repository of `ref`, whatever their commit, by their blob's."""
    blobs = _repository(ref) / "blobs"
    names = os.listdir(blobs) if blobs.is_dir() else []
    found = {name.partition(".")[0]: name for name in names if name.endswith(".incomplete")}
    return {blob: name for blob, name in found.items() if blob not in names}


def _kept_list(ref: ModelRef) -> "dict[str, RepoFile] | None":
    """Return what the Hub's library keeps of the list of the files of `ref`, less those unused; None without one."""
    try:
        from huggingface_hub import get_cached_repo_tree  # noqa: PLC0415 - as above
        from huggingface_hub.errors import CachedRepoTreeNotFoundError  # noqa: PLC0415 - as above
    except ImportError:  # a version that keeps none
        return None
    try:
        return _used_of(ref, get_cached_repo_tree(ref.id, revision=ref.ref))
    except CachedRepoTreeNotFoundError:
        return None


def _used_of(ref: ModelRef, files: "Iterable[RepoFile]") -> "dict[str, RepoFile]":
    """Return `files` of the repository of `ref` by path, less those its catalogue entry calls unused."""
    return {f.path: f for f in files if not any(fnmatch(f.path, pattern) for pattern in _unused(ref))}


def _cut_off(ref: ModelRef) -> bool:
    """Whether a file of `ref` was cut off, by the kept list."""
    parts = _parts(ref)
    listed = (_kept_list(ref) or {}) if parts else {}
    return any((f.lfs.sha256 if f.lfs else f.blob_id) in parts for f in listed.values())


def _doubt(ref: ModelRef) -> str:
    """Return the files that `ref`, which is there, may lack; empty when a fetch completed it."""
    if ref.source == "url" or _is_complete(ref):
        return ""
    listed = _kept_list(ref)
    return _some(_lacking(ref, listed) if listed is not None else [f"the file of {p}" for p in _parts(ref).values()])


def _lacking(ref: ModelRef, listed: "Mapping[str, RepoFile]") -> list[str]:
    """Return the names of the files of `listed` that are not on this computer with the size listed."""
    held = _files(_snapshot(ref))
    return [name for name, file in listed.items() if held.get(name) != file.size]


def _some(names: list[str]) -> str:
    more = [f"{len(names) - _NAMED} more"] if len(names) > _NAMED else []
    return ", ".join([*names[:_NAMED], *more])


def _record_file(ref: ModelRef) -> Path:
    return _repository(ref) / KEPT_DIR / f"{ref.ref}.json"


def _read_record(ref: ModelRef) -> FetchRecord | None:
    """Return the record of a fetch of `ref`, None when there was none; one that cannot be read is of a started one."""
    try:
        return FetchRecord.model_validate_json(_record_file(ref).read_bytes())
    except FileNotFoundError:
        return None
    except ValidationError:
        return FetchRecord(state="started")


def _write_record(ref: ModelRef, record: FetchRecord) -> None:
    target = _record_file(ref)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(target, record.model_dump_json().encode())


def _download(ref: ModelRef, profile: ExecutionProfile) -> None:
    """Download the files of `ref`, trying again as `profile.retry` says after a transient fault."""
    from huggingface_hub import constants  # noqa: PLC0415 - as above

    hub, home = Path(constants.HF_HUB_CACHE), Path(constants.HF_HOME)
    if ref.source == "url":
        kept = home / KEPT_DIR
        with _shared_as(home, [], [kept]):
            retry_on_transient_error(
                lambda: stage_url(ref.id, ref.ref, kept, _download_url, offline=False), profile.retry
            )
        return
    repository = _repository(ref)
    folders = [repository, hub / ".locks" / repository.name, Path(constants.HF_XET_CACHE)]
    with _shared_as(hub if hub.is_dir() else home, [hub, hub / ".locks", hub / "CACHEDIR.TAG"], folders):
        before = _files(_snapshot(ref)) if is_there(ref) else {}
        _write_record(ref, FetchRecord(state="started", files=_sizes(before)))
        retry_on_transient_error(lambda: _download_listed(ref), profile.retry)
        _write_record(ref, FetchRecord(state="complete", unused=_unused(ref), files=_sizes(_files(_snapshot(ref)))))


def _download_url(url: str, target: Path) -> None:
    """Write what `url` serves to `target` with the hub's HTTP client: its trust roots, proxy and download timeout."""
    from huggingface_hub import constants, get_session  # noqa: PLC0415 - as above

    with get_session().stream("GET", url, timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT) as reply:
        reply.raise_for_status()
        write_blocks(reply.iter_bytes(), target)


def _sizes(files: Mapping[str, int | None]) -> dict[str, int]:
    return {name: size for name, size in files.items() if size is not None}


def _download_listed(ref: ModelRef) -> None:
    """Download each file of `ref` that the Hub lists, a file of another size than listed again.

    Raises:
        OSError: the Hub does not give the list or a file, or a file is not as listed after the download.
    """
    from huggingface_hub import HfApi, RepoFile, hf_hub_download, snapshot_download  # noqa: PLC0415 - as above

    listed = _kept_list(ref)
    if listed is None:
        entries = HfApi().list_repo_tree(ref.id, revision=ref.ref, recursive=True)
        listed = _used_of(ref, (entry for entry in entries if isinstance(entry, RepoFile)))
    held = _files(_snapshot(ref))
    for name in _lacking(ref, listed):
        if held.get(name) is not None:
            hf_hub_download(ref.id, name, revision=ref.ref, force_download=True)
    snapshot_download(ref.id, revision=ref.ref, ignore_patterns=list(_unused(ref)))
    if lacking := _lacking(ref, listed):
        raise OSError(f"the Hub lists files that did not arrive whole: {_some(lacking)}")


@contextlib.contextmanager
def _shared_as(top: Path, singles: Iterable[Path], folders: Iterable[Path]) -> Iterator[None]:
    """Give what the block makes at `singles` and at and below `folders` the group and the group's rights of `top`.

    What was there before, or belongs to another user, is left as it is, and so is all when `top` is not a folder or
    gives its group no rights.
    """
    if sys.platform == "win32" or not top.is_dir() or not (shared := top.stat()).st_mode & stat.S_IRWXG:
        yield
        return
    singles, folders = tuple(singles), tuple(folders)

    def entries() -> set[Path]:
        below = {Path(here) / n for f in folders for here, ds, fs in os.walk(f) for n in (*ds, *fs)}
        return below | {p for p in (*singles, *folders) if p.exists()}

    before = entries()
    try:
        yield
    finally:
        for path in entries() - before:
            with contextlib.suppress(FileNotFoundError):
                _share(path, shared)


def _share(path: Path, shared: os.stat_result) -> None:
    """Give `path` the group and the group's rights of `shared`; not a link, another user's, or of a group not ours."""
    assert sys.platform != "win32"
    held = path.lstat()
    if stat.S_ISLNK(held.st_mode) or held.st_uid != os.getuid():
        return
    if held.st_gid != shared.st_gid:
        try:
            os.chown(path, -1, shared.st_gid)
        except PermissionError:
            return
    folder = stat.S_ISDIR(held.st_mode)
    rights = shared.st_mode & (stat.S_IRWXG | stat.S_ISGID if folder else stat.S_IRGRP | stat.S_IWGRP)
    path.chmod(stat.S_IMODE(held.st_mode) | rights)


__all__ = [
    "FetchFailed",
    "NoAccess",
    "FetchRecord",
    "Fetched",
    "NotOnThisComputer",
    "Used",
    "backend_of",
    "command",
    "fetch",
    "is_there",
    "missing",
    "missing_text",
    "models_of",
    "refuse_missing",
    "uses_of",
]
