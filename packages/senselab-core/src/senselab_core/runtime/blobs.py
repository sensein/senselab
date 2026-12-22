"""Output files a worker wrote: kept in the store under their content, the output video stamped over the kept file.

A request that returns a video names a directory in the store's `blobs` sidecar for the worker to write into
(`incoming_dir`). `keep` reads each file the worker names, checks it against the stamp the worker gave, installs it at
`<blobs>/<content>/<content>.mp4` with the store policy's modes (a file of that content already there is kept, one of
other bytes is replaced) and returns the wire form of the `Video` stamped over it. A file outside the request's
directory is never moved.

A store entry holds a video of a kept file, or a clip of one, as `video-blob@3.0`: its blob's path and the stamp
without the stat fields, so an entry is the same wherever its store is; a clip of any other file is held as its
`video@3.0` form without its stat fields. `resolved` turns a blob back into the `video@3.0` form over it, refusing a
blob that is missing or of another size than its stamp's, and gives another file's form its stamp now, the file read
again unless this process already checked it and refused when its bytes differ (`_current`); it records each clip it
returns (`clips.record_clips`). `listed` names the files an entry holds and `missing` checks them, so reuse recomputes a
job whose file is gone or changed. `collect` removes the blobs no entry names and stale request directories.
"""

import contextlib
import functools
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Protocol, TypeGuard

from pydantic import Field
from senselab_worker.faults import ContentFault, InfrastructureFault
from senselab_worker.files import OUTPUT_DIR_KEY, TOUCH_KEY

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.formats import readable
from senselab_core.kernel.media import Video, VideoBlob
from senselab_core.kernel.signals import BlobStamp, FileStamp, StaleSource
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import clips, stamping, storage, video_io

SIDECAR = "blobs"
"""The name of the store sidecar that holds the files its results keep."""
CLAIM = "gc-"
"""The prefix of the name a collector gives a directory it is about to remove."""
INCOMING = "incoming"
"""The directory of the sidecar that holds the requests' output directories until `keep` has installed their files."""
TOUCH_FRACTION = (
    4  # invariant: a live writer touches its directory at least four times in the staging age, as the store's own
)
SUFFIX = ".mp4"
_NAME = re.compile(r"[0-9a-f]{64}\.mp4")
_REQUEST = re.compile(r"[0-9a-f]{32}")
_CONTENT = re.compile(r"[0-9a-f]{64}")
_CLAIM = re.compile(r"gc-(\d+)-[0-9a-f]{32}")
_STAT_FIELDS = ("mtime_ns", "inode", "device")
KEEP_FORMAT = "blobs@1.0"
"""The format tag of `data/blobs.yaml`."""

Stamp = Callable[[Path], FileStamp]
"""Reads every byte of a file and returns its stamp; raises `StaleSource` if the file changed while it was read."""


class KeepPolicy(Frozen):
    """How `keep` reads a blob already kept under its content."""

    stale_reads_max: Annotated[int, Field(strict=True, gt=0)]

    @classmethod
    @functools.cache
    def load_default(cls) -> "KeepPolicy":
        """Return the policy in `data/blobs.yaml`.

        Raises:
            ValueError: the file lacks the format or does not validate.
        """
        return cls.model_validate(storage.load_policy_values("senselab_core.runtime", "blobs.yaml", KEEP_FORMAT))


class BlobUnsettled(InfrastructureFault):
    """A kept blob changed under each of `stale_reads_max` reads: something other than the writers is changing it."""


class Store(Protocol):
    """What the blobs need of a store: its root, its policy's modes and ages, and a sidecar directory."""

    path: Any
    policy: Any

    def sidecar(self, name: str) -> Any:  # noqa: ANN401 - the store's open directory
        """Return the open sidecar directory `name`, made if it is missing."""
        ...


def video_ports(spec: TaskSpec) -> tuple[str, ...]:
    """Return the output ports of `spec` declared as a `Video` or a list of them, sorted."""
    return tuple(sorted(p for p, t in spec.outputs.items() if t == "Video" or list_item(t) == "Video"))


def incoming_dir(store: Store) -> Path:
    """Return a new directory for a request's worker to write output files into, under the store's sidecar."""
    with store.sidecar(SIDECAR) as blobs, blobs.child(INCOMING, create=True, mode=store.policy.side_mode) as incoming:
        name = uuid.uuid4().hex
        incoming.mkdir(name, mode=store.policy.side_mode)
        return Path(incoming.path) / name


def discard(store: Store, incoming: Path) -> None:
    """Remove a request's output directory with whatever the worker left in it."""
    with store.sidecar(SIDECAR) as blobs, blobs.child(INCOMING, create=True, mode=store.policy.side_mode) as parent:
        parent.remove_tree(incoming.name)


def keep_ports(spec: TaskSpec, store: Store, incoming: Path, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with the files of its video ports kept in `store` (`keep`); a list port is kept item by item.

    Raises:
        ContentFault: as `keep`.
        BlobUnsettled: as `keep`.
    """
    ports = video_ports(spec)
    return {
        p: (keep(store, incoming, f) if isinstance(f, list) else keep(store, incoming, [f])[0]) if p in ports else f
        for p, f in outputs.items()
    }


def request_params(spec: TaskSpec, params: Mapping[str, Any], store: Store) -> tuple[dict[str, Any], Path | None]:
    """Return a request's params with the output directory a task with video ports needs, and that directory.

    A task with no video port gets `params` as they are and None.
    """
    if not video_ports(spec):
        return dict(params), None
    incoming = incoming_dir(store)
    return {**params, OUTPUT_DIR_KEY: str(incoming), TOUCH_KEY: store.policy.ages.staging / TOUCH_FRACTION}, incoming


def _tag(kind: type[Video] | type[VideoBlob]) -> str:
    return str(kind.model_fields["format"].default)


def _is_video(form: object) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(form, Mapping) and readable(_tag(Video), form.get("format"))


def keep(store: Store, incoming: Path, forms: Sequence[object], *, stamp: Stamp = video_io.stamp) -> list[Any]:
    """Return `forms` with each `video@3.0` one's file kept in `store` and the form re-stamped over the kept file.

    `stamp` reads the worker's file and a blob of its content already kept.

    Raises:
        ContentFault: a file is outside `incoming`, cannot be read, or is not what its form's stamp says.
        BlobUnsettled: a blob of its content already kept changed under `KeepPolicy.stale_reads_max` reads.
    """
    return [_kept(store, Path(incoming), f, stamp) if _is_video(f) else f for f in forms]


def _kept(store: Store, incoming: Path, form: Mapping[str, Any], stamp: Stamp) -> dict[str, Any]:
    claimed = from_wire_form(form)
    assert isinstance(claimed, Video)
    source = Path(claimed.source)
    if source.resolve().parent != incoming.resolve():
        raise ContentFault(f"the output file {source} is outside the request's directory {incoming}")
    try:
        taken = stamp(source)
    except OSError as exc:
        raise ContentFault(f"the output file {source} cannot be read: {exc.strerror or exc}") from exc
    if (taken.size, taken.content) != (claimed.stamp.size, claimed.stamp.content):
        raise ContentFault(f"the stamp of the output file {source} does not describe its bytes")
    target = _install(store, incoming, source.name, taken, stamp)
    try:
        stamping.remember(target, taken, target.stat().st_ctime_ns)
        return wire_form(Video(source=str(target), stamp=_over(target, taken), anchor=claimed.anchor))
    except FileNotFoundError as exc:
        raise ContentFault(f"the kept file {target} is gone: {exc.strerror or exc}") from exc


def _install(store: Store, incoming: Path, name: str, taken: FileStamp, stamp: Stamp) -> Path:
    """Move `incoming/name` into the sidecar under its content if nothing is there, and return the blob's path.

    The file gets the policy's mode and is synced first, the directory after, and a name already there is never
    replaced by a file of the same content, so the inode a reader resolved stays. One of other bytes is replaced.
    The content's directory is touched, and checked to be the one named, before the file moves into it, and checked
    again after the link: a collector that claimed it meanwhile puts it back when it sees it young, and a writer that
    finds it claimed carries the file to a new directory. A retry opens a directory it has just touched, which a
    collector does not claim while it is young, so the loop ends.

    Raises:
        ContentFault: the file is gone from where the request wrote it.
        BlobUnsettled: as `_move_in`.
    """
    final = f"{taken.content}{SUFFIX}"
    with (
        store.sidecar(SIDECAR) as blobs,
        blobs.child(INCOMING) as parent,
        parent.child(incoming.name) as request,
    ):
        origin, where = request, name
        try:
            while True:
                try:
                    with blobs.child(taken.content, create=True, mode=store.policy.side_mode) as holder:
                        if not storage.touch_directory(Path(holder.path), holder.fstat()):
                            continue
                        kept = _move_in(origin, where, holder, final, taken, store.policy.file_mode, stamp)
                        if _names(blobs, taken.content, holder):
                            return Path(holder.path) / final
                        if origin is not request:
                            origin.close()
                        origin, where = holder.dup(), kept
                except FileNotFoundError as exc:
                    if not _present(origin, where):
                        raise ContentFault(f"the output file {incoming / name} is gone: {exc.strerror or exc}") from exc
        finally:
            if origin is not request:
                origin.close()


def _present(parent: Any, name: str) -> bool:  # noqa: ANN401 - an open StorageDir
    """Whether `name` is in `parent`."""
    try:
        parent.lstat(name)
    except FileNotFoundError:
        return False
    return True


def _names(blobs: Any, content: str, holder: Any) -> bool:  # noqa: ANN401 - open StorageDirs
    """Whether the name `content` in `blobs` is `holder`'s directory."""
    try:
        return bool(blobs.lstat(content).st_ino == holder.fstat().st_ino)
    except FileNotFoundError:
        return False


def _move_in(origin: Any, where: str, holder: Any, final: str, taken: FileStamp, mode: int, stamp: Stamp) -> str:  # noqa: ANN401, PLR0913
    """Move `origin/where` into `holder`, link it as `final` if nothing is there, else keep that or replace it.

    Returns the name the file has in `holder` afterwards: `final`, or its staged name when `holder` is no longer
    reachable by path to compare what is there.

    Raises:
        BlobUnsettled: `final` changed under each of `KeepPolicy.stale_reads_max` reads.
    """
    staged = f"{uuid.uuid4().hex}.part"
    origin.rename(where, holder, staged)
    holder.set_mode(mode, staged)
    with holder.open_read(staged) as staged_file:
        os.fsync(staged_file.fileno())
    try:
        holder.link(staged, final)
    except FileExistsError:
        same = _same(Path(holder.path) / final, taken, stamp)
        if same is None:
            return staged
        if not same:
            holder.replace(staged, final)
        else:
            with contextlib.suppress(FileNotFoundError):
                holder.unlink(staged)
    else:
        holder.unlink(staged)
    holder.sync()
    return final


def _same(path: Path, taken: FileStamp, stamp: Stamp) -> bool | None:
    """Whether the file at `path` holds `taken`'s content, read until a read sees it unchanged; None if it is gone.

    Raises:
        BlobUnsettled: it changed under each of `KeepPolicy.stale_reads_max` reads.
    """
    for _ in range(KeepPolicy.load_default().stale_reads_max):
        try:
            return stamp(path).content == taken.content
        except StaleSource:
            continue
        except FileNotFoundError:
            return None
    raise BlobUnsettled(f"the kept file {path} changed under each read: a process other than a writer is changing it")


def _over(target: Path, taken: FileStamp) -> FileStamp:
    """Return `taken` with the stat fields of `target`, which is the file it describes."""
    st = target.stat()
    return taken.model_copy(update={"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})


def _blob_name(content: str) -> str:
    return f"{content}/{content}{SUFFIX}"


def _blob_form(store: Store, form: Mapping[str, Any]) -> dict[str, Any]:
    """Return the entry form of a video: a `VideoBlob` if its file is the store's blob of its content, else itself."""
    video = from_wire_form(form)
    assert isinstance(video, Video)
    stamp = video.stamp
    if Path(video.source) != _blob_path(store, _blob_name(stamp.content)):
        return wire_form(video.model_copy(update={"stamp": stamp.model_copy(update=dict.fromkeys(_STAT_FIELDS, 0))}))
    blob = VideoBlob(
        blob=_blob_name(stamp.content),
        stamp=BlobStamp.model_validate(stamp.model_dump(exclude=set(_STAT_FIELDS))),
        anchor=video.anchor,
        span=video.span,
        frames_root=video.frames_root,
    )
    return wire_form(blob)


def _blob_path(store: Store, blob: str) -> Path:
    with store.sidecar(SIDECAR) as blobs:
        return Path(blobs.path) / blob


def _restamped(path: Path, held: BlobStamp | FileStamp) -> FileStamp:
    """Return `held` with the stat fields of the file at `path` now.

    Raises:
        OSError: the file is gone, or is another size than `held`.
    """
    st = path.stat()
    if st.st_size != held.size:
        raise FileNotFoundError(f"{path} holds {st.st_size} bytes, its stamp {held.size}")
    stat = {"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev}
    return FileStamp.model_validate({**held.model_dump(), **stat})


def _current(path: Path, held: FileStamp) -> FileStamp:
    """Return the stamp of the file at `path` if it holds `held`'s bytes, with the file's stat fields now.

    The file is read again unless this process read or checked those bytes at those stat fields (`stamping`).

    Raises:
        OSError: the file is gone, or holds other bytes than `held`.
    """
    st = path.stat()
    now = held.model_copy(update={"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})
    try:
        if st.st_size == held.size and stamping.checked_by_stat(now, path):
            return now
    except StaleSource:
        pass
    try:
        taken = video_io.stamp(path, chunk_size=held.chunk_size)
    except StaleSource as exc:
        raise FileNotFoundError(f"{path} changed while it was read") from exc
    if (taken.size, taken.content) != (held.size, held.content):
        raise FileNotFoundError(f"{path} holds other bytes than its stamp")
    return taken


def _resolved(store: Store, form: Mapping[str, Any]) -> dict[str, Any]:
    held = from_wire_form(form)
    if isinstance(held, Video):
        return wire_form(held.model_copy(update={"stamp": _current(Path(held.source), held.stamp)}))
    assert isinstance(held, VideoBlob)
    path = _blob_path(store, held.blob)
    stamp = _restamped(path, held.stamp)
    return wire_form(
        Video(source=str(path), stamp=stamp, anchor=held.anchor, span=held.span, frames_root=held.frames_root)
    )


def _each(form: object, convert: Callable[[Mapping[str, Any]], dict[str, Any]], tags: Sequence[str]) -> object:
    if isinstance(form, list):
        return [_each(f, convert, tags) for f in form]
    if isinstance(form, Mapping) and form.get("format") in tags:
        return convert(form)
    return form


def as_entry(store: Store, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with each `video@3.0` form of a blob of `store`, in a list or not, as a `video-blob@3.0`."""
    return {p: _each(f, functools.partial(_blob_form, store), [_tag(Video)]) for p, f in outputs.items()}


def resolved(store: Store, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return entry `outputs` with each video, in a list or not, as a `video@3.0` form with its file's stat fields now.

    A `video-blob@3.0` is resolved over its blob in `store`. Each clip returned is recorded (`clips.record_clips`).

    Raises:
        OSError: a file is gone, or its size is not its stamp's.
    """
    tags = [_tag(Video), _tag(VideoBlob)]
    found = {p: _each(f, functools.partial(_resolved, store), tags) for p, f in outputs.items()}
    clips.record_clips(found)
    return found


def listed(outputs: Mapping[str, object]) -> list[dict[str, Any]]:
    """Return the file of each video in entry `outputs`, lists included: `{blob, size}` or else `{source, stamp}`."""
    found: list[dict[str, Any]] = []

    def note(form: Mapping[str, Any]) -> dict[str, Any]:
        held = from_wire_form(form)
        if isinstance(held, VideoBlob):
            found.append({"blob": held.blob, "size": held.stamp.size})
        elif isinstance(held, Video):
            found.append({"source": held.source, "stamp": held.stamp.model_dump(mode="json")})
        return dict(form)

    for form in outputs.values():
        _each(form, note, [_tag(Video), _tag(VideoBlob)])
    return found


def missing(store: Store, files: Sequence[Mapping[str, Any]]) -> bool:
    """Whether any of `files` (`listed`) is gone: a blob absent from `store` or resized, a source of other bytes."""
    for held in files:
        try:
            if "source" in held:
                _current(Path(held["source"]), FileStamp.model_validate(held["stamp"]))
            elif _blob_path(store, held["blob"]).stat().st_size != held["size"]:
                return True
        except OSError:
            return True
    return False


def _claimed(parent: Any, name: str) -> str | None:  # noqa: ANN401 - an open StorageDir
    """Rename `name` in `parent` to a name of its own, carrying the time, so no writer reaches it by `name`.

    Returns None if it is already gone.
    """
    claim = f"{CLAIM}{int(time.time())}-{uuid.uuid4().hex}"
    try:
        parent.rename(name, parent, claim)
    except FileNotFoundError:
        return None
    return claim


def _claim_time(name: str) -> float | None:
    """Return the time a claim's name carries, or None for a name that is no claim's."""
    found = _CLAIM.fullmatch(name)
    return float(found.group(1)) if found else None


def _released(parent: Any, name: str, claim: str, *, remove: bool) -> bool:  # noqa: ANN401 - an open StorageDir
    """Remove the claimed `claim` if `remove`, else put it back as `name`; say whether this collector removed it.

    A claim that is gone is another collector's. The put-back never replaces a directory: where a writer has made
    `name` anew meanwhile, the claim's file is moved into it if it has none, and the claim is removed.
    """
    try:
        if not remove:
            try:
                storage.rename_no_replace(Path(parent.path), claim, name)
                return False
            except FileExistsError:
                _merged(parent, claim, name)
                parent.remove_tree(claim)
                return False
        parent.remove_tree(claim)
    except FileNotFoundError:
        return False
    return True


def _merged(parent: Any, claim: str, name: str) -> None:  # noqa: ANN401 - an open StorageDir
    """Move each blob file of the claimed directory into `name` in `parent` that does not hold it."""
    with parent.child(claim) as old, parent.child(name) as new:
        for file in old.names():
            if _NAME.fullmatch(file) and not _present(new, file):
                old.rename(file, new, file)


def _old(parent: Any, name: str, cutoff: float) -> bool:  # noqa: ANN401 - an open StorageDir
    """Whether `name` in `parent` was last changed before `cutoff`; a name that is gone is not."""
    try:
        return bool(parent.lstat(name).st_mtime < cutoff)
    except FileNotFoundError:
        return False


def collect(store: Store, referenced: Callable[[], set[str]]) -> list[str]:
    """Remove the blobs `referenced()` does not name and the request directories, both older than the staging age.

    A blob younger than that may belong to an entry not yet committed, and a request directory is touched by its
    worker while it runs, so each stays while young. Each candidate is claimed by a rename to a name that carries the
    time, so no writer reaches it; the references are then read once more, after all the claims, and its age again. A
    claim whose directory was touched meanwhile, or is named now, is put back. A claim older than the staging age by
    its name, which a collector that died left, is removed.

    Returns the names removed.

    Raises:
        OSError: the first claim that could not be released, after every other claim was.
    """
    removed: list[str] = []
    cutoff = time.time() - store.policy.ages.staging
    with store.sidecar(SIDECAR) as blobs, blobs.child(INCOMING, create=True, mode=store.policy.side_mode) as incoming:
        named = referenced()
        requests = [
            (name, claim)
            for name in sorted(n for n in incoming.names() if _REQUEST.fullmatch(n) and _old(incoming, n, cutoff))
            if (claim := _claimed(incoming, name))
        ]
        contents = [
            (name, claim)
            for name in sorted(blobs.names())
            if _CONTENT.fullmatch(name) and name not in named and _old(blobs, name, cutoff)
            if (claim := _claimed(blobs, name))
        ]
        named = referenced() if requests or contents else named
        claims = [(incoming, n, c, True, f"{INCOMING}/{n}") for n, c in requests]
        claims += [(blobs, n, c, n not in named, n) for n, c in contents]
        failed: list[OSError] = []
        for parent, name, claim, unnamed, label in claims:
            try:
                if _released(parent, name, claim, remove=unnamed and _old(parent, claim, cutoff)):
                    removed.append(label)
            except OSError as exc:
                failed.append(exc)
        for name in blobs.names():
            if (made := _claim_time(name)) is not None and made < cutoff:
                with contextlib.suppress(FileNotFoundError):
                    blobs.remove_tree(name)
        if failed:
            raise failed[0]
    return removed


def referenced_by(store_path: Path) -> set[str]:
    """Return the content of every blob a `context.json` under the store at `store_path` names (`listed`)."""
    found: set[str] = set()
    for path in Path(store_path).rglob("context.json"):
        try:
            section = json.loads(path.read_text())["context"].get("senselab", {})
        except (OSError, ValueError, KeyError, AttributeError):
            continue
        found |= {b["blob"].partition("/")[0] for b in section.get("blobs", ()) if "blob" in b}
    return found
