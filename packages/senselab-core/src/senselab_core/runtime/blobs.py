"""Output files a worker wrote: kept in the store under their content, the output video stamped over the kept file.

A request that returns a video names a directory in the store's `blobs` sidecar for the worker to write into
(`incoming_dir`). `keep` reads each file the worker names, checks it against the stamp the worker gave, installs it at
`<blobs>/<content>/<content>.mp4` with the store policy's modes (a file of that content already there is kept, one of
other bytes is replaced) and returns the wire form of the `Video` stamped over it. A file outside the request's
directory is never moved.

A store entry holds a video as `video-blob@1.0`: its blob's path and the stamp without the stat fields, so an entry is
the same wherever its store is. `resolved` turns it back into the `video@1.0` form over the blob, and refuses a blob
that is missing or of another size than its stamp's. `listed` names an entry's blobs and `missing` checks them, so
reuse recomputes a job whose blob is gone. `collect` removes what no entry names and stale request directories.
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
from typing import Any, Protocol, TypeGuard

from senselab_worker.faults import ContentFault
from senselab_worker.files import OUTPUT_DIR_KEY

from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.formats import readable
from senselab_core.kernel.media import Video, VideoBlob
from senselab_core.kernel.signals import BlobStamp, FileStamp
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import stamping, video_io

SIDECAR = "blobs"
"""The name of the store sidecar that holds the files its results keep."""
INCOMING = "incoming"
"""The directory of the sidecar that holds the requests' output directories until `keep` has installed their files."""
SUFFIX = ".mp4"
_NAME = re.compile(r"[0-9a-f]{64}\.mp4")
_REQUEST = re.compile(r"[0-9a-f]{32}")
_CONTENT = re.compile(r"[0-9a-f]{64}")
_STAT_FIELDS = ("mtime_ns", "inode", "device")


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
    return {**params, OUTPUT_DIR_KEY: str(incoming)}, incoming


def _tag(kind: type[Video] | type[VideoBlob]) -> str:
    return str(kind.model_fields["format"].default)


def _is_video(form: object) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(form, Mapping) and readable(_tag(Video), form.get("format"))


def keep(store: Store, incoming: Path, forms: Sequence[object]) -> list[Any]:
    """Return `forms` with each `video@1.0` one's file kept in `store` and the form re-stamped over the kept file.

    Raises:
        ContentFault: a file is outside `incoming`, cannot be read, or is not what its form's stamp says.
    """
    return [_kept(store, Path(incoming), f) if _is_video(f) else f for f in forms]


def _kept(store: Store, incoming: Path, form: Mapping[str, Any]) -> dict[str, Any]:
    claimed = from_wire_form(form)
    assert isinstance(claimed, Video)
    source = Path(claimed.source)
    if source.resolve().parent != incoming.resolve():
        raise ContentFault(f"the output file {source} is outside the request's directory {incoming}")
    try:
        taken = video_io.stamp(source)
    except OSError as exc:
        raise ContentFault(f"the output file {source} cannot be read: {exc.strerror or exc}") from exc
    if (taken.size, taken.content) != (claimed.stamp.size, claimed.stamp.content):
        raise ContentFault(f"the stamp of the output file {source} does not describe its bytes")
    target = _install(store, incoming, source.name, taken)
    stamping.remember(target, taken, target.stat().st_ctime_ns)
    return wire_form(Video(source=str(target), stamp=_over(target, taken), anchor=claimed.anchor))


def _install(store: Store, incoming: Path, name: str, taken: FileStamp) -> Path:
    """Link `incoming/name` into the sidecar under its content if nothing is there, and return the blob's path.

    The file gets the policy's mode and is synced first, the directory after, and a name already there is never
    replaced by a file of the same content, so the inode a reader resolved stays. One of other bytes is replaced.
    """
    final, staged = f"{taken.content}{SUFFIX}", f"{uuid.uuid4().hex}.part"
    with (
        store.sidecar(SIDECAR) as blobs,
        blobs.child(INCOMING) as parent,
        parent.child(incoming.name) as source,
        blobs.child(taken.content, create=True, mode=store.policy.side_mode) as holder,
    ):
        source.rename(name, holder, staged)
        holder.set_mode(store.policy.file_mode, staged)
        fd = os.open(Path(holder.path) / staged, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            holder.link(staged, final)
        except FileExistsError:
            if video_io.stamp(Path(holder.path) / final).content != taken.content:
                holder.replace(staged, final)
        else:
            holder.unlink(staged)
            holder.sync()
            return Path(holder.path) / final
        with contextlib.suppress(FileNotFoundError):
            holder.unlink(staged)
        holder.sync()
        return Path(holder.path) / final


def _over(target: Path, taken: FileStamp) -> FileStamp:
    """Return `taken` with the stat fields of `target`, which is the file it describes."""
    st = target.stat()
    return taken.model_copy(update={"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})


def _blob_form(form: Mapping[str, Any]) -> dict[str, Any]:
    video = from_wire_form(form)
    assert isinstance(video, Video)
    stamp = video.stamp
    blob = VideoBlob(
        blob=f"{stamp.content}/{stamp.content}{SUFFIX}",
        stamp=BlobStamp.model_validate(stamp.model_dump(exclude=set(_STAT_FIELDS))),
        anchor=video.anchor,
    )
    return wire_form(blob)


def _blob_path(store: Store, blob: str) -> Path:
    with store.sidecar(SIDECAR) as blobs:
        return Path(blobs.path) / blob


def _resolved(store: Store, form: Mapping[str, Any]) -> dict[str, Any]:
    held = from_wire_form(form)
    assert isinstance(held, VideoBlob)
    path = _blob_path(store, held.blob)
    st = path.stat()
    if st.st_size != held.stamp.size:
        raise FileNotFoundError(f"{path} holds {st.st_size} bytes, its stamp {held.stamp.size}")
    stat = {"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev}
    stamp = FileStamp.model_validate({**held.stamp.model_dump(), **stat})
    return wire_form(Video(source=str(path), stamp=stamp, anchor=held.anchor))


def _each(form: object, convert: Callable[[Mapping[str, Any]], dict[str, Any]], tag: str) -> object:
    if isinstance(form, list):
        return [_each(f, convert, tag) for f in form]
    if isinstance(form, Mapping) and form.get("format") == tag:
        return convert(form)
    return form


def as_entry(outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with each `video@1.0` form, and each one in a list, as the `video-blob@1.0` an entry holds."""
    return {p: _each(f, _blob_form, _tag(Video)) for p, f in outputs.items()}


def resolved(store: Store, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with each `video-blob@1.0` form, and each one a list holds, as a `video@1.0` form over its blob.

    Raises:
        OSError: a blob is not in `store`, or its size is not its stamp's.
    """
    return {p: _each(f, functools.partial(_resolved, store), _tag(VideoBlob)) for p, f in outputs.items()}


def listed(outputs: Mapping[str, object]) -> list[dict[str, Any]]:
    """Return `{blob, size}` of each `video-blob@1.0` form in entry `outputs`, lists included."""
    found: list[dict[str, Any]] = []

    def note(form: Mapping[str, Any]) -> dict[str, Any]:
        held = from_wire_form(form)
        assert isinstance(held, VideoBlob)
        found.append({"blob": held.blob, "size": held.stamp.size})
        return dict(form)

    for form in outputs.values():
        _each(form, note, _tag(VideoBlob))
    return found


def missing(store: Store, blobs: Sequence[Mapping[str, Any]]) -> bool:
    """Whether any of `blobs` (`listed`) is absent from `store`'s sidecar, or of another size."""
    for held in blobs:
        try:
            if _blob_path(store, held["blob"]).stat().st_size != held["size"]:
                return True
        except OSError:
            return True
    return False


def collect(store: Store, referenced: set[str]) -> list[str]:
    """Remove the blobs `referenced` does not name and the request directories, both older than the staging age.

    A blob younger than that may belong to an entry not yet committed, so it stays.

    Returns the names removed.
    """
    removed: list[str] = []
    cutoff = time.time() - store.policy.ages.staging
    with store.sidecar(SIDECAR) as blobs:
        with blobs.child(INCOMING, create=True, mode=store.policy.side_mode) as incoming:
            for name in sorted(incoming.names()):
                if _REQUEST.fullmatch(name) and incoming.lstat(name).st_mtime < cutoff:
                    incoming.remove_tree(name)
                    removed.append(f"{INCOMING}/{name}")
        for content in sorted(blobs.names()):
            if _CONTENT.fullmatch(content) and content not in referenced and blobs.lstat(content).st_mtime < cutoff:
                blobs.remove_tree(content)
                removed.append(content)
    return removed


def referenced_by(store_path: Path) -> set[str]:
    """Return the content of every blob a `context.json` under the store at `store_path` names (`listed`)."""
    found: set[str] = set()
    for path in Path(store_path).rglob("context.json"):
        try:
            section = json.loads(path.read_text())["context"].get("senselab", {})
        except (OSError, ValueError, KeyError, AttributeError):
            continue
        found |= {b["blob"].partition("/")[0] for b in section.get("blobs", ())}
    return found
