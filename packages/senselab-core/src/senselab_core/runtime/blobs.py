"""Output files a worker wrote: kept in the store under their content, the output video stamped over the kept file.

A request that returns a video names a directory under `<store>/BLOBS/incoming/` for the worker to write into
(`incoming_dir`). `keep` reads each file the worker names, checks it against the stamp the worker gave, moves it to
`<store>/BLOBS/<content>/<content>.mp4` (an existing blob of other bytes is replaced) and returns the wire form of the
`Video` stamped over that file. A file outside the request's directory is never moved. A store entry holds a video as
`video-blob@1.0`: its blob's path under `BLOBS` and the stamp without the stat fields, so an entry is the same wherever
its store is. `resolved` turns it back into the `video@1.0` form over the blob, with the stat fields read from the file.
"""

import functools
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from senselab_worker.faults import ContentFault
from senselab_worker.files import OUTPUT_DIR_KEY

from senselab_core.kernel.declare import TaskSpec, list_item
from senselab_core.kernel.formats import readable
from senselab_core.kernel.media import Video, VideoBlob
from senselab_core.kernel.signals import BlobStamp, FileStamp
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import stamping, storage, video_io

BLOBS = "sidecars/blobs"
"""The directory under a store's root that holds the files its results keep: a sidecar of the store."""
INCOMING = "incoming"
"""The directory of `BLOBS` that holds the requests' output directories until `keep` has moved their files."""
SUFFIX = ".mp4"
_PRIVATE = 0o700
_STAT_FIELDS = ("mtime_ns", "inode", "device")


def video_ports(spec: TaskSpec) -> tuple[str, ...]:
    """Return the output ports of `spec` declared as a `Video` or a list of them, sorted."""
    return tuple(sorted(p for p, t in spec.outputs.items() if t == "Video" or list_item(t) == "Video"))


def incoming_dir(store: Path) -> Path:
    """Return a new directory, private to the caller, for a request's worker to write output files into."""
    path = Path(store) / BLOBS / INCOMING / uuid.uuid4().hex
    path.mkdir(parents=True, mode=_PRIVATE)
    return path


def discard(incoming: Path) -> None:
    """Remove a request's output directory with whatever the worker left in it."""
    shutil.rmtree(incoming, ignore_errors=True)


def keep_ports(spec: TaskSpec, store: Path, incoming: Path, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with the files of its video ports kept in `store` (`keep`); a list port is kept item by item.

    Raises:
        ContentFault: as `keep`.
    """
    ports = video_ports(spec)
    return {
        p: (keep(store, incoming, f) if isinstance(f, list) else keep(store, incoming, [f])[0]) if p in ports else f
        for p, f in outputs.items()
    }


def request_params(spec: TaskSpec, params: Mapping[str, Any], store: Path) -> tuple[dict[str, Any], Path | None]:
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


def keep(store: Path, incoming: Path, forms: Sequence[object]) -> list[Any]:
    """Return `forms` with each `video@1.0` one's file kept in `store` and the form re-stamped over the kept file.

    Raises:
        ContentFault: a file is outside `incoming`, cannot be read, or is not what its form's stamp says.
    """
    return [_kept(Path(store), Path(incoming), f) if _is_video(f) else f for f in forms]


def _kept(store: Path, incoming: Path, form: Mapping[str, Any]) -> dict[str, Any]:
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
    target = store / BLOBS / taken.content / f"{taken.content}{SUFFIX}"
    target.parent.mkdir(parents=True, exist_ok=True, mode=_PRIVATE)
    if target.exists() and video_io.stamp(target).content == taken.content:
        source.unlink()
    else:
        storage.move_into(source, target)
        stamping.remember(target, taken, target.stat().st_ctime_ns)
    return wire_form(Video(source=str(target), stamp=_over(target, taken), anchor=claimed.anchor))


def _over(target: Path, taken: FileStamp) -> FileStamp:
    """Return `taken` with the stat fields of `target`, which is the file it describes after the move."""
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


def _resolved(store: Path, form: Mapping[str, Any]) -> dict[str, Any]:
    held = from_wire_form(form)
    assert isinstance(held, VideoBlob)
    path = store / BLOBS / held.blob
    st = path.stat()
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


def resolved(store: Path, outputs: Mapping[str, object]) -> dict[str, Any]:
    """Return `outputs` with each `video-blob@1.0` form, and each one a list holds, as a `video@1.0` form over its blob.

    Raises:
        OSError: a blob is not in `store`.
    """
    return {p: _each(f, functools.partial(_resolved, Path(store)), _tag(VideoBlob)) for p, f in outputs.items()}
