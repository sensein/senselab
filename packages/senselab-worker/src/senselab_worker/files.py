"""Files a worker writes for the host to keep: the request's output directory, and a written video's wire form."""

import contextlib
import os
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from senselab_worker.digest import identity_digest
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, content_identity

__all__ = [
    "CONTAINER_TAG",
    "OUTPUT_DIR_KEY",
    "TOUCH_KEY",
    "VIDEO_FILE_TAG",
    "VIDEO_FRAMES_TAG",
    "clip_wire",
    "container_header",
    "keep_fresh",
    "output_dir",
    "verify_file",
    "video_frames_identity",
    "video_identity",
    "video_wire",
]

OUTPUT_DIR_KEY = "_output_dir"
"""The request param naming the directory a backend writes its output files into; reserved, never a task param."""
TOUCH_KEY = "_output_touch_s"
"""The request param giving the seconds between touches of the output directory while the worker runs; reserved. Absent
when the host collects nothing."""
CONTAINER_TAG = "video-info@1"
"""The identity tag of a container stamp's header, which describes no stream: the digest of an empty description."""
VIDEO_FILE_TAG = "video-file@1"
"""The identity tag of a video file: its content root."""
VIDEO_FRAMES_TAG = "video-frames@4"
"""The identity tag of a clip: the content root of its frames and audio packets (`senselab.multimodal.frames`)."""
VIDEO_FORMAT = "video@3.0"


def container_header() -> str:
    """Return the `header` of a container stamp: a stamp of a container's bytes describes no stream."""
    return identity_digest(CONTAINER_TAG, {})


def video_identity(content: str) -> str:
    """Return the identity of a video whose file's content root is `content`."""
    return "content:" + identity_digest(VIDEO_FILE_TAG, {"content": content})


def video_frames_identity(root: str) -> str:
    """Return the identity of a clip whose frames and audio packets have the content root `root`."""
    return "content:" + identity_digest(VIDEO_FRAMES_TAG, {"frames": root})


def output_dir(params: Mapping[str, Any]) -> Path:
    """Return the directory the request names for output files.

    Raises:
        ValueError: the request names none, or one that is not an absolute path of a directory.
    """
    named = params.get(OUTPUT_DIR_KEY)
    if not isinstance(named, str) or not os.path.isabs(named) or not os.path.isdir(named):
        raise ValueError(f"the request names no output directory in {OUTPUT_DIR_KEY!r}: {named!r}")
    return Path(named)


@contextlib.contextmanager
def keep_fresh(params: Mapping[str, Any]) -> Iterator[None]:
    """Touch the request's output directory every `TOUCH_KEY` seconds while the body runs, so its age is its idleness.

    Does nothing when the request has no `TOUCH_KEY`.
    """
    every = params.get(TOUCH_KEY)
    if not isinstance(every, int | float) or isinstance(every, bool) or every <= 0:
        yield
        return
    path, stop = output_dir(params), threading.Event()

    def touch() -> None:
        while not stop.wait(float(every)):
            with contextlib.suppress(OSError):
                os.utime(path)

    thread = threading.Thread(target=touch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def verify_file(path: str, stamp: Mapping[str, Any]) -> None:
    """Check that the file at `path` is the one `stamp` describes, reading it whole.

    Raises:
        ContentFault: the file cannot be read, or its size, mtime, inode or content differ from the stamp.
    """
    try:
        with open(path, "rb") as file:
            st = os.fstat(file.fileno())
            found = content_identity(file, chunk_size=stamp["chunk_size"])
    except OSError as exc:
        raise ContentFault(f"{path} cannot be read: {exc.strerror or exc}") from exc
    if (st.st_size, st.st_mtime_ns, st.st_ino) != (stamp["size"], stamp["mtime_ns"], stamp["inode"]) or found[
        "root"
    ] != stamp["content"]:
        raise ContentFault(f"{path} changed since it was opened")


def video_wire(path: Path, anchor: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `video@3.0` wire form of the whole file at `path`, read whole, on the clock `anchor`.

    The stat fields are zero: the host stamps the file it keeps, and the form is then the same for the same bytes.
    """
    with open(path, "rb") as file:
        size = os.fstat(file.fileno()).st_size
        found = content_identity(file, chunk_size=DEFAULT_CHUNK_SIZE)
    return {
        "format": VIDEO_FORMAT,
        "source": str(path),
        "stamp": {
            "size": size,
            "mtime_ns": 0,
            "inode": 0,
            "device": 0,
            "header": container_header(),
            "chunk_size": found["chunk_size"],
            "chunks": found["chunks"],
            "content": found["root"],
        },
        "identity": video_identity(found["root"]),
        "anchor": dict(anchor),
        "span": None,
        "frames_root": None,
    }


def clip_wire(
    video: Mapping[str, Any], span: tuple[int, int], frames_root: str, absolute_start_ns: int | None
) -> dict[str, Any]:
    """Return the `video@3.0` wire form of the clip of `video`'s source over `span`, of content root `frames_root`.

    The clip is on its own clock, its identity, whose zero is at `absolute_start_ns` when that is known. The stat
    fields are zero, as `video_wire`'s: the host reads them from the file.
    """
    identity = video_frames_identity(frames_root)
    return {
        "format": VIDEO_FORMAT,
        "source": video["source"],
        "stamp": {**video["stamp"], "mtime_ns": 0, "inode": 0, "device": 0},
        "identity": identity,
        "anchor": {"clock_id": identity, "absolute_start_ns": absolute_start_ns},
        "span": {"start_ns": int(span[0]), "end_ns": int(span[1])},
        "frames_root": frames_root,
    }
