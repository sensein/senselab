"""Files a worker writes for the host to keep: the request's output directory, and a written video's wire form."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from senselab_worker.digest import identity_digest
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, content_identity

__all__ = [
    "CONTAINER_TAG",
    "OUTPUT_DIR_KEY",
    "VIDEO_FILE_TAG",
    "container_header",
    "output_dir",
    "verify_file",
    "video_identity",
    "video_wire",
]

OUTPUT_DIR_KEY = "_output_dir"
"""The request param naming the directory a backend writes its output files into; reserved, never a task param."""
CONTAINER_TAG = "video-info@1"
"""The identity tag of a container stamp's header, which describes no stream: the digest of an empty description."""
VIDEO_FILE_TAG = "video-file@1"
"""The identity tag of a video file: its content root."""
VIDEO_FORMAT = "video@1.0"


def container_header() -> str:
    """Return the `header` of a container stamp: a stamp of a container's bytes describes no stream."""
    return identity_digest(CONTAINER_TAG, {})


def video_identity(content: str) -> str:
    """Return the identity of a video whose file's content root is `content`."""
    return "content:" + identity_digest(VIDEO_FILE_TAG, {"content": content})


def output_dir(params: Mapping[str, Any]) -> Path:
    """Return the directory the request names for output files.

    Raises:
        ValueError: the request names none, or one that is not an absolute path of a directory.
    """
    named = params.get(OUTPUT_DIR_KEY)
    if not isinstance(named, str) or not os.path.isabs(named) or not os.path.isdir(named):
        raise ValueError(f"the request names no output directory in {OUTPUT_DIR_KEY!r}: {named!r}")
    return Path(named)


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
    """Return the `video@1.0` wire form of the file at `path`, read whole, on the clock `anchor`.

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
    }
