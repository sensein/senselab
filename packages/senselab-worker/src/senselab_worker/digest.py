"""The digest API: every digest names a registered tag and states what it hashes (ADR-006).

`identity_digest(tag, value)` digests a canonical JSON value under an identity tag; `file_digest(tag, file)` digests
a file on disk and `npy_digest(tag, array)` an array's canonical `.npy`. No public function digests caller bytes.
"""

import io
import os
import re
from typing import BinaryIO

import numpy

from senselab_worker.canonical import Convert, canonical_npy_blocks, jcs_dumps

__all__ = [
    "BLOB_TAGS",
    "COMMIT_HEX",
    "FILE_TAGS",
    "IDENTITY_TAGS",
    "NPY_TAGS",
    "SHA256_HEX",
    "file_digest",
    "identity_digest",
    "npy_digest",
]

IDENTITY_TAGS: frozenset[str] = frozenset(
    {
        "senselab_call@1",
        "senselab_content@1",
        "senselab_scope@1",
        "senselab_env@1",
        "senselab_worker@1",
        "output@3",
        "context@5",
        "lineage@1",
        "content-root@2",
        "audio@4",
        "audio-file@1",
        "video-file@1",
        "video-frames@7",
        "video-info@1",
        "weights@3",
        "value@2",
        "provenance-id@4",
        "data-manifest@3",
        "worker-runtime@1",
        "core-runtime@1",
        "fake-output@1",
        "contract-probe@1",
        "prov-activity@1",
        "prov-node@1",
        "prov-job@1",
        "wheel-set@1",
        "conda-set@1",
        "env-lock@1",
        "env-overlay@1",
        "launch-env@1",
        "vllm-config@1",
        "source@2",
        "graph@2",
        "input-manifest@1",
        "logical-plan@1",
        "port-gather@1",
        "identity-slice@1",
        "identity-policy@2",
        "profile-slice@1",
        "run-licenses@1",
        "label@1",
        "measure-unit@1",
        "hardware-class@1",
        "host@1",
        "hardware-declared@1",
        "local-weights-state@1",
    }
)
"""The registered tags of `identity_digest`; no tag is a prefix of another."""

FILE_TAGS: frozenset[str] = frozenset({"file@1"})
"""The registered tags of `file_digest`: the bytes of a file, as its published sha256 records them."""
NPY_TAGS: frozenset[str] = frozenset({"npy@1"})
"""The registered tags of `npy_digest`: an array's canonical `.npy` bytes."""
BLOB_TAGS: frozenset[str] = FILE_TAGS | NPY_TAGS
"""Every tag whose digest is the plain sha256 of content."""

SHA256_HEX = re.compile(r"[0-9a-f]{64}")
"""A sha256 digest as every digest function returns it, 64 lowercase hex; match it with `fullmatch`."""
COMMIT_HEX = re.compile(r"[0-9a-f]{40}")
"""A git commit id, 40 lowercase hex; match it with `fullmatch`."""

_CHUNK_SIZE = 2**20
_FILE_STREAMS = (io.BufferedReader, io.BufferedRandom, io.FileIO)


def identity_digest(tag: str, value: object) -> str:
    """Return the sha256 hex of `tag` in ASCII, a zero byte and the JCS of `value`.

    Raises:
        ValueError: if `tag` is not in `IDENTITY_TAGS`, or `jcs_dumps` refuses `value`.
        TypeError: if `jcs_dumps` refuses `value`.
    """
    import hashlib  # noqa: PLC0415 - binds hashlib in no namespace another module could import it from

    if tag not in IDENTITY_TAGS:
        raise ValueError(f"unregistered identity tag {tag!r}; registered: {sorted(IDENTITY_TAGS)}")
    return hashlib.sha256(tag.encode("ascii") + b"\x00" + jcs_dumps(value)).hexdigest()


def file_digest(tag: str, source: str | os.PathLike[str] | BinaryIO) -> str:
    """Return the lowercase sha256 hex of a file: the file at a path, or a binary file object opened on disk.

    The file is read in chunks from its current position to its end. The tag is checked and not hashed.

    Raises:
        ValueError: if `tag` is not in `FILE_TAGS`.
        TypeError: if `source` is neither a path nor a binary file opened on disk (in-memory streams are refused).
        OSError: if the file cannot be read.
    """
    import hashlib  # noqa: PLC0415 - binds hashlib in no namespace another module could import it from

    if tag not in FILE_TAGS:
        raise ValueError(f"unregistered file tag {tag!r}; registered: {sorted(FILE_TAGS)}")
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as f:
            return file_digest(tag, f)
    if not isinstance(source, _FILE_STREAMS):
        raise TypeError(f"file_digest takes a path or a binary file opened on disk, not {type(source).__name__}")
    digest = hashlib.sha256()
    while chunk := source.read(_CHUNK_SIZE):
        digest.update(chunk)
    return digest.hexdigest()


def npy_digest(tag: str, array: numpy.ndarray, convert: Convert | None = None) -> str:
    """Return the lowercase sha256 hex of `canonical_npy_bytes(array)`; the tag is checked and not hashed.

    With `convert`, it is that of the array `convert` makes of `array`, a block at a time (`canonical_npy_blocks`).

    Raises:
        ValueError: if `tag` is not in `NPY_TAGS`, or the array has no canonical form.
        TypeError: if `array` is not a numpy array.
    """
    import hashlib  # noqa: PLC0415 - binds hashlib in no namespace another module could import it from

    if tag not in NPY_TAGS:
        raise ValueError(f"unregistered npy tag {tag!r}; registered: {sorted(NPY_TAGS)}")
    if not isinstance(array, numpy.ndarray):
        raise TypeError(f"npy_digest takes a numpy array, not {type(array).__name__}")
    digest = hashlib.sha256()
    for piece in canonical_npy_blocks(array, convert):
        digest.update(piece)
    return digest.hexdigest()
