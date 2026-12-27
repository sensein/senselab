"""A file at a URL, kept in a folder under its sha256, for the host and the workers alike."""

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from senselab_worker.digest import file_digest

__all__ = ["download", "kept_at", "stage_url"]


def download(url: str, target: Path) -> None:
    """Write what `url` serves to `target` with the hub's HTTP client: its trust roots, proxy and download timeout."""
    from huggingface_hub import constants, get_session  # noqa: PLC0415 - loads when a file is fetched

    timeout = constants.HF_HUB_DOWNLOAD_TIMEOUT
    with get_session().stream("GET", url, timeout=timeout) as reply, target.open("wb") as file:
        reply.raise_for_status()
        for block in reply.iter_bytes():
            file.write(block)
        file.flush()
        os.fsync(file.fileno())


def kept_at(url: str, sha256: str, cache: Path) -> Path:
    """Return where in `cache` the file of digest `sha256` from `url` is kept."""
    return cache / f"{sha256}{Path(url).suffix}"


def stage_url(url: str, sha256: str, cache: Path, get: Callable[[str, Path], None], offline: bool) -> Path:
    """Return the file of digest `sha256` kept in `cache`, fetched from `url` with `get` unless it is there.

    A file appears in `cache` whole and verified, so processes staging it at once each find a good one.

    Raises:
        FileNotFoundError: the file is not kept and `offline`.
        ValueError: `url` serves another content.
    """
    kept = kept_at(url, sha256, cache)
    if kept.is_file() and file_digest("file@1", kept) == sha256:
        return kept
    if offline:
        raise FileNotFoundError(f"{url} is not staged in {cache.name}/ of the hub cache; load the model once online")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        fetched = Path(scratch) / kept.name
        get(url, fetched)
        found = file_digest("file@1", fetched)
        if found != sha256:
            raise ValueError(f"{url} has sha256 {found}, not the pinned {sha256}")
        os.replace(fetched, kept)
    return kept
