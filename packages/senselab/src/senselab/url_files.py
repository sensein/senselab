"""A worker's file at a URL, kept under its digest in the hub cache, where `senselab fetch` puts it too."""

from pathlib import Path

from senselab_worker.stage import stage_url, write_blocks


def download(url: str, target: Path) -> None:
    """Write what `url` serves to `target` with the hub's HTTP client: its trust roots, proxy and download timeout."""
    from huggingface_hub import constants, get_session  # noqa: PLC0415 - loads when a file is fetched

    with get_session().stream("GET", url, timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT) as reply:
        reply.raise_for_status()
        write_blocks(reply.iter_bytes(), target)


def staged(url: str, sha256: str) -> Path:
    """Return the kept file of digest `sha256` from `url`, fetched unless it is there.

    Raises:
        FileNotFoundError: it is not there and the hub is offline.
        ValueError: `url` serves another content.
    """
    from huggingface_hub import constants  # noqa: PLC0415 - as above

    return stage_url(url, sha256, Path(constants.HF_HOME) / "senselab", download, offline=constants.HF_HUB_OFFLINE)
