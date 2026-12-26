"""The senselab-examples dataset on the Hugging Face Hub, pinned to one commit, for the docs examples."""

import re
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "sensein/senselab-examples"
REVISION = "427e01a65937e8b0996a038afb9178a8ea3b8332"
"""The commit SHA of `REPO` every example reads."""


def fetch(path: str) -> Path:
    """Return a local copy of the dataset file `path` at `REVISION`.

    Raises:
        RuntimeError: `REVISION` is not a full commit SHA.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", REVISION):
        raise RuntimeError(f"set REVISION in {__file__} to the 40-character commit SHA of {REPO}")
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION))
