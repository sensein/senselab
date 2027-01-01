"""The model a worker is started with, when it is a file at a URL pinned by its sha256."""

from typing import Any

from senselab_worker.digest import SHA256_HEX


def url_weights(init: dict[str, Any], backend: str) -> dict[str, Any]:
    """Return the `model` of a worker's `init`: a file at a URL pinned by its sha256, given with its `dtype`.

    Raises:
        ValueError: `init` has another model or none, no `dtype`, or a `stub` too; the message names `backend`.
    """
    model = init.get("model")
    pinned = (
        isinstance(model, dict)
        and model.get("source") == "url"
        and SHA256_HEX.fullmatch(str(model.get("identity")))
        and isinstance(init.get("dtype"), str)
    )
    if init.get("stub") or not isinstance(model, dict) or not pinned:
        raise ValueError(f"{backend} takes `stub`, or a URL pinned by its sha256 with its `dtype`, got {init!r}")
    return model
