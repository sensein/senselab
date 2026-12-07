"""The key naming a backend's loaded state: its backend, model identity, device and dtype."""

from senselab_worker.digest import COMMIT_HEX, SHA256_HEX

ModelKey = tuple[str, str, str, str]
"""`(backend, model_identity, device, dtype)`; `model_identity` is a 40-hex commit or a 64-hex weights digest."""


def check_model_key(key: object) -> None:
    """Raise `ValueError` unless `key` is a `ModelKey` whose identity is a commit or weights digest, never a ref."""
    if not (type(key) is tuple and len(key) == 4 and all(type(k) is str and k for k in key)):  # noqa: PLR2004
        raise ValueError(f"a model key is (backend, model_identity, device, dtype) as non-empty strings, got {key!r}")
    identity = key[1]
    if not (COMMIT_HEX.fullmatch(identity) or SHA256_HEX.fullmatch(identity)):
        raise ValueError(f"model identity must be a 40-hex commit or 64-hex weights digest, never a ref: {identity!r}")
