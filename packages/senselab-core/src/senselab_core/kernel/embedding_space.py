"""The space of an embedding: the spelling of a centered or reduced one, and what a space is made for."""

import re

from senselab_core.kernel.declare import Registry
from senselab_core.kernel.embedding_purposes import EmbeddingPurpose, gives_embeddings

_CENTRED = "-centred@"
_REDUCED = "-reduced@"
_SPACE = re.compile(r"(?P<model>[^@\s:]+)@[0-9a-f]{40}(?:-(?:centred|reduced)@[0-9a-f]{64})*")
"""A hub model's id and commit, then the digest of each center subtracted or fit applied."""


def centred_space(space: str, centre_digest: str) -> str:
    """Return the space of the embeddings of `space` less the center whose values' digest is `centre_digest`."""
    return f"{space}{_CENTRED}{centre_digest}"


def reduced_space(space: str, fit_digest: str) -> str:
    """Return the space of the vectors reduced from `space` by the fit whose digest is `fit_digest`."""
    return f"{space}{_REDUCED}{fit_digest}"


def embedding_purpose(space: str, registry: Registry) -> EmbeddingPurpose:
    """Return what embeddings of `space` are made for, as the backends declared in `registry` state it.

    The answer is that of the embedding backends that list the space's model, at any revision. Where they differ,
    `tells-people-apart` wins, then `not-known`: a model is made for something `other` only when all of them state it.

    It depends on what is installed: a space whose backend is not declared here, one written by hand and one of weights
    from a path or a URL are `not-known`, which is to be treated as `tells-people-apart`.
    """
    found = _SPACE.fullmatch(space)
    if found is None:
        return "not-known"
    stated = {
        backend.embedding_purpose
        for task in registry.tasks()
        if gives_embeddings(task.outputs)
        for backend in registry.backends(task.name)
        if found["model"] in backend.models
    }
    ranked: tuple[EmbeddingPurpose, ...] = ("tells-people-apart", "not-known", "other")
    return next((purpose for purpose in ranked if purpose in stated), "not-known")
