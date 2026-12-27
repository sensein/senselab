"""What a backend states the embeddings of its `models` are made for, and the rule for stating it.

`embedding_space.embedding_purpose` reads it back from an embedding's space.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from senselab_core.kernel.results import Embedding, EmbeddingRows, LayerEmbeddings

if TYPE_CHECKING:
    from senselab_core.kernel.declare import BackendSpec, TaskSpec

EmbeddingPurpose = Literal["tells-people-apart", "other", "not-known"]
"""What a backend's embeddings are made for. One made for another purpose may still carry identity."""


def gives_embeddings(outputs: Mapping[str, str]) -> bool:
    """Whether one of the port types `outputs` is of embeddings: one, a list or rows of them, or a model's layers."""
    kinds = {kind.removeprefix("list[").removesuffix("]") for kind in outputs.values()}
    return not kinds.isdisjoint({Embedding.__name__, EmbeddingRows.__name__, LayerEmbeddings.__name__})


def check_purpose(backend: "BackendSpec", task: "TaskSpec") -> None:
    """Refuse a purpose that marks no space: of a backend that lists no model, or of a task that gives no embedding."""
    if backend.embedding_purpose != "not-known" and not (backend.models and gives_embeddings(task.outputs)):
        raise ValueError(f"embedding_purpose needs `models` and a task that gives embeddings, unlike {task.name}")
