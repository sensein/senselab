"""What the packaged embedding backends state their embeddings are made for."""

import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embeddings.speechbrain import MODEL_ID
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.embedding_space import embedding_purpose

import senselab  # noqa: F401 - declares the packaged tasks and backends

EMBEDDINGS = {"Embedding", "LayerEmbeddings"}


@pytest.mark.contract
def test_only_the_speaker_model_is_stated_to_tell_people_apart() -> None:
    """A model whose purpose no backend states is not known, which is not a no."""
    models = {
        model
        for task in REGISTRY.tasks()
        if EMBEDDINGS & set(task.outputs.values())
        for backend in REGISTRY.backends(task.name)
        for model in backend.models
    }
    stated = {m: embedding_purpose(f"{m}@{CATALOGUE.entry(m).revision}", REGISTRY) for m in models}
    assert stated == {**dict.fromkeys(models, "not-known"), MODEL_ID: "tells-people-apart"}
