"""What an embedding's space says of what the embedding was made for, looked up from the declared backends."""

from typing import Any

import pytest
from senselab_core.kernel.declare import (
    BackendParams,
    BackendSpec,
    Env,
    Registry,
    TaskParams,
    TaskSpec,
    call_identity,
)
from senselab_core.kernel.embedding_space import centred_space, embedding_purpose, reduced_space
from senselab_core.kernel.identity import ModelRef, ResolvedModel

VOICE, CONTENT, SHARED, UNDECLARED, HALF = "org/voice", "org/content", "org/shared", "org/undeclared", "org/half"
REVISION, LATER = "a" * 40, "b" * 40
CENTRE = "c" * 64
OUTPUTS = {
    "t.embed": "Embedding",
    "t.layers": "LayerEmbeddings",
    "t.rows": "EmbeddingRows",
    "t.each": "list[Embedding]",
    "t.transcribe": "Transcript",
}
"""The tasks of the registries here, each with its output."""
PEOPLE, OTHER, NOT_KNOWN = "tells-people-apart", "other", "not-known"


def _backend(name: str, task: str = "t.embed", **fields: Any) -> BackendSpec:  # noqa: ANN401 - any declared field
    return BackendSpec(
        task=task,
        name=name,
        version="1",
        stack="fake",
        env=Env.host(),
        devices=("cpu",),
        precision={"cpu": "float32"},
        batch_invariant=True,
        worker="senselab_worker.fake",
        load_stub={},
        **fields,
    )


def _registry(*backends: BackendSpec) -> Registry:
    registry = Registry()
    for name, output in OUTPUTS.items():
        registry.add_task(
            TaskSpec(
                name=name,
                version="1",
                kind="transform",
                inputs={"audio": "Audio"},
                outputs={"out": output},
                params=TaskParams,
            )
        )
    for spec in backends:
        registry.add_backend(spec)
    return registry


DECLARED = _registry(
    _backend("content", models=(CONTENT, SHARED, HALF), embedding_purpose=OTHER),
    _backend("voice", models=(VOICE, SHARED), embedding_purpose=PEOPLE),
    _backend("undeclared", models=(UNDECLARED, HALF, VOICE)),
)


@pytest.mark.logic
def test_a_reduced_space_keeps_the_purpose_of_its_model() -> None:
    """Reducing names the fit in the space and does not hide the model."""
    reduced = reduced_space(f"{VOICE}@{REVISION}", CENTRE)
    assert reduced == f"{VOICE}@{REVISION}-reduced@{CENTRE}"
    assert embedding_purpose(reduced, DECLARED) == PEOPLE
    assert embedding_purpose(reduced_space(centred_space(f"{VOICE}@{REVISION}", CENTRE), CENTRE), DECLARED) == PEOPLE


@pytest.mark.logic
@pytest.mark.parametrize(
    ("model", "purpose"),
    [
        (VOICE, PEOPLE),
        (CONTENT, OTHER),
        (SHARED, PEOPLE),
        (HALF, NOT_KNOWN),
        (UNDECLARED, NOT_KNOWN),
        ("org/unlisted", NOT_KNOWN),
    ],
)
def test_a_space_has_the_purpose_the_backends_that_list_its_model_declare(model: str, purpose: str) -> None:
    """Of backends that differ, telling people apart wins, then one that states nothing: `other` needs all of them."""
    assert embedding_purpose(f"{model}@{REVISION}", DECLARED) == purpose


@pytest.mark.logic
def test_the_purpose_holds_for_every_revision_of_the_model() -> None:
    """A later revision of a speaker model still tells speakers apart."""
    assert embedding_purpose(f"{VOICE}@{LATER}", DECLARED) == PEOPLE


@pytest.mark.logic
def test_a_centred_space_keeps_the_purpose_of_its_model() -> None:
    """Centering, once or again, names the center in the space and does not hide the model."""
    once = centred_space(f"{VOICE}@{REVISION}", CENTRE)
    assert once == f"{VOICE}@{REVISION}-centred@{CENTRE}"
    assert embedding_purpose(once, DECLARED) == PEOPLE
    assert embedding_purpose(centred_space(once, CENTRE), DECLARED) == PEOPLE


@pytest.mark.logic
@pytest.mark.parametrize(
    "space",
    [
        "mine",
        CONTENT,
        f"{CONTENT}@main",
        f"{VOICE.title()}@{REVISION}",
        f"{CONTENT}@{REVISION} edited",
        f"{CONTENT}@{REVISION}\n",
        f"{CONTENT}@{CENTRE}",
        f"stub:{CONTENT}",
        f"{CONTENT}@{REVISION}-centred@mine",
        f"/models/x@{CONTENT}@{REVISION}",
    ],
)
def test_a_space_no_backend_writes_is_not_known(space: str) -> None:
    """A space written by hand, a stub's, or that of weights from a path or URL is never taken for a declared one."""
    assert embedding_purpose(space, DECLARED) == NOT_KNOWN


@pytest.mark.logic
def test_a_space_whose_backend_is_not_installed_is_not_known() -> None:
    """The answer is that of the backends declared here: without the voice backend its space is not known."""
    without = _registry(_backend("content", models=(CONTENT,), embedding_purpose=OTHER))
    assert embedding_purpose(f"{VOICE}@{REVISION}", without) == NOT_KNOWN
    assert embedding_purpose(f"{VOICE}@{REVISION}", Registry()) == NOT_KNOWN


@pytest.mark.logic
def test_only_the_tasks_that_give_embeddings_are_asked() -> None:
    """A transcription backend that lists the model says nothing of its embeddings, so it does not hide the answer."""
    registry = _registry(
        _backend("content", models=(CONTENT,), embedding_purpose=OTHER),
        _backend("asr", "t.transcribe", models=(CONTENT,)),
    )
    assert embedding_purpose(f"{CONTENT}@{REVISION}", registry) == OTHER


@pytest.mark.logic
def test_a_purpose_is_declared_for_listed_models_of_a_task_that_gives_embeddings() -> None:
    """A purpose that marks no space is refused; a backend that states none is not known."""
    assert _backend("b", models=(VOICE,)).embedding_purpose == NOT_KNOWN
    with pytest.raises(ValueError, match="embedding_purpose"):
        _registry(_backend("b", embedding_purpose=PEOPLE))
    with pytest.raises(ValueError, match=r"embedding_purpose.*t\.transcribe"):
        _registry(_backend("b", "t.transcribe", models=(VOICE,), embedding_purpose=PEOPLE))
    for task in ("t.layers", "t.each", "t.rows"):
        registry = _registry(_backend("b", task, models=(VOICE,), embedding_purpose=PEOPLE))
        assert embedding_purpose(f"{VOICE}@{REVISION}", registry) == PEOPLE


@pytest.mark.logic
def test_the_declared_purpose_is_no_part_of_a_call() -> None:
    """A backend that states its purpose answers the calls stored before it did."""
    model = ResolvedModel(ref=ModelRef(source="hf", id=VOICE, ref=REVISION), identity=REVISION)
    task = DECLARED.spec("t.embed")
    calls = [
        call_identity(
            task,
            _backend("b", models=(VOICE,), **stated),
            model=model,
            params=TaskParams(),
            backend_params=BackendParams(),
        )
        for stated in ({}, {"embedding_purpose": PEOPLE})
    ]
    assert calls[0].digest() == calls[1].digest()
