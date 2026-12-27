"""`audio.embedding_mean` and `audio.embedding_centre` (`numpy`): centring as steps, upstream of the cosine."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.audio.tasks.embedding_centring import centre as centre_worker
from senselab.audio.tasks.embedding_centring import mean as mean_worker
from senselab.audio.tasks.speaker_enrollment import centroid as enrol_worker
from senselab.audio.tasks.speaker_similarity import similarity as similarity_worker
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.embedding_space import embedding_purpose
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import holds_content
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[3] / "consolidation" / "members.yaml"
SPACE = "speechbrain/spkrec-ecapa-voxceleb@" + "a" * 40
OTHER_SPACE = "speechbrain/other@" + "b" * 40
DIM = 16


def _embedding(vector: Any, space: str = SPACE) -> Embedding:  # noqa: ANN401
    return Embedding(vector=numpy.asarray(vector, dtype=numpy.float32), space=space)


def _result(module: Any, inputs: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    [result] = module.handle(None, [{"id": "a", "inputs": inputs}], {"backend_params": {}})
    found: dict[str, Any] = result
    return found


def _mean(vectors: list[Any], space: str = SPACE) -> Embedding:  # noqa: ANN401
    result = _result(mean_worker, {"embeddings": [wire_form(_embedding(v, space)) for v in vectors]})
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["mean"])
    assert isinstance(out, Embedding)
    return out


def _centred(vector: Any, centre: Embedding, space: str = SPACE) -> Embedding:  # noqa: ANN401
    result = _result(centre_worker, {"embedding": wire_form(_embedding(vector, space)), "centre": wire_form(centre)})
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["centred"])
    assert isinstance(out, Embedding)
    return out


def _cosine(left: Embedding, right: Embedding) -> float:
    result = _result(similarity_worker, {"left": wire_form(left), "right": wire_form(right)})
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["similarity"])
    assert isinstance(out, Annotation) and out.score is not None
    return out.score


def _pool(seed: int = 1, count: int = 8) -> numpy.ndarray:
    rng = numpy.random.default_rng(seed)
    return 20.0 * rng.normal(size=DIM) + rng.normal(size=(count, DIM))


@pytest.mark.logic
def test_the_mean_is_the_arithmetic_mean_of_the_embeddings_as_given() -> None:
    """The mean is not normalised: a recording counts by its norm, as in 1.x's `pool.mean`, in the inputs' space."""
    pool = _pool()
    out = _mean(list(pool))
    assert out.space == SPACE and numpy.allclose(out.vector, pool.astype(numpy.float32).mean(axis=0), atol=1e-5)
    scaled = [pool[0] * 10.0, *pool[1:]]
    assert not numpy.allclose(_mean(scaled).vector, out.vector, atol=1e-3)


@pytest.mark.logic
def test_the_mean_needs_two_embeddings_of_one_space_and_size() -> None:
    """One embedding centres to zero, so it is no pool; spaces and sizes must agree; none is a content fault."""
    a, b = _pool(count=2)
    with pytest.raises(ContentFault, match="at least 2"):
        _mean([a])
    with pytest.raises(ContentFault, match="no embedding"):
        _mean([])
    wired = [wire_form(_embedding(a)), wire_form(_embedding(b, OTHER_SPACE))]
    assert "space" in str(_result(mean_worker, {"embeddings": wired})["error"])
    wired = [wire_form(_embedding(a)), wire_form(_embedding(b[:-1]))]
    assert "size" in str(_result(mean_worker, {"embeddings": wired})["error"])


@pytest.mark.logic
def test_the_centre_step_subtracts_the_centre_and_keeps_the_space() -> None:
    """The centred embedding is the embedding less the centre, in a space that names the centre."""
    pool = _pool()
    centre = _mean(list(pool))
    out = _centred(pool[0], centre)
    assert out.space.startswith(f"{SPACE}-centred@") and out.space != SPACE
    assert numpy.allclose(out.vector, pool[0].astype(numpy.float32) - centre.vector, atol=1e-5)


@pytest.mark.logic
def test_the_centre_step_refuses_another_space_or_size() -> None:
    """An embedding and a centre of two spaces or two sizes are not one geometry."""
    centre = _mean(list(_pool()))
    result = _result(
        centre_worker, {"embedding": wire_form(_embedding(_pool()[0], OTHER_SPACE)), "centre": wire_form(centre)}
    )
    assert isinstance(result["error"], ContentFault) and "space" in str(result["error"])
    result = _result(centre_worker, {"embedding": wire_form(_embedding(_pool()[0][:-1])), "centre": wire_form(centre)})
    assert isinstance(result["error"], ContentFault) and "size" in str(result["error"])


@pytest.mark.logic
def test_an_embedding_equal_to_the_centre_to_rounding_has_no_direction_from_it() -> None:
    """An embedding that is the centre but for float32 rounding centres to noise; it is refused, not scored."""
    vector = numpy.array([0.1, 0.2, 0.3, 0.4], dtype=numpy.float32)
    centre = Embedding(vector=vector.astype(numpy.float64) * (1 + 1e-9), space=SPACE)
    with pytest.raises(ContentFault, match="centre"):
        _centred(vector, centre)


def _enrolment_error(embeddings: list[Embedding]) -> Any:  # noqa: ANN401 - the item's error
    inputs = {"embeddings": [wire_form(e) for e in embeddings]}
    [result] = enrol_worker.handle(None, [{"id": "a", "inputs": inputs}], {"backend_params": {}})
    return result.get("error")


@pytest.mark.logic
def test_what_a_speaker_embedding_is_made_for_is_read_from_every_embedding_made_of_it() -> None:
    """The mean, the enrolment and a centred vector of speaker embeddings keep a space that says they tell people apart.

    So the packaged declarations mark both inputs of a similarity.
    """
    pool = _pool()
    mean = _mean(list(pool))
    [enrolled] = enrol_worker.handle(
        None, [{"id": "a", "inputs": {"embeddings": [wire_form(_embedding(v)) for v in pool]}}], {"backend_params": {}}
    )
    enrolment = from_wire_form(enrolled["outputs"]["embedding"])
    assert isinstance(enrolment, Embedding)
    made = {"raw": _embedding(pool[0]), "mean": mean, "enrolment": enrolment, "centred": _centred(pool[0], mean)}
    assert {k: embedding_purpose(e.space, REGISTRY) for k, e in made.items()} == dict.fromkeys(
        made, "tells-people-apart"
    )


@pytest.mark.logic
def test_a_centred_embedding_is_not_scored_against_a_raw_one() -> None:
    """Centred and raw embeddings are in two spaces, so the cosine of one against the other is refused."""
    pool = _pool()
    centred = _centred(pool[0], _mean(list(pool)))
    result = _result(similarity_worker, {"left": wire_form(centred), "right": wire_form(_embedding(pool[1]))})
    assert isinstance(result["error"], ContentFault) and "space" in str(result["error"])


@pytest.mark.logic
def test_embeddings_centred_on_two_means_are_not_scored_against_each_other() -> None:
    """Each centring names its centre in the space, so a cosine across two centres is refused."""
    pool = _pool()
    left = _centred(pool[0], _mean(list(pool[:4])))
    right = _centred(pool[1], _mean(list(pool[4:])))
    assert left.space != right.space
    result = _result(similarity_worker, {"left": wire_form(left), "right": wire_form(right)})
    assert isinstance(result["error"], ContentFault) and "space" in str(result["error"])


@pytest.mark.logic
def test_a_centred_embedding_is_not_enrolled_with_raw_ones() -> None:
    """An enrolment pools embeddings of one space; a centred one among raw ones is refused."""
    pool = _pool()
    centred = _centred(pool[0], _mean(list(pool)))
    error = _enrolment_error([centred, _embedding(pool[1]), _embedding(pool[2])])
    assert isinstance(error, ContentFault) and "space" in str(error)


@pytest.mark.logic
def test_cosine_of_the_centred_embeddings_removes_the_component_every_embedding_shares() -> None:
    """Embeddings with a large shared part look alike by cosine and separate once centred on the pool's mean."""
    pool = _pool()
    centre = _mean(list(pool))
    left, right = pool[0], pool[1]
    raw = _cosine(_embedding(left), _embedding(right))
    centred = _cosine(_centred(left, centre), _centred(right, centre))
    assert raw > 0.95 and centred < raw - 0.5
    a, b = left - centre.vector, right - centre.vector
    assert numpy.isclose(centred, float(a @ b / (numpy.linalg.norm(a) * numpy.linalg.norm(b))), atol=1e-5)


@pytest.mark.logic
def test_the_centre_the_cosine_and_the_steps_plan_as_one_pipeline() -> None:
    """Mean of a pool, each side centred on it, then the cosine: planned through `sl.Pipeline` with typed ports."""
    pipeline = sl.Pipeline("centred_cosine")
    pool = pipeline.input("pool", "list[Embedding]")
    centre = pipeline.add(sl.audio.EmbeddingMean(), embeddings=pool)
    left = pipeline.add(
        sl.audio.EmbeddingCentre(), embedding=pipeline.input("left", "Embedding"), centre=centre.out.mean
    )
    right = pipeline.add(
        sl.audio.EmbeddingCentre(), embedding=pipeline.input("right", "Embedding"), centre=centre.out.mean
    )
    scored = pipeline.add(sl.audio.SpeakerSimilarity(), left=left.out.centred, right=right.out.centred)
    pipeline.output(similarity=scored.out.similarity)
    graph = pipeline.graph()
    assert sorted(n.task for n in graph.nodes if isinstance(n, TaskNode)) == [
        "audio.embedding_centre",
        "audio.embedding_centre",
        "audio.embedding_mean",
        "audio.speaker_similarity",
    ]


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """`centred_cosine_similarity` is the centre step then the cosine; it keeps no param of its own."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    centred = members["centred_cosine_similarity"]
    assert (centred.task, centred.backend, centred.status) == ("audio.embedding_centre", "numpy", "ported")
    assert centred.params == {} and centred.former_defaults == {"reference": "None", "mean": "None"}
    assert holds_content(wire_form(_embedding(_pool()[0])))


@pytest.mark.contract
@pytest.mark.parametrize("task", ["audio.embedding_mean", "audio.embedding_centre"])
def test_the_tasks_are_host_backends_with_no_model(task: str) -> None:
    """Each is a host `numpy` backend that runs no model."""
    (backend,) = REGISTRY.backends(task)
    assert backend.env.kind == "host" and backend.models == () and backend.batch_invariant


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.embedding_mean::", "audio.embedding_mean/", "audio.embedding_centre"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The tasks and backends satisfy the generated contract."""
    case()
