"""`audio.speaker_similarity` (`numpy`): the cosine or centred cosine of two embeddings, as a scored `Annotation`."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from pydantic import ValidationError
from senselab._api.declarations import SpeakerSimilarityParams
from senselab.audio.tasks.speaker_similarity import similarity
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import holds_content
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[3] / "consolidation" / "members.yaml"
SPACE = "speechbrain/spkrec-ecapa-voxceleb@" + "a" * 40
SLOW = settings(max_examples=60, deadline=None)
FINITE = st.floats(-100, 100, width=32, allow_nan=False)


def _embedding(vector: Any, space: str = SPACE) -> Embedding:  # noqa: ANN401
    return Embedding(vector=numpy.asarray(vector, dtype=numpy.float32), space=space)


def _run(left: Embedding, right: Embedding, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    inputs = {"left": wire_form(left), "right": wire_form(right)}
    [result] = similarity.handle(None, [{"id": "p", "inputs": inputs}], {**params, "backend_params": {}})
    return result


def _score(left: Any, right: Any, **params: Any) -> Annotation:  # noqa: ANN401
    result = _run(_embedding(left), _embedding(right), **params)
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["similarity"])
    assert isinstance(out, Annotation)
    return out


def _value(left: Any, right: Any, **params: Any) -> float:  # noqa: ANN401
    score = _score(left, right, **params).score
    assert score is not None
    return score


@pytest.mark.logic
def test_cosine_of_identical_orthogonal_and_opposite_embeddings() -> None:
    """The cosine is 1, 0 and -1 for the same direction, a right angle and the reverse."""
    a = numpy.array([3.0, 4.0, 0.0])
    assert numpy.isclose(_value(a, 2 * a), 1.0)
    assert numpy.isclose(_value(a, [-4.0, 3.0, 0.0]), 0.0, atol=1e-7)
    assert numpy.isclose(_value(a, -a), -1.0)
    assert numpy.isclose(_value([1.0, 1.0], [1.0, 0.0]), numpy.sqrt(0.5))
    rounding = [
        -0.5442590117454529,
        -0.3163001537322998,
        0.4116305410861969,
        1.042513370513916,
        -0.12853465974330902,
        1.3664634227752686,
        -0.6651946902275085,
        0.35151007771492004,
    ]
    assert _value(rounding, rounding) == 1.0, "a cosine is within [-1, 1] however the sum rounds"


@pytest.mark.logic
def test_the_result_is_a_scored_annotation_of_the_measure_and_no_verdict() -> None:
    """One `Annotation` labelled by the measure, its score the similarity, produced by the task; no threshold."""
    out = _score([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert (out.label, out.value, out.guideline, out.uncertainty) == ("cosine", None, None, None)
    assert out.score is not None and numpy.isclose(out.score, 10 / 14)
    assert out.producer == "audio.speaker_similarity"
    assert (out.span.start_ns, out.span.end_ns) == (0, 0) and out.span.clock_id == similarity.UNTIMED
    assert "threshold" not in SpeakerSimilarityParams.model_fields
    assert holds_content(wire_form(out))


@pytest.mark.logic
@SLOW
@given(hnp.arrays(numpy.float32, 8, elements=FINITE), hnp.arrays(numpy.float32, 8, elements=FINITE), st.floats(0.1, 50))
def test_cosine_is_symmetric_scale_free_and_within_one(a: numpy.ndarray, b: numpy.ndarray, scale: float) -> None:
    """Whatever the embeddings, the cosine is the same both ways round, unchanged by scale, and in [-1, 1]."""
    if min(numpy.linalg.norm(a), numpy.linalg.norm(b)) < 1e-3:
        return
    forward = _value(a, b)
    assert -1.0 - 1e-6 <= forward <= 1.0 + 1e-6
    assert numpy.isclose(forward, _value(b, a), atol=1e-6)
    assert numpy.isclose(forward, _value(scale * a, b), atol=1e-4)


@pytest.mark.logic
def test_centred_cosine_removes_the_component_every_embedding_shares() -> None:
    """Embeddings sharing a large common part look alike by cosine; centred on the pool mean they separate."""
    rng = numpy.random.default_rng(1)
    shared = 20.0 * rng.normal(size=16)
    pool = shared + rng.normal(size=(8, 16))
    centre = pool.mean(axis=0)
    left, right = pool[0], pool[1]
    raw = _value(left, right)
    centred = _value(left, right, measure="centred_cosine", centre=centre.tolist())
    assert raw > 0.95 and centred < raw - 0.5
    a, b = (left - centre) / numpy.linalg.norm(left - centre), (right - centre) / numpy.linalg.norm(right - centre)
    assert numpy.isclose(centred, float(a @ b), atol=1e-5)
    assert _score(left, right, measure="centred_cosine", centre=centre.tolist()).label == "centred_cosine"


@pytest.mark.logic
def test_an_embedding_on_the_centre_has_no_centred_direction() -> None:
    """An embedding equal to the centre centres to zero; no similarity is invented for it."""
    centre = [1.0, 2.0, 3.0]
    with pytest.raises(ContentFault, match="centre"):
        _score(centre, [0.0, 1.0, 0.0], measure="centred_cosine", centre=centre)
    with pytest.raises(ContentFault, match="no direction"):
        _score([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])


@pytest.mark.logic
def test_an_embedding_equal_to_the_centre_to_float32_rounding_has_no_centred_direction() -> None:
    """A centre given in float64 that equals the float32 embedding but for rounding leaves no direction to score."""
    vector = numpy.array([0.1, 0.2, 0.3, 0.4], dtype=numpy.float32)
    centre = (vector.astype(numpy.float64) * (1 + 1e-9)).tolist()
    with pytest.raises(ContentFault, match="centre"):
        _score(vector, [0.0, 1.0, 0.0, 0.0], measure="centred_cosine", centre=centre)


@pytest.mark.logic
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_centre_is_refused_when_the_params_are_built(bad: float) -> None:
    """A centre with a nan or an infinity never reaches a worker."""
    with pytest.raises(ValidationError):
        SpeakerSimilarityParams(measure="centred_cosine", centre=(0.0, bad))


@pytest.mark.logic
def test_embeddings_of_different_spaces_or_sizes_or_a_centre_of_another_size_are_a_content_fault() -> None:
    """The two embeddings are in one space and size, and the centre has that size."""
    error = _run(_embedding([1.0, 2.0]), _embedding([1.0, 2.0], "other@" + "b" * 40))["error"]
    assert isinstance(error, ContentFault) and "space" in str(error)
    error = _run(_embedding([1.0, 2.0]), _embedding([1.0, 2.0, 3.0]))["error"]
    assert isinstance(error, ContentFault) and "size" in str(error)
    error = _run(_embedding([1.0, 2.0]), _embedding([2.0, 1.0]), measure="centred_cosine", centre=[0.0, 0.0, 0.0])[
        "error"
    ]
    assert isinstance(error, ContentFault) and "centre" in str(error)


@pytest.mark.logic
def test_params_are_the_measure_and_the_centre_it_needs() -> None:
    """The centred cosine needs a centre and the cosine takes none; the default is the cosine."""
    assert SpeakerSimilarityParams().measure == "cosine" and SpeakerSimilarityParams().centre is None
    for bad in (
        {"measure": "centred_cosine"},
        {"measure": "cosine", "centre": [0.0, 1.0]},
        {"measure": "euclidean"},
        {"measure": "centred_cosine", "centre": []},
    ):
        with pytest.raises(ValidationError):
            SpeakerSimilarityParams.model_validate(bad)
    assert SpeakerSimilarityParams(measure="centred_cosine", centre=(0.0, 1.0)).centre == (0.0, 1.0)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """`verify_speaker` is the cosine and its threshold is no param; `centred_cosine_similarity` is the centred one."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    verify, centred = members["verify_speaker"], members["centred_cosine_similarity"]
    assert (verify.task, verify.status, verify.backend) == ("audio.speaker_similarity", "ported", "numpy")
    assert (centred.task, centred.status, centred.backend) == ("audio.speaker_similarity", "ported", "numpy")
    assert SpeakerSimilarityParams.model_validate(verify.params) == SpeakerSimilarityParams()
    assert SpeakerSimilarityParams.model_validate({**centred.params, "centre": [0.0]}).measure == "centred_cosine"
    assert verify.former_defaults == {"model": "None", "threshold": "0.25"}
    assert centred.former_defaults == {"reference": "None", "mean": "None"}


@pytest.mark.contract
def test_the_task_takes_two_embeddings_and_gives_one_annotation() -> None:
    """Two embedding ports and one annotation port, on a host backend with no model."""
    spec = REGISTRY.spec("audio.speaker_similarity")
    assert dict(spec.inputs) == {"left": "Embedding", "right": "Embedding"}
    assert dict(spec.outputs) == {"similarity": "Annotation"}
    (backend,) = REGISTRY.backends("audio.speaker_similarity")
    assert backend.env.kind == "host" and backend.models == () and backend.batch_invariant


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speaker_similarity::", "audio.speaker_similarity/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
