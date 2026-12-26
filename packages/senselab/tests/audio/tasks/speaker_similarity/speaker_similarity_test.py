"""`audio.speaker_similarity` (`numpy`): the cosine of two embeddings, as a scored `Annotation`."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from api_test import fake_stack  # noqa: F401 - the fixture of the fake stack
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from senselab.audio.tasks.speaker_similarity import similarity
from senselab.untimed import UNTIMED
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import holds_content
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[3] / "consolidation" / "members.yaml"
SPACE = "speechbrain/spkrec-ecapa-voxceleb@" + "a" * 40
SLOW = settings(max_examples=60, deadline=None)
FINITE = st.floats(-100, 100, width=32, allow_nan=False)


def _embedding(vector: Any, space: str = SPACE) -> Embedding:  # noqa: ANN401
    return Embedding(vector=numpy.asarray(vector, dtype=numpy.float32), space=space)


def _run(left: Embedding, right: Embedding) -> dict[str, Any]:  # noqa: ANN401
    inputs = {"left": wire_form(left), "right": wire_form(right)}
    result: dict[str, Any]
    [result] = similarity.handle(None, [{"id": "p", "inputs": inputs}], {"backend_params": {}})
    return result


def _score(left: Any, right: Any) -> Annotation:  # noqa: ANN401
    result = _run(_embedding(left), _embedding(right))
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["similarity"])
    assert isinstance(out, Annotation)
    return out


def _value(left: Any, right: Any) -> float:  # noqa: ANN401
    score = _score(left, right).score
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
    assert (out.span.start_ns, out.span.end_ns) == (0, 0) and out.span.clock_id == UNTIMED
    assert not REGISTRY.spec("audio.speaker_similarity").params.model_fields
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
@pytest.mark.logic
def test_embeddings_of_different_spaces_or_sizes_are_a_content_fault() -> None:
    """The two embeddings are in one space and one size."""
    error = _run(_embedding([1.0, 2.0]), _embedding([1.0, 2.0], "other@" + "b" * 40))["error"]
    assert isinstance(error, ContentFault) and "space" in str(error)
    error = _run(_embedding([1.0, 2.0]), _embedding([1.0, 2.0, 3.0]))["error"]
    assert isinstance(error, ContentFault) and "size" in str(error)


@pytest.mark.logic
def test_a_zero_embedding_has_no_direction() -> None:
    """A zero vector has no cosine; no similarity is invented for it."""
    with pytest.raises(ContentFault, match="no direction"):
        _score([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_small_vector_is_not_served_the_score_of_another() -> None:
    """Two vectors whose entries are all positive and under 0.1 get their own score, not the stored one of a pair."""
    rising = 0.05 * (numpy.arange(192, dtype=numpy.float32) / 192 + 0.0856)
    left, right = _embedding(rising), _embedding(rising[::-1])
    expected = float(left.vector @ right.vector / (numpy.linalg.norm(left.vector) * numpy.linalg.norm(right.vector)))
    assert expected == pytest.approx(0.609, abs=0.005)
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]})):
        same, other = sl.audio.speaker_similarity(left, left), sl.audio.speaker_similarity(left, right)
    found = [r.outputs["similarity"] for r in (same, other)]
    scores = [f.score for f in found if isinstance(f, Annotation)]
    assert scores == pytest.approx([1.0, expected], abs=1e-6)
    assert same.output_identity != other.output_identity


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """`verify_speaker` is the cosine, which has no param, and its threshold is the caller's."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    verify = members["verify_speaker"]
    assert (verify.task, verify.status, verify.backend, verify.params) == (
        "audio.speaker_similarity",
        "ported",
        "numpy",
        {},
    )
    assert verify.former_defaults == {"model": "None", "threshold": "0.25"}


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
