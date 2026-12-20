"""`audio.speaker_enrollment` (`numpy`): one enrolment vector from the embeddings of n recordings of one speaker."""

from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from pydantic import ValidationError
from senselab._api.declarations import SpeakerEnrollmentParams
from senselab.audio.tasks.speaker_enrollment import centroid
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).resolve().parents[3] / "consolidation" / "members.yaml"
SPACE = "speechbrain/spkrec-ecapa-voxceleb@" + "a" * 40
OTHER_SPACE = "speechbrain/other@" + "b" * 40
DIM = 64
SLOW = settings(max_examples=60, deadline=None)


def _speakers(count: int, per_speaker: int, noise: float = 0.5, seed: int = 0) -> list[list[numpy.ndarray]]:
    """Return `per_speaker` noisy recordings of each of `count` speakers, each speaker a fixed random direction."""
    rng = numpy.random.default_rng(seed)
    directions = rng.normal(size=(count, DIM))
    return [[d + noise * rng.normal(size=DIM) for _ in range(per_speaker)] for d in directions]


def _embedding(vector: Any, space: str = SPACE) -> Embedding:  # noqa: ANN401
    return Embedding(vector=numpy.asarray(vector, dtype=numpy.float32), space=space)


def _run(wired: list[Any], **params: Any) -> dict[str, Any]:  # noqa: ANN401
    [result] = centroid.handle(None, [{"id": "p", "inputs": {"embeddings": wired}}], {**params, "backend_params": {}})
    return result


def _enrol(vectors: list[Any], space: str = SPACE, **params: Any) -> Embedding:  # noqa: ANN401
    result = _run([wire_form(_embedding(v, space)) for v in vectors], **params)
    if "error" in result:
        raise result["error"]
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return out


def _unit(v: Any) -> numpy.ndarray:  # noqa: ANN401
    v = numpy.asarray(v, dtype=numpy.float32).astype(numpy.float64)
    unit: numpy.ndarray = v / numpy.linalg.norm(v)
    return unit


def _cos(a: Any, b: Any) -> float:  # noqa: ANN401
    return float(_unit(a) @ _unit(b))


def _trimmed(vectors: list[numpy.ndarray], fraction: float) -> numpy.ndarray:
    """The trimmed spherical mean by its definition: each recording scored against the mean of all the others."""
    units = [_unit(v) for v in vectors]
    scores = [_cos(units[i], sum(u for j, u in enumerate(units) if j != i)) for i in range(len(units))]
    dropped = int(numpy.floor(fraction * len(units)))
    kept = numpy.argsort(scores)[dropped:]
    return _unit(sum(units[i] for i in kept))


@pytest.mark.logic
@pytest.mark.parametrize("recordings", [2, 3, 6, 12])
def test_enrollment_vector_from_n_recordings(recordings: int) -> None:
    """The vector of n recordings of each of four speakers is a unit direction nearest its own speaker's recordings."""
    speakers = _speakers(4, recordings)
    enrolled = [_enrol(vectors) for vectors in speakers]
    for own, out in enumerate(enrolled):
        assert out.space == SPACE and out.vector.shape == (DIM,)
        assert numpy.isclose(numpy.linalg.norm(out.vector), 1.0)
        assert numpy.allclose(out.vector, _unit(sum(_unit(v) for v in speakers[own])), atol=1e-6)
        mine = min(_cos(out.vector, v) for v in speakers[own])
        others = max(_cos(out.vector, v) for other, vs in enumerate(speakers) if other != own for v in vs)
        assert mine > others, (own, mine, others)


@pytest.mark.logic
def test_a_recording_counts_by_its_direction_not_its_norm() -> None:
    """Scaling one recording by 100 leaves the vector as it was: loudness and occupancy are not the speaker."""
    vectors = _speakers(1, 5)[0]
    scaled = [vectors[0] * 100.0, *vectors[1:]]
    assert numpy.allclose(_enrol(vectors).vector, _enrol(scaled).vector, atol=1e-6)


@pytest.mark.logic
@SLOW
@given(
    hnp.arrays(numpy.float32, (6, 8), elements=st.floats(-10, 10, width=32, allow_nan=False)),
    st.permutations(range(6)),
)
def test_the_spherical_mean_does_not_depend_on_the_order_of_recordings(
    vectors: numpy.ndarray, order: list[int]
) -> None:
    """Any order of the same recordings gives the same direction."""
    if (numpy.linalg.norm(vectors, axis=1) < 1e-3).any() or numpy.linalg.norm(_unit_rows(vectors).sum(axis=0)) < 1e-3:
        return
    assert numpy.allclose(_enrol(list(vectors)).vector, _enrol([vectors[i] for i in order]).vector, atol=1e-5)


def _unit_rows(vectors: numpy.ndarray) -> numpy.ndarray:
    rows: numpy.ndarray = vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)
    return rows


@pytest.mark.logic
def test_trimmed_mean_is_the_mean_without_the_recordings_least_aligned_with_the_rest() -> None:
    """Twenty recordings and one planted intruder: the trimmed mean is its definition and sits nearer the speaker."""
    rng = numpy.random.default_rng(3)
    speaker = rng.normal(size=DIM)
    pooled = [speaker + 0.3 * rng.normal(size=DIM) for _ in range(19)] + [
        numpy.linalg.norm(speaker) * rng.normal(size=DIM) / 8
    ]
    plain, trimmed = _enrol(pooled), _enrol(pooled, aggregate="trimmed_mean")
    assert numpy.allclose(trimmed.vector, _trimmed(pooled, 0.1), atol=1e-6)
    assert _cos(trimmed.vector, speaker) > _cos(plain.vector, speaker)


@pytest.mark.logic
def test_trimmed_mean_removes_the_floor_of_the_fraction_times_n_recordings() -> None:
    """Ten recordings drop one at 0.1 and three at 0.3; nine at 0.1 drop none, so the trimmed mean is the plain one."""
    rng = numpy.random.default_rng(5)
    base = rng.normal(size=DIM)
    vectors = [base + 0.5 * rng.normal(size=DIM) for _ in range(10)]
    assert numpy.allclose(_enrol(vectors[:9], aggregate="trimmed_mean").vector, _enrol(vectors[:9]).vector, atol=1e-6)
    for fraction in (0.1, 0.3):
        got = _enrol(vectors, aggregate="trimmed_mean", trim_fraction=fraction).vector
        assert numpy.allclose(got, _trimmed(vectors, fraction), atol=1e-6), fraction
    assert not numpy.allclose(_trimmed(vectors, 0.1), _trimmed(vectors, 0.3), atol=1e-4)


@pytest.mark.logic
def test_the_medoid_is_the_recording_nearest_all_the_others_by_angle() -> None:
    """The medoid is one of the recordings, unit length, and the planted intruder is never it."""
    rng = numpy.random.default_rng(7)
    speaker = rng.normal(size=DIM)
    own = [speaker + 0.3 * rng.normal(size=DIM) for _ in range(9)]
    intruder = numpy.linalg.norm(speaker) * rng.normal(size=DIM) / 8
    got = _enrol([*own, intruder], aggregate="medoid").vector
    angles = [sum(numpy.arccos(numpy.clip(_cos(a, b), -1, 1)) for b in [*own, intruder]) for a in [*own, intruder]]
    assert numpy.allclose(got, _unit([*own, intruder][int(numpy.argmin(angles))]), atol=1e-6)
    assert not numpy.allclose(got, _unit(intruder), atol=1e-3)


@pytest.mark.logic
def test_zero_norm_recordings_are_set_aside_and_fewer_than_two_left_is_a_content_fault() -> None:
    """A recording with no direction is dropped; two directions are the least an enrolment pools."""
    vectors = _speakers(1, 4)[0]
    assert numpy.allclose(_enrol([*vectors, numpy.zeros(DIM)]).vector, _enrol(vectors).vector)
    with pytest.raises(ContentFault, match="at least 2"):
        _enrol([vectors[0], numpy.zeros(DIM)])
    with pytest.raises(ContentFault, match="at least 2"):
        _enrol([vectors[0]])
    with pytest.raises(ContentFault, match="no recording"):
        _enrol([])


@pytest.mark.logic
def test_recordings_that_cancel_have_no_mean_direction() -> None:
    """Two opposite recordings sum to zero; no direction is invented for them."""
    v = _speakers(1, 1)[0][0]
    with pytest.raises(ContentFault, match="no mean direction"):
        _enrol([v, -v])


@pytest.mark.logic
def test_recordings_that_cancel_to_rounding_have_no_mean_direction() -> None:
    """Two recordings that are opposite but for float32 rounding sum to noise, not to a direction."""
    v = _speakers(1, 1)[0][0].astype(numpy.float32)
    with pytest.raises(ContentFault, match="no mean direction"):
        _enrol([v, -v * numpy.float32(1 + 1e-7)])


@pytest.mark.logic
def test_the_medoid_of_equally_central_recordings_is_the_first_given() -> None:
    """With two recordings each is as central as the other; the first in input order is the medoid, either way round."""
    a, b = _speakers(1, 2)[0]
    assert numpy.allclose(_enrol([a, b], aggregate="medoid").vector, _unit(a), atol=1e-6)
    assert numpy.allclose(_enrol([b, a], aggregate="medoid").vector, _unit(b), atol=1e-6)


@pytest.mark.logic
def test_recordings_of_different_spaces_or_sizes_are_a_content_fault() -> None:
    """Vectors of two models, or of two sizes, are not one speaker's evidence in one space."""
    a, b = _speakers(1, 2)[0]
    error = _run([wire_form(_embedding(a)), wire_form(_embedding(b, OTHER_SPACE))])["error"]
    assert isinstance(error, ContentFault) and "space" in str(error)
    error = _run([wire_form(_embedding(a)), wire_form(_embedding(b[:-1]))])["error"]
    assert isinstance(error, ContentFault) and "size" in str(error)


@pytest.mark.logic
def test_enrollment_over_participants_gathers_each_participants_recordings(tmp_path: Path) -> None:
    """Embedding four recordings of two participants and enrolling `over="sub"` plans one enrolment per pair."""
    root = tmp_path / "bids"
    for subject, task in [("01", "read"), ("01", "free"), ("02", "read"), ("02", "free")]:
        path = root / f"sub-{subject}" / "audio" / f"sub-{subject}_task-{task}_audio.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    pipeline = sl.Pipeline("enrolling")
    embedded = pipeline.add(sl.audio.Embeddings(), audio=pipeline.map(pipeline.input("audio", "list[Audio]")))
    enrolled = pipeline.add(sl.audio.SpeakerEnrollment(), over="sub", embeddings=embedded.out.embedding)
    pipeline.output(speaker=enrolled.out.embedding)
    placed = sl.plan(pipeline, sl.Dataset.layout(root))
    assert sorted(len(rows) for rows in placed.groups["sub"]) == [2, 2]
    assert [n.task for n in placed.graph.nodes] == ["audio.embeddings", "audio.speaker_enrollment"]


@pytest.mark.logic
def test_params_are_the_aggregate_and_its_trim_fraction() -> None:
    """The defaults are 1.x's; a trim fraction without the trimmed mean, or outside [0, 0.5), is refused."""
    params = SpeakerEnrollmentParams()
    assert (params.aggregate, params.trim_fraction) == ("spherical_mean", 0.1)
    assert list(SpeakerEnrollmentParams.model_fields) == ["aggregate", "trim_fraction"]
    for bad in ({"aggregate": "mean"}, {"aggregate": "trimmed_mean", "trim_fraction": 0.5}, {"trim_fraction": 0.2}):
        with pytest.raises(ValidationError):
            SpeakerEnrollmentParams.model_validate(bad)
    assert SpeakerEnrollmentParams(aggregate="trimmed_mean", trim_fraction=0.25).trim_fraction == 0.25


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """The kept member is `estimate_speaker_embedding`: the 1.x default aggregator is the task's default."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    kept = members["estimate_speaker_embedding"]
    assert (kept.task, kept.status, kept.backend) == ("audio.speaker_enrollment", "ported", "numpy")
    assert SpeakerEnrollmentParams.model_validate(kept.params) == SpeakerEnrollmentParams()
    assert kept.former_defaults["aggregator"] == "'spherical_mean'"
    for name in ("enroll_session", "enroll_participant"):
        assert (members[name].owner, members[name].status) == ("deferred (triage)", "open")


@pytest.mark.contract
def test_the_task_takes_a_list_of_embeddings_and_gives_one() -> None:
    """The input is a list port, so a node over a grouping key gathers one speaker's recordings into it."""
    spec = REGISTRY.spec("audio.speaker_enrollment")
    assert dict(spec.inputs) == {"embeddings": "list[Embedding]"} and dict(spec.outputs) == {"embedding": "Embedding"}
    (backend,) = REGISTRY.backends("audio.speaker_enrollment")
    assert backend.env.kind == "host" and backend.models == () and backend.batch_invariant


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speaker_enrollment::", "audio.speaker_enrollment/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
