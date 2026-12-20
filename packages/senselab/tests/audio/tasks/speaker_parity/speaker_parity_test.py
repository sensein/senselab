"""`audio.speaker_enrollment` and `audio.speaker_similarity` against 1.x enrolment, verification and centred cosine."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.embedding_centring import centre as centre_worker
from senselab.audio.tasks.embedding_centring import mean as mean_worker
from senselab.audio.tasks.speaker_enrollment import centroid
from senselab.audio.tasks.speaker_similarity import similarity
from senselab.signal.tasks.windows import WindowsParams, windows_of
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_resolved, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "speaker_enrollment_golden_1x.py"
SPEAKERS = 3
"""How many LibriSpeech speakers the parity run enrols and compares."""
PER_SPEAKER = 3
"""How many utterances of each speaker it enrols from."""
RATE = 16_000
NS = 1_000_000_000
ONE_X_PYTHON = "SPEAKER_ENROLLMENT_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULE_1X = "senselab.audio.tasks.speaker_embeddings.api"
"""The 1.x module a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""
MODEL = "speechbrain/spkrec-ecapa-voxceleb"


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.fixture(scope="module", params=_device_params())
def golden(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The 1.x record of the first utterances of the first speakers on this device, its model resolved to the pin."""
    device = request.param
    revision = CATALOGUE.entry(MODEL).revision
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    record = run_golden(
        reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULE_1X),
        GENERATOR,
        archive,
        SPEAKERS,
        tmp_path_factory.mktemp("speaker-golden") / "reference.json",
        str(PER_SPEAKER),
        MODEL,
        revision,
        device,
        device=device,
    )
    check_resolved(record, {MODEL: revision})
    assert record["device"] == device and record["tf32"] == {"cudnn": False, "matmul": False}
    assert "allow_tf32" in record["quirks_disabled"].split(","), "speechbrain left TF32 on"
    yield record


def _bound(name: str) -> Threshold:
    return RunConfigFile.load().thresholds.by_name[name]


def _floats(form: str, dtype: str = "<f8") -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(form), dtype=dtype)


def _member(name: str) -> Any:  # noqa: ANN401 - an inventory member
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


def _space() -> str:
    return f"{MODEL}@{CATALOGUE.entry(MODEL).revision}"


def _embedding(vector: numpy.ndarray) -> dict[str, Any]:
    return wire_form(Embedding(vector=vector.astype(numpy.float32), space=_space()))


def _enrolled(vectors: list[numpy.ndarray], aggregate: str, reject: bool = False) -> numpy.ndarray:
    params = {"aggregate": aggregate, "reject_contamination": reject, "backend_params": {}}
    inputs = {"embeddings": [_embedding(v) for v in vectors]}
    [result] = centroid.handle(None, [{"id": "speaker", "inputs": inputs}], params)
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return numpy.asarray(out.vector, dtype=numpy.float64)


def _score(left: numpy.ndarray, right: numpy.ndarray) -> float:
    inputs = {"left": _embedding(left), "right": _embedding(right)}
    [result] = similarity.handle(None, [{"id": "pair", "inputs": inputs}], {"backend_params": {}})
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["similarity"])
    assert isinstance(out, Annotation) and out.score is not None
    return out.score


def _cosine(a: numpy.ndarray, b: numpy.ndarray) -> float:
    return float(a @ b / (numpy.linalg.norm(a) * numpy.linalg.norm(b)))


Embedder = Callable[[numpy.ndarray], numpy.ndarray]


@pytest.fixture
def embedder(golden: Mapping[str, Any], site_profile: Callable[..., ExecutionProfile]) -> Iterator[Embedder]:
    """Embed mono samples with the `speechbrain` backend of `audio.embeddings` in its env, on the golden's device."""
    workers = RealWorkers(site_profile(), device=golden["device"])
    worker = workers("audio.embeddings", "speechbrain", MODEL)

    def embed(samples: numpy.ndarray) -> numpy.ndarray:
        item = {"id": "window", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}
        [result] = worker.run([item], {"layers": "output", "pool": "mean", "backend_params": {}})
        assert "outputs" in result, result.get("error")
        out = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(out, Embedding)
        return numpy.asarray(out.vector)

    yield embed
    workers.close()


@pytest.mark.usecase
@pytest.mark.model
def test_member_estimate_speaker_embedding_parity(
    golden: Mapping[str, Any], record_property: Callable[[str, object], None]
) -> None:
    """On 1.x's own window vectors, each aggregate of each speaker's utterances is the 1.x centroid."""
    kept = _member("estimate_speaker_embedding")
    assert (kept.task, kept.backend, kept.status) == ("audio.speaker_enrollment", "numpy", "ported")
    bound, worst = _bound("score"), 0.0
    for item in golden["items"]:
        vectors = [_floats(w["vector"]) for u in item["utterances"] for w in u["windows"]]
        assert len(vectors) >= PER_SPEAKER, item["id"]
        for aggregate, expected in item["centroids"].items():
            got = _enrolled(vectors, aggregate)
            wanted = _floats(expected)
            worst = max(worst, float(numpy.abs(got - wanted).max()))
            assert numpy.isclose(got, wanted, rtol=bound.rtol, atol=bound.atol).all(), (item["id"], aggregate)
    record_property("max_abs_difference", worst)
    print(f"enrolment parity on 1.x window vectors: max abs {worst:.3e}")


@pytest.mark.usecase
@pytest.mark.model
def test_member_estimate_speaker_embedding_end_to_end_parity(
    golden: Mapping[str, Any], embedder: Embedder, record_property: Callable[[str, object], None]
) -> None:
    """2.x windows, embeddings and enrolment give each speaker 1.x's centroid, nearest to it of every speaker's."""
    bound = _bound("embedding")
    enrolled: dict[str, dict[str, numpy.ndarray]] = {}
    for item in golden["items"]:
        vectors = []
        for utterance in item["utterances"]:
            samples = _floats(utterance["samples"]).astype(numpy.float32)
            grid = WindowsParams(length_s=item["window_s"], hop_s=item["hop_s"])
            starts, ends = windows_of(len(samples), RATE, grid)
            grid_s = [w["start_s"] for w in utterance["windows"]]
            assert len(starts) == len(grid_s), utterance["id"]
            assert numpy.allclose([s / NS for s in starts], grid_s, rtol=0, atol=1 / RATE), utterance["id"]
            vectors += [embedder(samples[s * RATE // NS : e * RATE // NS]) for s, e in zip(starts, ends, strict=True)]
        enrolled[item["id"]] = {a: _enrolled(vectors, a) for a in item["centroids"]}
    worst, worst_abs = 0.0, 0.0
    for item in golden["items"]:
        for aggregate, expected in item["centroids"].items():
            got, wanted = enrolled[item["id"]][aggregate], _floats(expected)
            worst = max(worst, 1.0 - _cosine(got, wanted))
            worst_abs = max(worst_abs, float(numpy.abs(got - wanted).max()))
            assert numpy.isclose(got, wanted, rtol=bound.rtol, atol=bound.atol).all(), (item["id"], aggregate)
            others = [_cosine(enrolled[o["id"]][aggregate], wanted) for o in golden["items"] if o["id"] != item["id"]]
            assert _cosine(got, wanted) > max(others), (item["id"], aggregate)
    record_property("max_cosine_distance", worst)
    record_property("max_abs_difference", worst_abs)
    print(f"enrolment parity end to end: max abs {worst_abs:.3e}, max cosine distance {worst:.3e}")


@pytest.mark.usecase
@pytest.mark.model
def test_member_speaker_verification_parity(
    golden: Mapping[str, Any], embedder: Embedder, record_property: Callable[[str, object], None]
) -> None:
    """1.x's own pair embeddings score as 1.x `verify_speaker` did; 2.x's score within the embedding bound."""
    verify = _member("verify_speaker")
    assert (verify.task, verify.backend, verify.params) == ("audio.speaker_similarity", "numpy", {})
    threshold = float(verify.former_defaults["threshold"])
    samples = {u["id"]: _floats(u["samples"]).astype(numpy.float32) for i in golden["items"] for u in i["utterances"]}
    exact, loose = _bound("score"), _bound("embedding")
    worst_exact, worst_loose = 0.0, 0.0
    same: list[float] = []
    different: list[float] = []
    for pair in golden["pairs"]:
        theirs = _score(*(_floats(e) for e in pair["embeddings"]))
        worst_exact = max(worst_exact, abs(theirs - pair["score"]))
        assert numpy.isclose(theirs, pair["score"], rtol=exact.rtol, atol=exact.atol), pair
        assert (theirs > threshold) == pair["prediction"], pair
        crop = pair["crop"] * RATE
        got = _score(embedder(samples[pair["a"]][:crop]), embedder(samples[pair["b"]][:crop]))
        worst_loose = max(worst_loose, abs(got - pair["score"]))
        assert numpy.isclose(got, pair["score"], rtol=loose.rtol, atol=loose.atol), pair
        (same if pair["same"] else different).append(got)
    assert same and different and min(same) > max(different)
    record_property("max_abs_difference_1x_embeddings", worst_exact)
    record_property("max_abs_difference_end_to_end", worst_loose)
    print(f"verification parity: 1.x embeddings max abs {worst_exact:.3e}, end to end max abs {worst_loose:.3e}")
    print(f"verification pairs: {len(golden['pairs'])}")


def _centring(vectors: numpy.ndarray, centre: Embedding | None = None) -> Callable[[int, int], float]:
    """Return the cosine of rows `i`, `j` of `vectors` centred on their mean, or on `centre`."""
    if centre is None:
        [pooled] = mean_worker.handle(
            None,
            [{"id": "pool", "inputs": {"embeddings": [_embedding(v) for v in vectors]}}],
            {"backend_params": {}},
        )
        assert "outputs" in pooled, pooled.get("error")
        found = from_wire_form(pooled["outputs"]["mean"])
        assert isinstance(found, Embedding)
        centre = found

    def centred(row: numpy.ndarray) -> numpy.ndarray:
        item = {"id": "row", "inputs": {"embedding": _embedding(row), "centre": wire_form(centre)}}
        [result] = centre_worker.handle(None, [item], {"backend_params": {}})
        assert "outputs" in result, result.get("error")
        out = from_wire_form(result["outputs"]["centred"])
        assert isinstance(out, Embedding)
        return numpy.asarray(out.vector)

    def cosine(i: int, j: int) -> float:
        return _score(centred(vectors[i]), centred(vectors[j]))

    return cosine


@pytest.mark.usecase
@pytest.mark.model
def test_member_centred_cosine_similarity_parity(
    golden: Mapping[str, Any], record_property: Callable[[str, object], None]
) -> None:
    """Mean, centre, then cosine gives every centred cosine of the six shared-component vectors that 1.x gives."""
    centred = _member("centred_cosine_similarity")
    assert (centred.task, centred.backend, centred.params) == ("audio.embedding_centre", "numpy", {})
    record, bound = golden["centred"], _bound("score")
    vectors = _floats(record["vectors"]).reshape(record["shape"])
    cosine = _centring(vectors)
    matrix, worst = _floats(record["matrix"]).reshape(len(vectors), len(vectors)), 0.0
    for i, j in numpy.ndindex(matrix.shape):
        if i == j:
            continue
        got = cosine(i, j)
        worst = max(worst, float(abs(got - matrix[i, j])))
        assert numpy.isclose(got, matrix[i, j], rtol=bound.rtol, atol=bound.atol), (i, j)
    given = _centring(vectors, Embedding(vector=_floats(record["mean"]).astype(numpy.float32), space=_space()))
    with_mean = _floats(record["with_mean"]).reshape(2, 2)
    for i, j in numpy.ndindex(2, 2):
        got = given(i, 2 + j)
        worst = max(worst, float(abs(got - with_mean[i, j])))
        assert numpy.isclose(got, with_mean[i, j], rtol=bound.rtol, atol=bound.atol), (i, j)
    record_property("max_abs_difference", worst)
    print(f"centred cosine parity: max abs {worst:.3e}")


@pytest.mark.usecase
@pytest.mark.model
def test_member_estimate_speaker_embedding_with_contamination_rejected_parity(
    golden: Mapping[str, Any], record_property: Callable[[str, object], None]
) -> None:
    """With the option on, a speaker's utterances plus another's give 1.x's centroid, the other's windows dropped."""
    record, bound = golden["contaminated"], _bound("score")
    assert record["method"].endswith("+dominant_cluster") and record["n_windows_dropped"] > 0
    windows = {u["id"]: u["windows"] for i in golden["items"] for u in i["utterances"]}
    vectors = [_floats(w["vector"]) for name in record["utterances"] for w in windows[name]]
    got, wanted = _enrolled(vectors, "spherical_mean", reject=True), _floats(record["centroid"])
    worst = float(numpy.abs(got - wanted).max())
    assert numpy.isclose(got, wanted, rtol=bound.rtol, atol=bound.atol).all()
    assert not numpy.allclose(got, _enrolled(vectors, "spherical_mean"), atol=1e-6), "nothing was dropped"
    record_property("max_abs_difference", worst)
    print(f"enrolment parity with contamination rejected: max abs {worst:.3e}, dropped {record['n_windows_dropped']}")
