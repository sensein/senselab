"""The windowed enrolment pipeline on real weights: the list each participant's enrolment reads is flat and in order."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy
import pytest
import soundfile
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.execution.results import NotRun
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import RealWorkers

import senselab as sl

Aggregate = Literal["medoid", "spherical_mean"]
MODEL = "speechbrain/spkrec-ecapa-voxceleb"
RATE = 16_000
WINDOW_S, HOP_S = 2.0, 1.0
"""The enrolment windows of 1.x's profile: each recording is cut into windows of this length and hop."""
FIRST, SECOND = "01", "02"
"""The participants of the layout: two one-window recordings of the first, one two-window recording of the second."""
TWO_WINDOWS_S = 3.0
"""A recording of this length holds two windows of `WINDOW_S` on a `HOP_S` hop."""


def _tone(seed: int, seconds: float) -> numpy.ndarray:
    """Return `seconds` of a voiced-like signal, a harmonic series on a pitch set by `seed`, with a little noise."""
    rng = numpy.random.default_rng(seed)
    t = numpy.arange(int(seconds * RATE)) / RATE
    pitch = 110.0 + 40.0 * seed
    signal = sum(numpy.sin(2 * numpy.pi * pitch * k * t) / k for k in range(1, 6))
    return (0.2 * signal / 2.3 + 0.01 * rng.normal(size=t.size)).astype(numpy.float32)


def _write(path: Path, samples: numpy.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, samples, RATE, subtype="FLOAT")


def _layout(root: Path) -> tuple[numpy.ndarray, ...]:
    """Write two one-window recordings of participant 01 and one two-window recording of 02; return the signals."""
    one, two = _tone(1, WINDOW_S), _tone(2, WINDOW_S)
    long = numpy.concatenate([_tone(3, WINDOW_S / 2), _tone(4, TWO_WINDOWS_S - WINDOW_S / 2)])
    _write(root / "sub-01" / "audio" / "sub-01_task-a_audio.wav", one)
    _write(root / "sub-01" / "audio" / "sub-01_task-b_audio.wav", two)
    _write(root / "sub-02" / "audio" / "sub-02_task-a_audio.wav", long)
    return one, two, long


def _pipeline(aggregate: Aggregate) -> sl.Pipeline:
    pipeline = sl.Pipeline("windowed_enrolment")
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    windows = pipeline.add(sl.signal.Windows(length_s=WINDOW_S, hop_s=HOP_S), series=audio)
    clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
    embedded = pipeline.add(sl.audio.Embeddings(), audio=pipeline.map(clips.out.clips))
    enrolled = pipeline.add(
        sl.audio.SpeakerEnrollment(aggregate=aggregate),
        over="sub",
        embeddings=pipeline.gather(embedded.out.embedding),
    )
    pipeline.output(speaker=enrolled.out.embedding)
    return pipeline


def _unit(vector: numpy.ndarray) -> numpy.ndarray:
    values = numpy.asarray(vector, dtype=numpy.float64)
    unit: numpy.ndarray = values / numpy.linalg.norm(values)
    return unit


def _embedded(workers: RealWorkers, signals: list[numpy.ndarray]) -> list[numpy.ndarray]:
    worker = workers("audio.embeddings", "speechbrain", MODEL)
    found = []
    for samples in signals:
        item = {"id": "window", "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}
        [result] = worker.run([item], {"layers": "output", "pool": "mean", "backend_params": {}})
        assert "outputs" in result, result.get("error")
        out = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(out, Embedding)
        found.append(_unit(out.vector))
    workers.close()
    return found


def _enrolled(tmp_path: Path, profile: ExecutionProfile, aggregate: Aggregate) -> dict[str, numpy.ndarray]:
    """Run the pipeline over the layout and return each participant's enrolment by its id."""
    with sl.use(execution=profile, store=tmp_path / f"store-{aggregate}"):
        results = sl.run(_pipeline(aggregate), sl.Dataset.layout(tmp_path / "bids"))
    assert not results.failures
    assert all(not isinstance(given, NotRun) for _, given in results.groups["sub"]), results.groups["sub"]
    found = {}
    for participant, raw in results.outputs("speaker").items():
        assert isinstance(raw, Mapping), (participant, raw)
        got = from_wire_form(raw)
        assert isinstance(got, Embedding)
        found[participant] = numpy.asarray(got.vector, dtype=numpy.float64)
    assert sorted(found) == [FIRST, SECOND]
    return found


def _is(vector: numpy.ndarray, expected: numpy.ndarray, bound: Any) -> bool:  # noqa: ANN401
    return bool(numpy.isclose(vector, expected, rtol=bound.rtol, atol=bound.atol).all())


@pytest.mark.usecase
@pytest.mark.model
def test_each_participants_enrolment_reads_the_windows_of_its_recordings_flat_and_in_order(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile], record_property: Callable[[str, object], None]
) -> None:
    """The medoid gives the first recording's and the first window's embedding; the mean pools both, flat."""
    assert CATALOGUE.entry(MODEL).revision
    bound = RunConfigFile.load().thresholds.by_name["score"]
    one, two, long = _layout(tmp_path / "bids")
    profile = site_profile({"devices": ["cpu"]})
    window = int(WINDOW_S * RATE)
    first_a, second_a, first_b, second_b = _embedded(
        RealWorkers(profile, device="cpu"),
        [one, two, long[:window], long[int(HOP_S * RATE) : int(HOP_S * RATE) + window]],
    )
    assert not numpy.allclose(first_a, second_a, atol=1e-3) and not numpy.allclose(first_b, second_b, atol=1e-3)
    medoids = _enrolled(tmp_path, profile, "medoid")
    assert _is(medoids[FIRST], first_a, bound) and not _is(medoids[FIRST], second_a, bound), "recordings out of order"
    assert _is(medoids[SECOND], first_b, bound) and not _is(medoids[SECOND], second_b, bound), "windows out of order"
    means = _enrolled(tmp_path, profile, "spherical_mean")
    assert _is(means[FIRST], _unit(first_a + second_a), bound), "the first participant's list is not both recordings"
    assert _is(means[SECOND], _unit(first_b + second_b), bound), "the second participant's list is not both windows"
    record_property("participants", len(medoids))
