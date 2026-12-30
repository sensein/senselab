"""Backend `lr-asd` of `video.active_speaker`: tracked faces scored against the sound, with random weights."""

from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.active_speaker import lr_asd as worker
from senselab.video.tasks.active_speaker.features import resize
from senselab.video.tasks.active_speaker.lr_asd_backend import MODEL_ID
from senselab.video.tile_rows import rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.video_io import open_video
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video, write_avi

logic = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS
COLUMNS = {"x": "px", "y": "px", "width": "px", "height": "px", "track": "1"}


def _audio(seconds: float, rate: int = 16_000, channels: int = 1) -> dict[str, Any]:
    return {
        "format": "audio@5.0",
        "groups": {
            "audio": {
                "sampling_rate": float(rate),
                "data": numpy.zeros((channels, round(seconds * rate)), dtype=numpy.float32),
            }
        },
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


def _faces(video: dict[str, Any], rows: list[tuple[int, int, list[float], float]]) -> dict[str, Any]:
    spans = [(start, end) for start, end, _, _ in rows]
    values = [[*box, track] for _, _, box, track in rows]
    held: dict[str, Any] = rows_wire(["face"] * len(rows), spans, COLUMNS, values, video["anchor"]["clock_id"], STEP)
    return held


def _item(video: dict[str, Any], faces: dict[str, Any], audio: dict[str, Any], item_id: str = "a") -> dict[str, Any]:
    return {"id": item_id, "inputs": {"video": video, "audio": audio, "faces": faces}}


def _run(state: worker.State, item: dict[str, Any], longest_gap_s: float = 1.0) -> Intervals:
    params: dict[str, Any] = {"box": None, "longest_gap_s": longest_gap_s, "backend_params": {}}
    [result] = worker.handle(state, [item], params)
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["speaking"])
    assert isinstance(out, Intervals)
    return out


def _scores(out: Intervals) -> numpy.ndarray:
    assert out.values is not None
    return out.values[:, out.value_names.index("speaking_score")]


def _per_frame(
    track: float, box: list[float], count: int, start_frame: int = 0
) -> list[tuple[int, int, list[float], float]]:
    return [(i * STEP, (i + 1) * STEP, box, track) for i in range(start_frame, start_frame + count)]


def _video(frames: int, name: str) -> dict[str, Any]:
    return dict(wire_form(synth_video(scratch_directory() / name, frames=frames, seed=3)))


@logic
def test_rows_and_columns_are_kept_in_order() -> None:
    """Ten rows of one track get finite scores, in the order given, with every column kept."""
    video = _video(10, "active-speaker-order.avi")
    faces = _faces(video, _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 10))
    out = _run(worker.load({"stub": True, "device": "cpu"}), _item(video, faces, _audio(1.0)))
    assert out.value_names == (*COLUMNS, "speaking_score")
    assert out.start_ns.tolist() == [i * STEP for i in range(10)]
    assert out.values is not None
    numpy.testing.assert_array_equal(out.values[:, :-1], numpy.array([[4.0, 4.0, 8.0, 8.0, 1.0]] * 10))
    assert numpy.isfinite(_scores(out)).all()


@logic
def test_two_tracks_at_the_same_time_do_not_mix() -> None:
    """Each track's scores are those of the track alone, at the same instants and with the same sound."""
    video = _video(10, "active-speaker-two.avi")
    left = _per_frame(1.0, [1.0, 1.0, 4.0, 4.0], 10)
    right = _per_frame(2.0, [11.0, 11.0, 4.0, 4.0], 10)
    state = worker.load({"stub": True, "device": "cpu"})
    both = _run(state, _item(video, _faces(video, left + right), _audio(1.0)))
    alone_left = _run(state, _item(video, _faces(video, left), _audio(1.0), "left"))
    alone_right = _run(state, _item(video, _faces(video, right), _audio(1.0), "right"))
    numpy.testing.assert_array_equal(_scores(both)[:10], _scores(alone_left))
    numpy.testing.assert_array_equal(_scores(both)[10:], _scores(alone_right))


@logic
def test_a_gap_longer_than_the_setting_splits_and_a_shorter_one_does_not() -> None:
    """Pieces on each side of a long gap score alone; a short gap leaves one piece, scored together."""
    video = _video(60, "active-speaker-gap.avi")
    first = _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 7)
    state = worker.load({"stub": True, "device": "cpu"})
    alone = _scores(_run(state, _item(video, _faces(video, first), _audio(3.0), "alone")))

    far = _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 7, start_frame=50)
    split = _run(state, _item(video, _faces(video, first + far), _audio(3.0), "far"))
    assert numpy.isfinite(_scores(split)).all()
    numpy.testing.assert_array_equal(_scores(split)[:7], alone)

    near = _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 7, start_frame=7)
    joined = _run(state, _item(video, _faces(video, first + near), _audio(1.0), "near"))
    assert numpy.isfinite(_scores(joined)).all()
    assert not numpy.array_equal(_scores(joined)[:7], alone)


@logic
def test_six_frames_are_missing_and_seven_are_scored() -> None:
    """The median filter over 13 frames needs 7 frames: 6 give NaN and a count, 7 give finite scores."""
    video = _video(7, "active-speaker-six-seven.avi")
    state = worker.load({"stub": True, "device": "cpu"})
    params: dict[str, Any] = {"box": None, "longest_gap_s": 1.0, "backend_params": {}}
    [short] = worker.handle(
        state, [_item(video, _faces(video, _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 6)), _audio(1.0))], params
    )
    assert "outputs" in short
    found = from_wire_form(short["outputs"]["speaking"])
    assert isinstance(found, Intervals)
    assert numpy.isnan(_scores(found)).all()
    assert short["notes"][0]["counts"] == {worker.SHORT_PIECES: 6, worker.SHORT_AUDIO: 0}
    long = _run(state, _item(video, _faces(video, _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 7)), _audio(1.0), "seven"))
    assert numpy.isfinite(_scores(long)).all()


@logic
def test_no_faces_give_no_rows() -> None:
    """A finder that found nobody is no fault, and the column is still added."""
    video = _video(2, "active-speaker-none.avi")
    faces = rows_wire([], [], COLUMNS, numpy.zeros((0, len(COLUMNS))), video["anchor"]["clock_id"], STEP)
    out = _run(worker.load({"stub": True, "device": "cpu"}), _item(video, faces, _audio(0.1)))
    assert out.value_names == (*COLUMNS, "speaking_score") and len(out.start_ns) == 0


@logic
@pytest.mark.parametrize("fps", [30, 10])
def test_a_video_at_another_rate_is_sampled_at_25_a_second(fps: int) -> None:
    """The 1/25 s instants take the nearest frame, whether the video runs faster or slower than them."""
    path = scratch_directory() / f"active-speaker-{fps}fps.avi"
    write_avi(path, frames=30, fps=fps, sound=False, audio_rate=9000 if fps == 30 else 8000)
    video = dict(wire_form(open_video(path)))
    step = 1_000_000_000 // fps
    rows = [(i * step, (i + 1) * step, [4.0, 4.0, 8.0, 8.0], 1.0) for i in range(10)]
    faces = rows_wire(
        ["face"] * len(rows),
        [(s, e) for s, e, _, _ in rows],
        COLUMNS,
        [[*box, track] for _, _, box, track in rows],
        video["anchor"]["clock_id"],
        step,
    )
    out = _run(worker.load({"stub": True, "device": "cpu"}), _item(video, faces, _audio(1.0)))
    assert numpy.isfinite(_scores(out)).all()


@logic
@pytest.mark.parametrize(("seconds", "unheard"), [(0.96, 1), (0.5, 13), (0.0, 25)])
def test_only_the_rows_after_the_sound_ends_are_nan_and_counted(seconds: float, unheard: int) -> None:
    """Sound that ends a little before the picture costs the rows after it, never the whole track."""
    video = _video(25, "active-speaker-short-audio.avi")
    params: dict[str, Any] = {"box": None, "longest_gap_s": 1.0, "backend_params": {}}
    [result] = worker.handle(
        worker.load({"stub": True, "device": "cpu"}),
        [_item(video, _faces(video, _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 25)), _audio(seconds))],
        params,
    )
    assert "outputs" in result, result.get("error")
    found = from_wire_form(result["outputs"]["speaking"])
    assert isinstance(found, Intervals)
    assert numpy.isnan(_scores(found)).tolist() == [False] * (25 - unheard) + [True] * unheard
    assert result["notes"][0]["counts"] == {worker.SHORT_PIECES: 0, worker.SHORT_AUDIO: unheard}


@logic
@pytest.mark.parametrize(
    ("audio", "said"), [(_audio(1.0, channels=2), "signal.channels"), (_audio(1.0, rate=8000), "signal.resample")]
)
def test_audio_of_another_form_is_refused(audio: dict[str, Any], said: str) -> None:
    """Stereo and a rate other than 16 kHz are refused, naming the step that prepares them."""
    video = _video(2, "active-speaker-form.avi")
    faces = _faces(video, _per_frame(1.0, [4.0, 4.0, 8.0, 8.0], 2))
    params: dict[str, Any] = {"box": None, "longest_gap_s": 1.0, "backend_params": {}}
    [result] = worker.handle(worker.load({"stub": True, "device": "cpu"}), [_item(video, faces, audio)], params)
    assert "error" in result and said in str(result["error"])


@logic
def test_the_resize_gives_bytes_at_the_size_asked() -> None:
    """A picture of one value keeps it, at the size asked, in bytes."""
    resized = resize(numpy.full((10, 10), 7.0), (224, 224))
    assert resized.shape == (224, 224) and resized.dtype == numpy.uint8 and numpy.all(resized == 7)


@logic
def test_load_takes_only_a_url_pinned_by_its_digest() -> None:
    """A hub model, a digest missing, or a stub with a model is refused."""
    for init in (
        {"model": {"source": "hf", "id": "a/b", "identity": "0" * 40}, "dtype": "float32"},
        {"model": {"source": "url", "id": "https://example.org/w.model", "identity": "main"}, "dtype": "float32"},
        {"model": {"source": "url", "id": "https://example.org/w.model", "identity": "0" * 64}},
        {"stub": True, "model": {"source": "url", "id": "https://example.org/w.model", "identity": "0" * 64}},
    ):
        with pytest.raises(ValueError, match="lr-asd"):
            worker.load(init)


@logic
def test_the_backend_is_lr_asd_in_torch_face_with_its_model_as_default() -> None:
    """Version 1, CUDA and CPU, the model at its commit, MIT, and the only model of the task."""
    [backend] = [b for b in REGISTRY.backends("video.active_speaker") if b.name == "lr-asd"]
    assert (backend.version, backend.env.name, backend.devices) == ("1", "torch-face", ("cuda", "cpu"))
    assert backend.models == (MODEL_ID,) and "/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/" in MODEL_ID
    assert backend.precision == {"cuda": "float32/tf32-conv", "cpu": "float32"}
    entry = CATALOGUE.entry(MODEL_ID)
    assert entry.license.expression == "MIT" and entry.default_for == ("video.active_speaker",)
    assert CATALOGUE.default("video.active_speaker").id == MODEL_ID
    assert packaged().catalogue.default("video.active_speaker").id == MODEL_ID


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if "active_speaker" in name or name.startswith("lr-asd::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
