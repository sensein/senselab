"""`video.embeddings` over a tiny random V-JEPA 2 on the CPU: the worker's model path, with no download."""

import functools
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal import frames
from senselab.signal.tasks import crop_video, windows_video
from senselab.video.tasks.embeddings import transformers as worker
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import ContentFault
from senselab_worker.files import clip_wire

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("torchvision")

pytestmark = pytest.mark.logic

CONFIG = Path(__file__).parent / "data" / "vjepa2_vitg_fpc64_256_video_preprocessor_config.json"
HIDDEN = 32
CROP = 16
CLIP = 4
NS = 1_000_000_000
STEP = NS // AVI_FPS
SHA = "875c192b7b704b87d1e1d99345769632dd5f739a"
PARAMS: dict[str, Any] = {
    "fps": None,
    "frames_per_clip": None,
    "layers": "output",
    "pool": "mean",
    "backend_params": {},
}


def _model() -> Any:  # noqa: ANN401 - a transformers model
    """A 4-frame, 16 px V-JEPA 2 with random weights."""
    torch.manual_seed(0)
    config = transformers.VJEPA2Config(
        crop_size=CROP, frames_per_clip=CLIP, tubelet_size=2, patch_size=8, hidden_size=HIDDEN, num_hidden_layers=1,
        num_attention_heads=2, mlp_ratio=2, pred_hidden_size=16, pred_num_attention_heads=2, pred_num_hidden_layers=1,
        pred_num_mask_tokens=1, pred_mlp_ratio=2,
    )  # fmt: skip
    return transformers.VJEPA2Model(config).eval()


def _processor(side: int = CROP) -> Any:  # noqa: ANN401 - a transformers video processor
    """The published V-JEPA 2 processor config, its sizes set to `side`."""
    config = json.loads(CONFIG.read_text())
    sized = {**config, "size": {"shortest_edge": side + 2}, "crop_size": {"height": side, "width": side}}
    return transformers.VJEPA2VideoProcessor.from_dict(sized)


def _state(model: Any = None) -> worker.State:  # noqa: ANN401 - a transformers model
    return worker.State(worker.Encoder(model or _model(), _processor(), "cpu"), frames.StubFrames(), "tiny@" + SHA)


def _video(count: int = CLIP, seed: int = 0) -> Video:
    return synth_video(scratch_directory() / f"m-{count}-{seed}.avi", frames=count, seed=seed)


def _item(video: Video) -> dict[str, Any]:
    return {"id": "a", "inputs": {"video": wire_form(video)}}


def _vector(result: dict[str, Any]) -> numpy.ndarray:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return numpy.asarray(out.vector)


def _rgb(video: Video) -> numpy.ndarray:
    return numpy.stack(frames.StubFrames.read(Path(video.source).read_bytes())[1])[..., ::-1]


def _reference(model: Any, pixels: numpy.ndarray) -> numpy.ndarray:  # noqa: ANN401 - a transformers model
    """The 1.x clip step: the processor over the clip, the encoder without its predictor, the mean over tokens."""
    clip = torch.from_numpy(numpy.ascontiguousarray(pixels)).permute(0, 3, 1, 2)
    values = _processor()(clip, return_tensors="pt")["pixel_values_videos"]
    with torch.no_grad():
        states = model(pixel_values_videos=values, skip_predictor=True).last_hidden_state
    return numpy.asarray(states.mean(dim=1).squeeze(0))


def _one_x_indices(n_frames: int, source_fps: float, fps: float) -> numpy.ndarray:
    """The frames 1.x takes to resample a video from `source_fps` to `fps`, as `_resample_indices` of #646."""
    n_out = int(n_frames / source_fps * fps)
    indices: numpy.ndarray = numpy.minimum(
        numpy.floor(numpy.arange(n_out) * source_fps / fps).astype(int), n_frames - 1
    )
    return indices


def test_the_vector_is_the_token_mean_of_the_encoders_output_layer() -> None:
    """One 1-D float32 vector per clip, the mean over tokens of the encoder run without its predictor."""
    model = _model()
    video = _video()
    [result] = worker.handle(_state(model), [_item(video)], PARAMS)
    vector = _vector(result)
    assert vector.shape == (HIDDEN,) and vector.dtype == numpy.float32
    assert numpy.allclose(vector, _reference(model, _rgb(video)[:CLIP]), rtol=1e-5, atol=1e-6)


def test_the_predictor_never_runs() -> None:
    """V-JEPA 2 is called with `skip_predictor`: its predictor is not executed, and the vector is the full pass's."""
    model = _model()
    model.predictor.register_forward_hook(lambda *a: pytest.fail("the predictor ran"))
    calls: dict[str, Any] = {}
    original = model.forward

    @functools.wraps(original)
    def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.update(kwargs)
        return original(*args, **kwargs)

    model.forward = spy
    [result] = worker.handle(_state(model), [_item(_video())], PARAMS)
    assert calls["skip_predictor"] is True and _vector(result).shape == (HIDDEN,)


def test_clip_geometry_defaults_come_from_the_models_config() -> None:
    """`frames_per_clip` left out is the model config's: the clip is that many frames, whatever the item holds."""
    state = _state()
    assert state.model.frames_per_clip == CLIP
    video = _video(count=CLIP + 1)
    [by_model] = worker.handle(state, [_item(video)], PARAMS)
    [by_call] = worker.handle(state, [_item(video)], {**PARAMS, "frames_per_clip": CLIP})
    [shorter] = worker.handle(state, [_item(_video(count=2))], {**PARAMS, "frames_per_clip": 2})
    assert numpy.array_equal(_vector(by_model), _vector(by_call))
    assert not numpy.array_equal(_vector(by_model), _vector(shorter))


def test_a_model_that_states_no_clip_length_needs_the_calls() -> None:
    """A model whose config states no `frames_per_clip` and a call that gives none is refused, not defaulted."""
    state = _state()
    state.model.frames_per_clip = None
    with pytest.raises(ValueError, match="frames_per_clip"):
        worker.handle(state, [_item(_video())], PARAMS)
    [result] = worker.handle(state, [_item(_video())], {**PARAMS, "frames_per_clip": CLIP})
    assert _vector(result).shape == (HIDDEN,)


def test_preprocess_from_vjepa2_processor_config() -> None:
    """The published ViT-g processor config (vendored JSON, no weights) maps a clip to (1, T, 3, 256, 256).

    A tiny random V-JEPA 2 at that crop size accepts the result.
    """
    processor = transformers.VJEPA2VideoProcessor.from_json_file(str(CONFIG))
    generator = numpy.random.default_rng(2)
    clip = generator.integers(0, 256, (4, 90, 120, 3), dtype=numpy.uint8)
    encoder = worker.Encoder(_model(), processor, "cpu")
    pixels = encoder.preprocess(clip)
    assert tuple(pixels.shape) == (1, 4, 3, 256, 256)
    torch.manual_seed(0)
    config = transformers.VJEPA2Config(
        crop_size=256, frames_per_clip=4, tubelet_size=2, patch_size=64, hidden_size=HIDDEN, num_hidden_layers=1,
        num_attention_heads=2, mlp_ratio=2, pred_hidden_size=16, pred_num_attention_heads=2, pred_num_hidden_layers=1,
        pred_num_mask_tokens=1, pred_mlp_ratio=2,
    )  # fmt: skip
    with torch.no_grad():
        states = (
            transformers.VJEPA2Model(config).eval()(pixel_values_videos=pixels, skip_predictor=True).last_hidden_state
        )
    assert states.shape[0] == 1 and states.shape[-1] == HIDDEN


def test_windows_crop_map_equals_1x_clip_loop() -> None:
    """Windows of one clip's length, cropped, then embedded one by one are the rows of 1.x's loop over the clips.

    1.x resamples to `fps`, cuts consecutive clips of `frames_per_clip` frames and drops a trailing partial one; the
    windows are of that length on frame edges with the partial window dropped. Loop and composition use one model.
    """
    model, video = _model(), _video(count=4 * CLIP + 2)
    state = _state(model)
    rgb = _rgb(video)
    indices = _one_x_indices(len(rgb), AVI_FPS, AVI_FPS)
    rows = [_reference(model, rgb[indices[c * CLIP : (c + 1) * CLIP]]) for c in range(len(indices) // CLIP)]
    assert len(rows) == 4
    wire = wire_form(video)
    windows = {
        "length_s": CLIP / AVI_FPS,
        "hop_s": None,
        "tail": "drop",
        "min_tail_s": CLIP / AVI_FPS,
        "align": "frames",
    }
    [planned] = windows_video.handle(
        windows_video.load({"stub": True}), [{"id": "a", "inputs": {"series": wire}}], {**windows, "backend_params": {}}
    )
    spans = planned["outputs"]["windows"]
    assert len(spans["start_ns"]) == 4 and spans["start_ns"].tolist() == [c * CLIP * STEP for c in range(4)]
    [cut] = crop_video.handle(
        crop_video.load({"stub": True}),
        [{"id": "a", "inputs": {"series": wire, "spans": spans}}],
        {"pad_s": 0.0, "backend_params": {}},
    )
    clips = [from_wire_form(c) for c in cut["outputs"]["clips"]]
    bound = [c.model_copy(update={"stamp": video_io.stamp(c.source)}) for c in clips if isinstance(c, Video)]
    results = [worker.handle(state, [_item(c)], PARAMS)[0] for c in bound]
    for row, result in zip(rows, results, strict=True):
        assert numpy.allclose(_vector(result), row, rtol=1e-5, atol=1e-6)


def test_a_short_item_is_absent_before_the_model_runs() -> None:
    """An item under one clip is `Absent`, and the model is not called for it."""

    class Never(worker.Encoder):
        def embed(self, clip: numpy.ndarray) -> numpy.ndarray:
            raise AssertionError("the model ran on a short item")

    state = worker.State(Never(_model(), _processor(), "cpu"), frames.StubFrames(), "tiny@" + SHA)
    [result] = worker.handle(state, [_item(_video(count=CLIP - 1))], PARAMS)
    assert result["outputs"]["embedding"]["cause"] == "too-short"


def _stub_loader(kind: str, seen: dict[str, str]) -> Any:  # noqa: ANN401 - a stand-in `from_pretrained`
    def load(name: str, revision: str | None = None, **_: Any) -> Any:  # noqa: ANN401
        seen[kind] = f"{name}@{revision}"
        return _model() if kind == "model" else _processor()

    return load


def test_space_is_resolved_model_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinned model loads its weights and its processor at the commit it names; that commit is in the space."""
    seen: dict[str, str] = {}
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", _stub_loader("model", seen))
    monkeypatch.setattr(transformers.AutoVideoProcessor, "from_pretrained", _stub_loader("processor", seen))
    model = {"source": "hf", "id": "facebook/vjepa2-test", "identity": SHA}
    state = worker.load({"model": model, "device": "cpu", "dtype": "float32"})
    assert seen == {"model": f"facebook/vjepa2-test@{SHA}", "processor": f"facebook/vjepa2-test@{SHA}"}
    assert state.space == f"facebook/vjepa2-test@{SHA}"
    [result] = worker.handle(state, [_item(_video())], PARAMS)
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding) and out.space == state.space


@pytest.mark.parametrize("bad", ["main", "875c192b", SHA.upper(), SHA + "0"])
def test_a_ref_is_refused_before_anything_loads(bad: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A branch, a short hash and an upper-case hash are not commits: the worker refuses them, loading nothing."""
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="40-hex"):
        worker.load({"model": {"source": "hf", "id": "facebook/vjepa2-test", "identity": bad}, "device": "cpu"})


def test_a_clip_is_embedded_as_its_frames_read_directly() -> None:
    """A clip of a longer video has the vector of the same frames of the source read directly."""
    model, video = _model(), _video(count=20)
    state = _state(model)
    span = (6 * STEP, (6 + CLIP) * STEP)
    [(_, root)] = frames.StubFrames().roots(wire_form(video), [span])
    bound = from_wire_form(clip_wire(wire_form(video), span, str(root), None))
    assert isinstance(bound, Video)
    clip = bound.model_copy(update={"stamp": video_io.stamp(bound.source)})
    [result] = worker.handle(state, [_item(clip)], PARAMS)
    assert numpy.allclose(_vector(result), _reference(model, _rgb(video)[6 : 6 + CLIP]), rtol=1e-5, atol=1e-6)
    with pytest.raises(ContentFault):
        frames.StubFrames().pixels(wire_form(clip), numpy.array([CLIP]))


@pytest.mark.parametrize("step", [1, 5])
def test_windows_crop_map_at_a_divisor_rate_equals_1x_clip_loop(step: int) -> None:
    """Resampled to the source rate over `step`, the composition takes the frames 1.x's loop takes, clip by clip."""
    fps = AVI_FPS / step
    model, video = _model(), _video(count=4 * CLIP * step + 2)
    state = _state(model)
    rgb = _rgb(video)
    indices = _one_x_indices(len(rgb), AVI_FPS, fps)
    rows = [_reference(model, rgb[indices[c * CLIP : (c + 1) * CLIP]]) for c in range(len(indices) // CLIP)]
    assert len(rows) == 4
    length = CLIP / fps
    windows = {"length_s": length, "hop_s": None, "tail": "drop", "min_tail_s": length, "align": "frames"}
    [planned] = windows_video.handle(
        windows_video.load({"stub": True}),
        [{"id": "a", "inputs": {"series": wire_form(video)}}],
        {**windows, "backend_params": {}},
    )
    spans = planned["outputs"]["windows"]
    [cut] = crop_video.handle(
        crop_video.load({"stub": True}),
        [{"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}],
        {"pad_s": 0.0, "backend_params": {}},
    )
    clips = [from_wire_form(c) for c in cut["outputs"]["clips"]]
    bound = [c.model_copy(update={"stamp": video_io.stamp(c.source)}) for c in clips if isinstance(c, Video)]
    assert len(bound) == 4
    for row, clip in zip(rows, bound, strict=True):
        [result] = worker.handle(state, [_item(clip)], {**PARAMS, "fps": fps})
        assert numpy.allclose(_vector(result), row, rtol=1e-5, atol=1e-6)
