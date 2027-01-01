"""The active-speaker network and input features, against hand-derived values."""

import importlib
import math
from typing import Any

import numpy
import pytest
from senselab.video.tasks.active_speaker import features
from senselab.video.tasks.active_speaker.settings import SETTINGS, ActiveSpeakerSettings

logic = pytest.mark.logic


def _network() -> Any:  # noqa: ANN401 - a module that imports torch
    return importlib.import_module("senselab.video.tasks.active_speaker.network")


def _settings() -> ActiveSpeakerSettings:
    return SETTINGS


@logic
def test_the_settings_hold_the_original_numbers() -> None:
    """They are the MFCC defaults, the crop numbers, 25 fps, and durations 1 to 6."""
    settings = _settings()
    assert (settings.sample_rate, settings.winlen_s, settings.winstep_s) == (16000, 0.025, 0.010)
    assert (settings.numcep, settings.numfilt, settings.nfft) == (13, 26, 512)
    assert (settings.lowfreq_hz, settings.highfreq_hz, settings.preemphasis) == (0.0, None, 0.97)
    assert settings.lifter == 22
    assert (settings.crop_scale, settings.median_kernel, settings.pad_value) == (0.40, 13, 110)
    assert (settings.crop_size, settings.center_crop_size) == (224, 112)
    assert (settings.video_fps, settings.audio_frames_per_second) == (25, 100)
    assert settings.audio_frames_per_video_frame == 4
    assert settings.durations_s == (1, 2, 3, 4, 5, 6)


@logic
def test_frame_signal_rounds_to_samples_and_pads_the_last_frame() -> None:
    """401 samples give two frames of 400, the second starting at sample 160 and zero-padded."""
    frames = features.frame_signal(numpy.arange(401.0), winlen_s=0.025, winstep_s=0.010, sample_rate=16000)
    assert frames.shape == (2, 400)
    numpy.testing.assert_array_equal(frames[0], numpy.arange(400.0))
    numpy.testing.assert_array_equal(frames[1, :241], numpy.arange(160.0, 401.0))
    numpy.testing.assert_array_equal(frames[1, 241:], numpy.zeros(159))


def _expected_mfcc(whole_numbers: numpy.ndarray, settings: ActiveSpeakerSettings) -> numpy.ndarray:
    """The MFCC of `whole_numbers` by direct sums: a matrix DFT and a cosine sum for the DCT.

    `whole_numbers` are the 16-bit values `features.mfcc` gets after scaling float sound
    by `features.INT16_SCALE`; no window is applied, and the first coefficient is the log
    of the sum of the power `|FFT|**2 / nfft`.
    """
    pre = [float(whole_numbers[0])] + [
        float(whole_numbers[i] - settings.preemphasis * whole_numbers[i - 1]) for i in range(1, len(whole_numbers))
    ]
    length = math.floor(settings.winlen_s * settings.sample_rate + 0.5)
    step = math.floor(settings.winstep_s * settings.sample_rate + 0.5)
    num_frames = 1 if len(pre) <= length else math.ceil((len(pre) - length) / step) + 1
    padded = pre + [0.0] * ((num_frames - 1) * step + length - len(pre))
    framed = numpy.array([[padded[i * step + n] for n in range(length)] for i in range(num_frames)])
    ks = numpy.arange(settings.nfft // 2 + 1)[:, None]
    ns = numpy.arange(length)[None, :]
    magnitude = numpy.abs(framed @ numpy.exp(-2j * numpy.pi * ks * ns / settings.nfft).T)
    power = magnitude**2 / settings.nfft
    high = settings.sample_rate / 2 if settings.highfreq_hz is None else settings.highfreq_hz
    mels = numpy.linspace(
        2595 * math.log10(1 + settings.lowfreq_hz / 700), 2595 * math.log10(1 + high / 700), settings.numfilt + 2
    )
    bins = numpy.floor((settings.nfft + 1) * (700 * (10 ** (mels / 2595) - 1)) / settings.sample_rate).astype(int)
    bank = numpy.zeros((settings.numfilt, settings.nfft // 2 + 1))
    for m in range(1, settings.numfilt + 1):
        for k in range(int(bins[m - 1]), int(bins[m])):
            bank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        for k in range(int(bins[m]), int(bins[m + 1])):
            bank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
    bands = numpy.where(power @ bank.T == 0, numpy.finfo(float).eps, power @ bank.T)
    log_bands = numpy.log(bands)
    coeffs = numpy.zeros((num_frames, settings.numcep))
    for k in range(settings.numcep):
        for n in range(settings.numfilt):
            coeffs[:, k] += log_bands[:, n] * math.cos(math.pi * k * (2 * n + 1) / (2 * settings.numfilt))
        coeffs[:, k] *= math.sqrt(1.0 / settings.numfilt) if k == 0 else math.sqrt(2.0 / settings.numfilt)
    coeffs = numpy.asarray(
        coeffs
        * numpy.array(
            [1.0 + (settings.lifter / 2) * math.sin(n * math.pi / settings.lifter) for n in range(settings.numcep)]
        )
    )
    energies = numpy.sum(power, axis=1)
    coeffs[:, 0] = numpy.log(numpy.where(energies == 0, numpy.finfo(float).eps, energies))
    return coeffs


@logic
def test_mfcc_of_a_tone_matches_direct_sums() -> None:
    """A 440 Hz tone for 1000 samples: pre-emphasis, framing, no window, DFT, mel, log, DCT, lifter."""
    whole_numbers = 1000 * numpy.sin(2 * numpy.pi * 440 * numpy.arange(1000) / 16000)
    signal = whole_numbers / features.INT16_SCALE
    numpy.testing.assert_allclose(
        features.mfcc(signal, settings=_settings()), _expected_mfcc(whole_numbers, _settings()), rtol=1e-9, atol=1e-9
    )


@logic
def test_mfcc_of_a_second_of_audio_has_99_frames_of_13() -> None:
    """16,000 samples at 16 kHz give 99 frames of 13 coefficients."""
    signal = numpy.sin(2 * numpy.pi * 440 * numpy.arange(16000) / 16000) * 0.5
    assert features.mfcc(signal, settings=_settings()).shape == (99, 13)


@logic
def test_mfcc_of_float_sound_gives_the_values_of_the_same_whole_numbers() -> None:
    """Float sound divided by `INT16_SCALE` gives the MFCC of the 16-bit whole numbers it came from."""
    whole_numbers = numpy.tile(numpy.array([-32768, -16384, -1, 0, 1, 16384, 32767], dtype=numpy.int16), 200)[:1000]
    numpy.testing.assert_allclose(
        features.mfcc(whole_numbers.astype(numpy.float64) / features.INT16_SCALE, settings=_settings()),
        _expected_mfcc(whole_numbers.astype(numpy.float64), _settings()),
        rtol=1e-9,
        atol=1e-9,
    )


@logic
def test_mfcc_of_silence_uses_eps_for_a_zero_energy() -> None:
    """Silence has power 0, so its first coefficient is `log(eps)`, and every value is finite."""
    coeffs = features.mfcc(numpy.zeros(1000), settings=_settings())
    numpy.testing.assert_allclose(coeffs[:, 0], math.log(numpy.finfo(float).eps))
    assert numpy.isfinite(coeffs).all()


@logic
def test_median_filter_pads_with_zeros_at_the_ends() -> None:
    """Kernel 13 on 0 to 12 pulls the tail to 6, and a short series is pulled to 0."""
    numpy.testing.assert_array_equal(
        features.median_filter(numpy.arange(13.0), kernel_size=13),
        numpy.array([0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6.0]),
    )
    numpy.testing.assert_array_equal(
        features.median_filter(numpy.array([10.0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]), kernel_size=3),
        numpy.array([9, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0.0]),
    )
    numpy.testing.assert_array_equal(features.median_filter(numpy.array([1.0, 2, 3]), kernel_size=13), numpy.zeros(3))


@logic
def test_interpolate_boxes_fills_between_detections() -> None:
    """Detections at frames 0, 2 and 5 give a box for every frame in between, linearly."""
    frames, boxes = features.interpolate_boxes(
        [0, 2, 5], numpy.array([[0, 0, 10, 10], [10, 0, 20, 10], [10, 10, 20, 20]])
    )
    numpy.testing.assert_array_equal(frames, numpy.arange(6))
    numpy.testing.assert_array_equal(boxes[1], [5, 0, 15, 10])
    numpy.testing.assert_allclose(boxes[4], [10, 20 / 3, 20, 50 / 3])


@logic
def test_smoothed_track_with_kernel_one_gives_center_and_half_size() -> None:
    """With a kernel of 1 the center and half size of each box come out as they are."""
    x, y, half = features.smoothed_track(numpy.array([[0.0, 0, 10, 20], [10, 10, 30, 20]]), median_kernel=1)
    numpy.testing.assert_array_equal(
        (x, y, half), (numpy.array([5.0, 20]), numpy.array([10.0, 15]), numpy.array([10.0, 10]))
    )


def _resize_first_value(cut: numpy.ndarray, size: tuple[int, int]) -> numpy.ndarray:
    """A resize stand-in: a field of `size` filled with the first value of the cut."""
    return numpy.full(size[::-1], cut[0, 0])


@logic
def test_crop_face_at_the_edge_is_filled_by_the_padding() -> None:
    """A box centered at (0, 0) cuts a 28 by 28 piece of the padded frame, whose first value is 110."""
    seen: list[tuple[tuple[int, int], tuple[int, int]]] = []

    def resize(cut: numpy.ndarray, size: tuple[int, int]) -> numpy.ndarray:
        seen.append((cut.shape, size))
        return _resize_first_value(cut, size)

    crop = features.crop_face(numpy.full((10, 10), 7.0), (0.0, 0.0), 10.0, settings=_settings(), resize=resize)
    assert seen == [((28, 28), (224, 224))]
    assert crop.shape == (112, 112) and numpy.all(crop == 110.0)


@logic
def test_crop_face_keeps_the_middle_112_of_the_224_resize() -> None:
    """The crop is the resized frame from 56 to 168, in both axes."""
    resized = numpy.arange(224 * 224).reshape(224, 224)
    crop = features.crop_face(
        numpy.zeros((20, 20)), (10.0, 10.0), 5.0, settings=_settings(), resize=lambda cut, size: resized
    )
    numpy.testing.assert_array_equal(crop, resized[56:168, 56:168])


@logic
def test_crop_face_makes_gray_of_rgb() -> None:
    """RGB (100, 50, 0) is gray 59.25, and the interior cut keeps that value."""
    frame = numpy.zeros((10, 10, 3))
    frame[..., 0], frame[..., 1] = 100.0, 50.0
    crop = features.crop_face(frame, (5.0, 5.0), 2.0, settings=_settings(), resize=_resize_first_value)
    numpy.testing.assert_allclose(crop, 59.25)


@logic
def test_crop_track_gives_one_crop_per_frame() -> None:
    """Thirteen frames with one constant box give thirteen crops of 112 by 112."""
    frames = [numpy.full((20, 20), 3.0) for _ in range(13)]
    crops = features.crop_track(
        frames, numpy.tile([5.0, 5, 15, 15], (13, 1)), settings=_settings(), resize=_resize_first_value
    )
    assert crops.shape == (13, 112, 112) and numpy.all(crops == 3.0)


@logic
def test_align_features_cuts_audio_to_four_frames_per_video_frame() -> None:
    """103 audio features and 30 video frames cut to 100 and 25, as the original cuts them."""
    audio, video = features.align_features(numpy.zeros((103, 13)), numpy.zeros((30, 4, 4)), settings=_settings())
    assert audio.shape == (100, 13) and video.shape == (25, 4, 4)
    audio, video = features.align_features(numpy.zeros((96, 13)), numpy.zeros((24, 4, 4)), settings=_settings())
    assert audio.shape == (96, 13) and video.shape == (24, 4, 4)


@logic
def test_align_features_with_fewer_than_four_audio_features_gives_empty_arrays() -> None:
    """Three audio features, less than one video frame of sound, cut to no audio and no video."""
    audio, video = features.align_features(numpy.zeros((3, 13)), numpy.zeros((5, 4, 4)), settings=_settings())
    assert audio.shape == (0, 13) and video.shape == (0, 4, 4)


@logic
def test_average_duration_scores_means_without_rounding() -> None:
    """Six durations are averaged once each, and the mean is not rounded to one decimal."""
    scores = [numpy.array([value, 1.0]) for value in (0.04, 0.05, 0.06, 0.07, 0.08, 0.09)]
    numpy.testing.assert_allclose(features.average_duration_scores(scores, settings=_settings()), [0.065, 1.0])


def _checkpoint(model: Any) -> dict[str, Any]:  # noqa: ANN401 - a torch state dict, built in the test
    """The state dict of `model` in checkpoint names, as `pretrain_AVA.model` holds them."""
    prefixes = {
        "visual_encoder.": "model.visualEncoder.",
        "audio_encoder.": "model.audioEncoder.",
        "fusion.": "model.fusion.",
        "detector.": "model.detector.",
        "head.": "lossAV.FC.",
        "visual_head.": "lossV.FC.",
    }
    state: dict[str, Any] = {}
    for name, tensor in model.state_dict().items():
        for ours, theirs in prefixes.items():
            if name.startswith(ours):
                state[theirs + name[len(ours) :]] = tensor
    assert len(state) == len(model.state_dict())
    return state


def _scored_track(frames: int, size: int = 16) -> numpy.ndarray:
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this helper
    model = _network().ActiveSpeakerNetwork()
    audio = numpy.zeros((4 * frames, 13), dtype=numpy.float32)
    video = numpy.zeros((frames, size, size), dtype=numpy.float32)
    scores = numpy.asarray(_network().score_track(model, audio, video, settings=_settings()))
    assert scores.shape == (frames,) and numpy.isfinite(scores).all()
    return scores


@logic
@pytest.mark.parametrize("frames", [1, 24, 25, 26, 151])
def test_score_track_has_one_score_per_video_frame(frames: int) -> None:
    """Tracks of 1, 24, 25, 26 and 151 frames score one frame at a time, remainders included."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    _scored_track(frames)


@logic
def test_score_track_at_the_original_112_size() -> None:
    """One frame of 112 by 112, with its four audio features, gives one score."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    _scored_track(1, size=112)


@logic
def test_score_track_with_fewer_than_one_video_frame_of_sound_gives_no_scores() -> None:
    """Three audio features for five video frames give no scores."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    scores = _network().score_track(
        _network().ActiveSpeakerNetwork(),
        numpy.zeros((3, 13), dtype=numpy.float32),
        numpy.zeros((5, 16, 16), dtype=numpy.float32),
        settings=_settings(),
    )
    assert scores.shape == (0,)


@logic
def test_score_track_with_sound_shorter_than_picture_gives_one_score_per_whole_video_frame() -> None:
    """100 audio features for 30 video frames give 25 scores, one for each whole video frame."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    scores = _network().score_track(
        _network().ActiveSpeakerNetwork(),
        numpy.zeros((100, 13), dtype=numpy.float32),
        numpy.zeros((30, 16, 16), dtype=numpy.float32),
        settings=_settings(),
    )
    assert scores.shape == (25,) and numpy.isfinite(scores).all()


@logic
def test_score_track_refuses_a_chunk_whose_audio_and_video_do_not_match() -> None:
    """400 audio features for 10 video frames give chunks of 100 for 10, refused, not a torch error."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    with pytest.raises(ValueError, match="expected 4 audio features per video frame"):
        _network().score_track(
            _network().ActiveSpeakerNetwork(),
            numpy.zeros((400, 13), dtype=numpy.float32),
            numpy.zeros((10, 16, 16), dtype=numpy.float32),
            settings=_settings(),
        )


@logic
def test_fill_from_state_dict_fills_every_tensor_once() -> None:
    """A state dict in checkpoint names, with or without `module.`, fills the network."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    model = _network().ActiveSpeakerNetwork()
    filled = _network().fill_from_state_dict(model, _checkpoint(model))
    assert filled is model
    for name, tensor in model.state_dict().items():
        assert tensor is not None
    prefixed = {f"module.{name}": tensor for name, tensor in _checkpoint(model).items()}
    _network().fill_from_state_dict(_network().ActiveSpeakerNetwork(), prefixed)


@logic
def test_fill_from_state_dict_refuses_a_missing_tensor() -> None:
    """Deleting `lossAV.FC.bias` is refused, naming it."""
    torch = pytest.importorskip("torch")  # noqa: F841 - the importorskip guard of this test
    model = _network().ActiveSpeakerNetwork()
    state = _checkpoint(model)
    del state["lossAV.FC.bias"]
    with pytest.raises(ValueError, match="lossAV.FC.bias"):
        _network().fill_from_state_dict(model, state)


@logic
def test_fill_from_state_dict_refuses_an_extra_tensor() -> None:
    """An added tensor is refused, naming it."""
    torch = pytest.importorskip("torch")
    model = _network().ActiveSpeakerNetwork()
    state = _checkpoint(model) | {"model.bogus.weight": torch.zeros(1)}
    with pytest.raises(ValueError, match="model.bogus.weight"):
        _network().fill_from_state_dict(model, state)


@logic
def test_the_resize_is_torchs_bilinear_one_without_antialiasing() -> None:
    """Larger, smaller, and one-pixel images give torch's bytes, or one off where a value is halfway."""
    torch = pytest.importorskip("torch")
    rng = numpy.random.default_rng(0)
    for height, width in ((37, 53), (300, 260), (224, 224), (1, 5)):
        cut = rng.integers(0, 256, (height, width)).astype(numpy.uint8)
        made = features.resize(cut, (224, 224))
        wanted = torch.nn.functional.interpolate(
            torch.from_numpy(cut.astype(numpy.float64))[None, None], size=(224, 224), mode="bilinear"
        )
        assert made.shape == (224, 224) and numpy.abs(made - wanted[0, 0].numpy()).max() <= 0.5 + 1e-6
