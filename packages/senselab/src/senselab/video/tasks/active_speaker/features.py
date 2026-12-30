"""The input features of the active-speaker model, in numpy only.

The MFCC features are those of `python_speech_features.mfcc` as the original evaluation
call sets them, written out here because that package is not a dependency. The face crop
is that of the original `crop_video` and `evaluate_network`: boxes filled in between
detections, size and center median filtered, padded, resized to 224 and cut to the middle
112, in gray. The resize is a callable given by the caller, so this module needs no image
library.
"""

import math
from collections.abc import Callable, Sequence

import numpy

from senselab.video.tasks.active_speaker.settings import ActiveSpeakerSettings

Resize = Callable[[numpy.ndarray, tuple[int, int]], numpy.ndarray]
"""Resize an image to `(width, height)`, as `cv2.resize` is called in the original."""

INT16_SCALE = 32768
"""The factor that takes senselab float sound, -1 to 1, to the 16-bit whole numbers read by `wavfile`."""


def preemphasis(signal: numpy.ndarray, *, coefficient: float) -> numpy.ndarray:
    """Return `signal` with its higher frequencies emphasized, as `python_speech_features` does.

    The first sample is kept as it is, and each later sample is less `coefficient` times the
    one before it. The original default is `coefficient=0.97`.
    """
    values = numpy.asarray(signal, dtype=numpy.float64)
    if values.size == 0:
        raise ValueError("audio has no samples")
    return numpy.append(values[0], values[1:] - coefficient * values[:-1])


def frame_signal(signal: numpy.ndarray, *, winlen_s: float, winstep_s: float, sample_rate: int) -> numpy.ndarray:
    """Return `signal` cut into frames of `winlen_s`, each `winstep_s` after the last.

    The frame length and step are `math.floor(seconds * sample_rate + 0.5)`, rounding half
    up. A signal no longer than one frame gives one frame; otherwise the frames are
    `ceil((len(signal) - frame_length) / frame_step) + 1`, and the signal is zero-padded to
    the length of the last frame. The original defaults are `winlen_s=0.025`,
    `winstep_s=0.010` and `sample_rate=16000`.
    """
    frame_length = math.floor(winlen_s * sample_rate + 0.5)
    frame_step = math.floor(winstep_s * sample_rate + 0.5)
    if frame_length < 1 or frame_step < 1:
        raise ValueError(f"winlen_s and winstep_s give a frame of {frame_length} and a step of {frame_step}")
    values = numpy.asarray(signal, dtype=numpy.float64)
    if values.size <= frame_length:
        num_frames = 1
    else:
        num_frames = int(math.ceil((1.0 * values.size - frame_length) / frame_step)) + 1
    padded = numpy.zeros((num_frames - 1) * frame_step + frame_length)
    padded[: values.size] = values
    return numpy.array([padded[n * frame_step : n * frame_step + frame_length] for n in range(num_frames)])


def mel_filter_bank(
    sample_rate: int, nfft: int, *, numfilt: int, lowfreq_hz: float, highfreq_hz: float | None
) -> numpy.ndarray:
    """Return the triangular mel filter bank `(numfilt, nfft // 2 + 1)`, as `python_speech_features` does.

    The edges are uniform in mel, `2595 * log10(1 + frequency / 700)`, from `lowfreq_hz` to
    `highfreq_hz`, or to `sample_rate / 2` when `highfreq_hz` is None. Each edge is placed at
    bin `floor((nfft + 1) * frequency / sample_rate)`, and each filter rises linearly in bin
    index from its left edge to its center and falls to its right edge. The original defaults
    are `numfilt=26`, `lowfreq_hz=0` and `highfreq_hz=None`.
    """
    highfreq = sample_rate / 2 if highfreq_hz is None else highfreq_hz
    low_mel = 2595 * math.log10(1 + lowfreq_hz / 700)
    high_mel = 2595 * math.log10(1 + highfreq / 700)
    edges_hz = 700 * (10 ** (numpy.linspace(low_mel, high_mel, numfilt + 2) / 2595) - 1)
    bins = numpy.floor((nfft + 1) * edges_hz / sample_rate)
    bank = numpy.zeros((numfilt, nfft // 2 + 1))
    for m in range(1, numfilt + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        for k in range(left, center):
            bank[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            bank[m - 1, k] = (right - k) / (right - center)
    return bank


def _dct_ii_ortho(values: numpy.ndarray, *, n_coeffs: int) -> numpy.ndarray:
    """Return the first `n_coeffs` DCT-II coefficients of `values` along its last axis, orthonormal.

    The coefficient `k` is the sum over `n` of `values[..., n] * cos(pi * k * (2n + 1) /
    (2N))`, scaled by `sqrt(1 / N)` for `k == 0` and by `sqrt(2 / N)` otherwise.
    """
    length = values.shape[-1]
    if n_coeffs > length:
        raise ValueError(f"{n_coeffs} coefficients from {length} values")
    k = numpy.arange(n_coeffs)[:, None]
    n = numpy.arange(length)[None, :]
    basis = numpy.cos(numpy.pi * k * (2 * n + 1) / (2 * length))
    scale = numpy.where(k[:, 0] == 0, numpy.sqrt(1.0 / length), numpy.sqrt(2.0 / length))[:, None]
    return numpy.asarray(values @ (basis * scale).T)


def lifter(num_ceps: int, *, coefficient: int) -> numpy.ndarray:
    """Return the lifter of `num_ceps` coefficients: `1 + (coefficient / 2) * sin(n * pi / coefficient)`.

    The original default is `coefficient=22`, independent of `num_ceps`.
    """
    return numpy.array([1.0 + (coefficient / 2) * numpy.sin(n * numpy.pi / coefficient) for n in range(num_ceps)])


def mfcc(audio: numpy.ndarray, *, settings: ActiveSpeakerSettings) -> numpy.ndarray:
    """Return the `settings.numcep` MFCC coefficients of `audio` `(frames, numcep)`, float64.

    `audio` is senselab float sound from -1 to 1. It is multiplied by `INT16_SCALE`
    first, so pre-emphasis and the logs work on the 16-bit whole numbers that
    `wavfile.read` gives the original. This is `python_speech_features.mfcc` as the
    original evaluation calls it, `mfcc(audio, 16000, numcep=13, winlen=0.025,
    winstep=0.010)`, with every other choice that function's default: pre-emphasis `0.97`;
    framing with the length and step rounded half up to samples and zero padding for the
    last frame; no window, a window of ones; an FFT of `nfft=512`, the first power of two
    that holds a 400-sample frame; 26 mel filters from 0 Hz to Nyquist; the natural log of
    the filter-bank energies, with a zero energy replaced by `numpy.finfo(float).eps`; a
    DCT of type 2 with orthonormal norm, keeping the first `numcep` coefficients;
    liftering with `L=22`; and, since `appendEnergy=True`, the first coefficient replaced
    by the log of the sum of the power `|FFT|**2 / nfft` of the frame, with an energy of 0
    replaced by `numpy.finfo(float).eps`.
    """
    signal = preemphasis(numpy.asarray(audio, dtype=numpy.float64) * INT16_SCALE, coefficient=settings.preemphasis)
    frames = frame_signal(
        signal, winlen_s=settings.winlen_s, winstep_s=settings.winstep_s, sample_rate=settings.sample_rate
    )
    magnitude = numpy.absolute(numpy.fft.rfft(frames, settings.nfft))
    power = magnitude**2 / settings.nfft
    bank = mel_filter_bank(
        settings.sample_rate,
        settings.nfft,
        numfilt=settings.numfilt,
        lowfreq_hz=settings.lowfreq_hz,
        highfreq_hz=settings.highfreq_hz,
    )
    bands = power @ bank.T
    bands = numpy.where(bands == 0, numpy.finfo(float).eps, bands)
    coeffs = numpy.asarray(_dct_ii_ortho(numpy.log(bands), n_coeffs=settings.numcep))
    coeffs = numpy.asarray(coeffs * lifter(settings.numcep, coefficient=settings.lifter))
    energies = numpy.sum(power, axis=1)
    coeffs[:, 0] = numpy.log(numpy.where(energies == 0, numpy.finfo(float).eps, energies))
    return coeffs


def median_filter(values: numpy.ndarray, *, kernel_size: int) -> numpy.ndarray:
    """Return the median of each window of `kernel_size` of `values`, zero-padded at the ends.

    Each end is padded with `kernel_size // 2` zeros, as `scipy.signal.medfilt` does, so a
    short series is pulled toward 0 at its ends. `kernel_size` must be odd and at least 1.
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"median kernel {kernel_size} is not odd and at least 1")
    padded = numpy.pad(numpy.asarray(values, dtype=numpy.float64), kernel_size // 2, constant_values=0.0)
    windows = numpy.lib.stride_tricks.sliding_window_view(padded, kernel_size)
    return numpy.asarray(numpy.median(windows, axis=1))


def _box_array(boxes: numpy.ndarray, kind: str) -> numpy.ndarray:
    """Return `boxes` as float64 `(rows, 4)`, refusing another shape."""
    arrays = numpy.asarray(boxes, dtype=numpy.float64)
    if arrays.ndim != 2 or arrays.shape[1] != 4:  # noqa: PLR2004 - a box is x1, y1, x2, y2
        raise ValueError(f"boxes must have shape ({kind}, 4), got {arrays.shape}")
    return arrays


def interpolate_boxes(detected_frames: Sequence[int], boxes: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return a box for every frame from the first to the last detection, filled in linearly.

    `boxes` are `(x1, y1, x2, y2)` for the frames of `detected_frames`, in increasing order.
    Each coordinate is interpolated linearly between detections, as the original
    `interp1d` call does, and the result is `(frame indices, boxes)` of float64.
    """
    if len(detected_frames) == 0 or len(detected_frames) != len(boxes):
        raise ValueError("detected_frames and boxes must hold the same number of detections, at least one")
    arrays = _box_array(boxes, "detections")
    frames = numpy.arange(int(detected_frames[0]), int(detected_frames[-1]) + 1)
    filled = numpy.column_stack([numpy.interp(frames, detected_frames, arrays[:, column]) for column in range(4)])
    return frames, filled


def smoothed_track(boxes: numpy.ndarray, *, median_kernel: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the median-filtered center and half size of each box in `boxes` `(frames, 4)`.

    The center is `((x1 + x2) / 2, (y1 + y2) / 2)` and the half size is
    `max(y2 - y1, x2 - x1) / 2`; each of the three series is median filtered with
    `median_kernel`. The result is `(x centers, y centers, half sizes)`.
    """
    arrays = _box_array(boxes, "frames")
    x = median_filter((arrays[:, 0] + arrays[:, 2]) / 2, kernel_size=median_kernel)
    y = median_filter((arrays[:, 1] + arrays[:, 3]) / 2, kernel_size=median_kernel)
    half = median_filter(
        numpy.maximum(arrays[:, 3] - arrays[:, 1], arrays[:, 2] - arrays[:, 0]) / 2, kernel_size=median_kernel
    )
    return x, y, half


def _gray(frame: numpy.ndarray) -> numpy.ndarray:
    """Return `frame` as gray: itself when single channel, else its RGB luma.

    The RGB weights are 0.299, 0.587 and 0.114, as `cv2.COLOR_BGR2GRAY` gives for a BGR
    frame read in RGB order.
    """
    values = numpy.asarray(frame, dtype=numpy.float64)
    if values.ndim == 2:  # noqa: PLR2004 - a gray frame has height and width only
        return values
    if values.ndim == 3 and values.shape[2] == 3:  # noqa: PLR2004 - an RGB frame has three channels
        return 0.299 * values[..., 0] + 0.587 * values[..., 1] + 0.114 * values[..., 2]
    raise ValueError(f"a frame must be gray or RGB, got shape {values.shape}")


def resize(cut: numpy.ndarray, size: tuple[int, int]) -> numpy.ndarray:
    """Return the gray image `cut` at the `(width, height)` of `size`: bilinear, without antialiasing, in bytes.

    It is `cv2.resize`'s default, up to rounding.
    """
    held = numpy.asarray(cut, dtype=numpy.float64)
    for axis, wanted in ((0, size[1]), (1, size[0])):
        length = held.shape[axis]
        at = numpy.clip((numpy.arange(wanted) + 0.5) * length / wanted - 0.5, 0, length - 1)
        low = numpy.floor(at).astype(numpy.int64)
        share = (at - low).reshape((-1, 1) if axis == 0 else (1, -1))
        held = held.take(low, axis) * (1 - share) + held.take(numpy.minimum(low + 1, length - 1), axis) * share
    return numpy.rint(numpy.clip(held, 0, 255)).astype(numpy.uint8)


def crop_face(
    frame: numpy.ndarray,
    center: tuple[float, float],
    half_size: float,
    *,
    settings: ActiveSpeakerSettings,
    resize: Resize,
) -> numpy.ndarray:
    """Return the face crop of `frame` at `center` `(x, y)` with half size `half_size`.

    The frame is taken in gray, padded by `int(half_size * (1 + 2 * crop_scale))` with
    `pad_value`, and cut as the original `crop_video` cuts it: from `y - half_size` to
    `y + half_size * (1 + 2 * crop_scale)` in rows and from `x - half_size * (1 + crop_scale)`
    to `x + half_size * (1 + crop_scale)` in columns, in the padded frame. The cut is
    resized to `(crop_size, crop_size)` with `resize` and the middle `center_crop_size`
    square is kept. A box at the edge of the picture is filled by the padding.
    """
    bsi = int(half_size * (1 + 2 * settings.crop_scale))
    padded = numpy.pad(_gray(frame), bsi, mode="constant", constant_values=settings.pad_value)
    top = int(center[1] + bsi - half_size)
    bottom = int(center[1] + bsi + half_size * (1 + 2 * settings.crop_scale))
    left = int(center[0] + bsi - half_size * (1 + settings.crop_scale))
    right = int(center[0] + bsi + half_size * (1 + settings.crop_scale))
    cut = padded[top:bottom, left:right]
    resized = resize(cut, (settings.crop_size, settings.crop_size))
    start = settings.crop_size // 2 - settings.center_crop_size // 2
    return resized[start : start + settings.center_crop_size, start : start + settings.center_crop_size]


def crop_track(
    frames: Sequence[numpy.ndarray],
    boxes: numpy.ndarray,
    *,
    settings: ActiveSpeakerSettings,
    resize: Resize,
) -> numpy.ndarray:
    """Return one gray crop per frame of `frames`, for the per-frame `boxes` `(frames, 4)`.

    The size and center of each box are median filtered with `settings.median_kernel`, as
    in `crop_video`, and each crop is made with `crop_face`. The result has shape
    `(len(frames), center_crop_size, center_crop_size)`.
    """
    if len(frames) != len(boxes):
        raise ValueError(f"{len(frames)} frames for {len(boxes)} boxes")
    x, y, half = smoothed_track(boxes, median_kernel=settings.median_kernel)
    return numpy.stack(
        [
            crop_face(frame, (float(x[i]), float(y[i])), float(half[i]), settings=settings, resize=resize)
            for i, frame in enumerate(frames)
        ]
    )


def align_features(
    audio_features: numpy.ndarray, video_features: numpy.ndarray, *, settings: ActiveSpeakerSettings
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the audio and video features cut to the length the original evaluation uses.

    The length is `min((n_audio - n_audio % audio_frames_per_video_frame) /
    audio_frames_per_second, n_video)`: seconds from the audio, compared with the number
    of video frames, as the original compares them. The cuts are
    `math.floor(length * rate + 0.5)`, rounding half up. A track with fewer than
    `audio_frames_per_video_frame` audio features gives two empty arrays. When the audio
    is the limiting side, the result holds `audio_frames_per_video_frame` audio features
    for each video frame kept, so a track whose sound is shorter than its picture keeps
    only as many video frames as its sound covers in whole video frames.
    """
    if len(audio_features) == 0 or len(video_features) == 0:
        raise ValueError("audio and video features must both be non-empty")
    length = min(
        (len(audio_features) - len(audio_features) % settings.audio_frames_per_video_frame)
        / settings.audio_frames_per_second,
        len(video_features),
    )
    return (
        audio_features[: math.floor(length * settings.audio_frames_per_second + 0.5)],
        video_features[: math.floor(length * settings.video_fps + 0.5)],
    )


def average_duration_scores(scores: Sequence[numpy.ndarray], *, settings: ActiveSpeakerSettings) -> numpy.ndarray:
    """Return the mean over the durations of `settings.durations_s` of `scores`, one per duration.

    Each entry of `scores` is the score of every frame of one duration, in the order of
    `settings.durations_s`, and the result has one score per frame. The original averages
    over the durations 1 to 6 seconds, each once, and then rounds to one decimal; the
    rounding is left out here, so the result is the unrounded mean.
    """
    if len(scores) != len(settings.durations_s):
        raise ValueError(f"{len(scores)} score arrays for {len(settings.durations_s)} durations")
    arrays = [numpy.asarray(score, dtype=numpy.float64) for score in scores]
    if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1:
        raise ValueError("each score array must be one-dimensional, of the same length")
    return numpy.mean(numpy.array(arrays), axis=0)
