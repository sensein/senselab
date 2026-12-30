"""The numbers of what the LR-ASD network is given, each as its authors give it: not settings to change."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActiveSpeakerSettings:
    """The numbers of the MFCC features, the face crop, and the lengths a track is scored in.

    The defaults are those of the authors' `Columbia_test.py` at the commit the model file is pinned at.
    """

    sample_rate: int = 16000  # invariant: the rate of the sound the network was trained on
    winlen_s: float = 0.025  # invariant: the authors' call of `python_speech_features.mfcc`
    winstep_s: float = 0.010  # invariant: as `winlen_s`
    numcep: int = 13  # invariant: the width of the network's input
    numfilt: int = 26  # invariant: the default of `python_speech_features.mfcc`
    lowfreq_hz: float = 0.0  # invariant: as `numfilt`
    highfreq_hz: float | None = None  # as `numfilt`: half the sampling rate
    preemphasis: float = 0.97  # invariant: as `numfilt`
    nfft: int = 512  # invariant: the smallest power of two that holds a window of 400 samples
    lifter: int = 22  # invariant: as `numfilt`
    crop_scale: float = 0.40  # invariant: how far the authors grow a face's box, as a part of its half size
    median_kernel: int = 13  # invariant: the detections in the authors' median filter of a box's size and center
    pad_value: int = 110  # invariant: the gray outside the picture
    crop_size: int = 224  # invariant: the side the crop is resized to, in pixels
    center_crop_size: int = 112  # invariant: the side of the middle part the network is given, in pixels
    video_fps: int = 25  # invariant: the pictures a second the network was trained on
    audio_frames_per_second: int = 100  # invariant: from `winstep_s`
    audio_frames_per_video_frame: int = 4  # invariant: the rows of sound the network joins to each picture
    durations_s: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    """The lengths of the pieces a track is scored in; the scores of each length are averaged."""


SETTINGS = ActiveSpeakerSettings()
"""The numbers every call uses."""
