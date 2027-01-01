"""The `signal.*` tasks, generated from the declarations; do not edit.

Regenerate with `uv run python scripts/generate_task_api.py`.
"""

# ruff: noqa

from typing import TYPE_CHECKING, Any

from senselab._api.namespaces import generated_attribute

__all__ = [
    "AboveBackground",
    "Activity",
    "BackgroundLevel",
    "Changes",
    "Channels",
    "Concatenate",
    "Crop",
    "DetectPeaks",
    "Envelope",
    "EventRhythm",
    "Filter",
    "GroupEmbeddings",
    "Impute",
    "Loudness",
    "MaskByLabel",
    "MelFilterBank",
    "MergeWindows",
    "Mix",
    "NotRequested",
    "Pad",
    "Place",
    "Qc",
    "Reduce",
    "Regularize",
    "Resample",
    "Rescale",
    "Segment",
    "SelectEmbeddings",
    "SelectRows",
    "Spans",
    "Spectrogram",
    "Spectrum",
    "Stack",
    "Summarize",
    "Synchronize",
    "Synchrony",
    "TrackMovement",
    "Windows",
    "above_background",
    "activity",
    "background_level",
    "changes",
    "channels",
    "concatenate",
    "crop",
    "detect_peaks",
    "envelope",
    "event_rhythm",
    "filter",
    "group_embeddings",
    "impute",
    "loudness",
    "mask_by_label",
    "mel_filter_bank",
    "merge_windows",
    "mix",
    "not_requested",
    "pad",
    "place",
    "qc",
    "reduce",
    "regularize",
    "resample",
    "rescale",
    "segment",
    "select_embeddings",
    "select_rows",
    "spans",
    "spectrogram",
    "spectrum",
    "stack",
    "summarize",
    "synchronize",
    "synchrony",
    "track_movement",
    "windows",
]

if TYPE_CHECKING:
    from senselab._api.generated import signal as _namespace

    AboveBackground = _namespace.AboveBackground
    Activity = _namespace.Activity
    BackgroundLevel = _namespace.BackgroundLevel
    Changes = _namespace.Changes
    Channels = _namespace.Channels
    Concatenate = _namespace.Concatenate
    Crop = _namespace.Crop
    DetectPeaks = _namespace.DetectPeaks
    Envelope = _namespace.Envelope
    EventRhythm = _namespace.EventRhythm
    Filter = _namespace.Filter
    GroupEmbeddings = _namespace.GroupEmbeddings
    Impute = _namespace.Impute
    Loudness = _namespace.Loudness
    MaskByLabel = _namespace.MaskByLabel
    MelFilterBank = _namespace.MelFilterBank
    MergeWindows = _namespace.MergeWindows
    Mix = _namespace.Mix
    NotRequested = _namespace.NotRequested
    Pad = _namespace.Pad
    Place = _namespace.Place
    Qc = _namespace.Qc
    Reduce = _namespace.Reduce
    Regularize = _namespace.Regularize
    Resample = _namespace.Resample
    Rescale = _namespace.Rescale
    Segment = _namespace.Segment
    SelectEmbeddings = _namespace.SelectEmbeddings
    SelectRows = _namespace.SelectRows
    Spans = _namespace.Spans
    Spectrogram = _namespace.Spectrogram
    Spectrum = _namespace.Spectrum
    Stack = _namespace.Stack
    Summarize = _namespace.Summarize
    Synchronize = _namespace.Synchronize
    Synchrony = _namespace.Synchrony
    TrackMovement = _namespace.TrackMovement
    Windows = _namespace.Windows
    above_background = _namespace.above_background
    activity = _namespace.activity
    background_level = _namespace.background_level
    changes = _namespace.changes
    channels = _namespace.channels
    concatenate = _namespace.concatenate
    crop = _namespace.crop
    detect_peaks = _namespace.detect_peaks
    envelope = _namespace.envelope
    event_rhythm = _namespace.event_rhythm
    filter = _namespace.filter
    group_embeddings = _namespace.group_embeddings
    impute = _namespace.impute
    loudness = _namespace.loudness
    mask_by_label = _namespace.mask_by_label
    mel_filter_bank = _namespace.mel_filter_bank
    merge_windows = _namespace.merge_windows
    mix = _namespace.mix
    not_requested = _namespace.not_requested
    pad = _namespace.pad
    place = _namespace.place
    qc = _namespace.qc
    reduce = _namespace.reduce
    regularize = _namespace.regularize
    resample = _namespace.resample
    rescale = _namespace.rescale
    segment = _namespace.segment
    select_embeddings = _namespace.select_embeddings
    select_rows = _namespace.select_rows
    spans = _namespace.spans
    spectrogram = _namespace.spectrogram
    spectrum = _namespace.spectrum
    stack = _namespace.stack
    summarize = _namespace.summarize
    synchronize = _namespace.synchronize
    synchrony = _namespace.synchrony
    track_movement = _namespace.track_movement
    windows = _namespace.windows


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `signal`."""
    return generated_attribute("signal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
