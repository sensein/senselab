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
    from senselab._api.generated import _signal_above_background as above_background
    from senselab._api.generated import _signal_activity as activity
    from senselab._api.generated import _signal_background_level as background_level
    from senselab._api.generated import _signal_changes as changes
    from senselab._api.generated import _signal_channels as channels
    from senselab._api.generated import _signal_concatenate as concatenate
    from senselab._api.generated import _signal_crop as crop
    from senselab._api.generated import _signal_detect_peaks as detect_peaks
    from senselab._api.generated import _signal_envelope as envelope
    from senselab._api.generated import _signal_event_rhythm as event_rhythm
    from senselab._api.generated import _signal_filter as filter
    from senselab._api.generated import _signal_group_embeddings as group_embeddings
    from senselab._api.generated import _signal_impute as impute
    from senselab._api.generated import _signal_loudness as loudness
    from senselab._api.generated import _signal_mask_by_label as mask_by_label
    from senselab._api.generated import _signal_mel_filter_bank as mel_filter_bank
    from senselab._api.generated import _signal_merge_windows as merge_windows
    from senselab._api.generated import _signal_mix as mix
    from senselab._api.generated import _signal_not_requested as not_requested
    from senselab._api.generated import _signal_pad as pad
    from senselab._api.generated import _signal_place as place
    from senselab._api.generated import _signal_qc as qc
    from senselab._api.generated import _signal_reduce as reduce
    from senselab._api.generated import _signal_regularize as regularize
    from senselab._api.generated import _signal_resample as resample
    from senselab._api.generated import _signal_rescale as rescale
    from senselab._api.generated import _signal_segment as segment
    from senselab._api.generated import _signal_select_embeddings as select_embeddings
    from senselab._api.generated import _signal_select_rows as select_rows
    from senselab._api.generated import _signal_spans as spans
    from senselab._api.generated import _signal_spectrogram as spectrogram
    from senselab._api.generated import _signal_spectrum as spectrum
    from senselab._api.generated import _signal_stack as stack
    from senselab._api.generated import _signal_summarize as summarize
    from senselab._api.generated import _signal_synchronize as synchronize
    from senselab._api.generated import _signal_synchrony as synchrony
    from senselab._api.generated import _signal_track_movement as track_movement
    from senselab._api.generated import _signal_windows as windows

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


def __getattr__(name: str) -> Any:
    """Return the generated task class or function `name` of `signal`."""
    return generated_attribute("signal", name)


def __dir__() -> list[str]:
    """Return the module's names and its tasks."""
    return sorted({*globals(), *__all__})
