"""Worker of backend `opensmile` of `audio.voice_features`: the eGeMAPSv02 functionals, one summary per item.

`load` takes `{"stub": True}` for the stub engine or `{"device": ...}` for openSMILE; `handle` answers one
`intervals@3.0` summary per item, or its typed fault. Imports are stdlib, numpy, `senselab_worker` and `common`;
`opensmile` loads when the engine is built. A functional openSMILE leaves undefined is NaN.
"""

import hashlib
import re
from collections.abc import Sequence
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.voice_features.common import (
    MIN_INPUT_NS,
    State,
    check_init,
    chosen,
    duration_ns,
    intervals_wire,
)
from senselab.item_faults import NOT_REQUESTED, in_seconds, raise_injected, refuse_other_form, wire_audio

WORKER_MODULE = "senselab.audio.tasks.voice_features.opensmile"
HARMONIC = "H"
EGEMAPS_FEATURES: tuple[str, ...] = (
    *(
        f"{lld}_sma3nz_{stat}" if lld.startswith("F0") else f"{lld}_sma3_{stat}"
        for lld in ("F0semitoneFrom27.5Hz", "loudness")
        for stat in (
            "amean",
            "stddevNorm",
            "percentile20.0",
            "percentile50.0",
            "percentile80.0",
            "pctlrange0-2",
            "meanRisingSlope",
            "stddevRisingSlope",
            "meanFallingSlope",
            "stddevFallingSlope",
        )
    ),
    *(
        f"{lld}_sma3_{stat}"
        for lld in ("spectralFlux", "mfcc1", "mfcc2", "mfcc3", "mfcc4")
        for stat in ("amean", "stddevNorm")
    ),
    *(
        f"{lld}_sma3nz_{stat}"
        for lld in (
            "jitterLocal",
            "shimmerLocaldB",
            "HNRdBACF",
            f"logRelF0-{HARMONIC}1-{HARMONIC}2",
            f"logRelF0-{HARMONIC}1-A3",
            "F1frequency",
            "F1bandwidth",
            "F1amplitudeLogRelF0",
            "F2frequency",
            "F2bandwidth",
            "F2amplitudeLogRelF0",
            "F3frequency",
            "F3bandwidth",
            "F3amplitudeLogRelF0",
            "alphaRatioV",
            "hammarbergIndexV",
            "slopeV0-500",
            "slopeV500-1500",
            "spectralFluxV",
            "mfcc1V",
            "mfcc2V",
            "mfcc3V",
            "mfcc4V",
        )
        for stat in ("amean", "stddevNorm")
    ),
    *(
        f"{lld}_sma3nz_amean"
        for lld in ("alphaRatioUV", "hammarbergIndexUV", "slopeUV0-500", "slopeUV500-1500", "spectralFluxUV")
    ),
    "loudnessPeaksPerSec",
    "VoicedSegmentsPerSec",
    "MeanVoicedSegmentLengthSec",
    "StddevVoicedSegmentLengthSec",
    "MeanUnvoicedSegmentLength",
    "StddevUnvoicedSegmentLength",
    "equivalentSoundLevel_dBp",
)
"""The 88 functionals of eGeMAPSv02, in the library's column order."""
_BASE_UNITS = (
    (r"^F0semitone", "semitone"),
    (r"^slope", "dB/Hz"),
    (r"^(jitterLocal|spectralFlux|mfcc|loudness)", "1"),
    (r"^(shimmerLocaldB|HNRdBACF|logRelF0|F\damplitude|alphaRatio|hammarbergIndex|equivalentSoundLevel)", "dB"),
    (r"^F\d(frequency|bandwidth)", "Hz"),
)
_SEGMENT_UNITS = ((r"PerSec$", "1/s"), (r"Length(Sec)?$", "s"))
_RATE_STATS = ("meanRisingSlope", "stddevRisingSlope", "meanFallingSlope", "stddevFallingSlope")


def unit_of(name: str) -> str:
    """Return the unit of eGeMAPS functional `name`.

    Raises:
        ValueError: if no rule gives `name` a unit.
    """
    for pattern, unit in _SEGMENT_UNITS:
        if re.search(pattern, name):
            return unit
    if name.endswith("stddevNorm"):
        return "1"
    for pattern, unit in _BASE_UNITS:
        if re.search(pattern, name):
            return f"{unit}/s" if name.endswith(_RATE_STATS) else unit
    raise ValueError(f"no unit for eGeMAPS functional {name!r}")


UNITS = {name: unit_of(name) for name in EGEMAPS_FEATURES}


class StubEngine:
    """The fake stack's engine: each feature is a finite number derived from the samples and its name."""

    def summary(self, samples: numpy.ndarray, rate: float, features: Sequence[str]) -> list[float]:  # noqa: ARG002
        """Return one finite value per feature."""
        base = samples.astype(numpy.float32).tobytes()
        return [1.0 + int.from_bytes(hashlib.sha256(base + f.encode()).digest()[:4], "big") / 2**32 for f in features]


class OpenSmileEngine:
    """openSMILE's eGeMAPSv02 functionals."""

    def __init__(self) -> None:
        """Build the feature extractor."""
        import opensmile  # noqa: PLC0415 - loads when the engine is built

        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals
        )

    def summary(self, samples: numpy.ndarray, rate: float, features: Sequence[str]) -> list[float]:
        """Return the value of each feature.

        Raises:
            ContentFault: if openSMILE fails on the recording.
        """
        try:
            frame = self.smile.process_signal(samples.astype(numpy.float32), int(rate))
        except Exception as exc:  # noqa: BLE001 - openSMILE raises untyped errors on audio it cannot analyse
            raise ContentFault(f"opensmile failed: {exc}") from exc
        return [v if numpy.isfinite(v := float(frame[name].iloc[0])) else float("nan") for name in features]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: the stub engine under `"stub": True`, else openSMILE.

    Raises:
        ValueError: on an unknown key or a `model`.
        ModuleNotFoundError: if opensmile is not installed.
    """
    return State(StubEngine() if check_init(init, "opensmile") else OpenSmileEngine())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"features": ..., "tracks", "nuclei", "period_marks": <Absent>}}` per item.

    `params` holds the task's `features`; the backend takes no other param and gives no tracks or events.

    Raises:
        ValueError: on a backend param, `output` other than `summary`, or a set `f0_range_hz`, `win_length_s` or
            `hop_length_s`: eGeMAPSv02 fixes its own framing.
        UnsupportedInput: on a feature eGeMAPSv02 does not have.
    """
    if params.get("output", "summary") != "summary":
        raise ValueError("opensmile gives a summary only")
    fixed = sorted(k for k in ("f0_range_hz", "win_length_s", "hop_length_s") if params.get(k) is not None)
    if fixed or params.get("backend_params"):
        raise ValueError(
            f"opensmile takes no {fixed or sorted(params['backend_params'])}: eGeMAPSv02 fixes its framing"
        )
    faults = injected(params)
    features = chosen(params.get("features"), EGEMAPS_FEATURES, "opensmile")
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, rate, clock_id = wire_audio(item["inputs"]["audio"])
            raise_injected(item["id"], faults)
            refuse_other_form("opensmile", samples.shape[0], rate)
            if samples.shape[1] * NS_PER_S < MIN_INPUT_NS * rate:
                raise ContentFault(
                    f"opensmile needs at least {in_seconds(MIN_INPUT_NS)} of audio, "
                    f"got {in_seconds(samples.shape[1] * NS_PER_S / rate)}"
                )
            values = state.engine.summary(samples[0], rate, features)
            length = duration_ns(samples.shape[1], rate)
            results.append(
                {
                    "outputs": {
                        "features": intervals_wire(
                            features, [UNITS[f] for f in features], values, clock_id, length, round(NS_PER_S / rate)
                        ),
                        "tracks": NOT_REQUESTED,
                        "nuclei": NOT_REQUESTED,
                        "period_marks": NOT_REQUESTED,
                    }
                }
            )
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
