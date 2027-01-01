"""Write the 1.x voice features of the synthetic voiced signal as the goldens `audio.voice_features` is compared to.

Usage::

    python benchmarks/voice_features_golden_1x.py CHECKOUT_1X OUT.json [LIBRISPEECH_ARCHIVE COUNT [RANGES.json]]

`CHECKOUT_1X` is a 1.x checkout. Run it in an environment with numpy and praat-parselmouth; the 1.x modules load with
their package imports replaced, so nothing else of 1.x is needed. The signal is `voice_signals.voiced`; with an
archive, the first `COUNT` utterances of a LibriSpeech tarball, their samples written beside their features.
"""

import argparse
import importlib.util
import io
import json
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import numpy

HERE = Path(__file__).resolve().parent
SIGNALS = HERE.parent / "packages/senselab/tests/audio/tasks/voice_features/voice_signals_fixture.py"
PRAAT = "src/senselab/audio/tasks/features_extraction/praat_parselmouth.py"
PHONATION = "src/senselab/audio/tasks/phonation/api.py"
OPENSMILE = "src/senselab/audio/tasks/features_extraction/opensmile.py"
SUMMARY_FLAGS = {"speech_rate": False, "cpp_descriptors": False}
RATE = 16_000
ODD_SAMPLES = 16_021
"""A length that is not a whole number of hops, so Praat's frames sit off the `k * hop` instants."""
HOP_S = 0.005
WINDOW_S = 0.025
EXCURSION_RANGES = {"120 to 330": (75.0, 400.0), "120 to 62": (50.0, 300.0), "220 to 100": (80.0, 550.0)}
"""The explicit f0 range each excursion voice is measured over: wide enough for its excursion."""
HNR_SILENCE_THRESHOLD = 0.1
HNR_PERIODS_PER_WINDOW = 4.5
FORMANT_SETTINGS = {
    "hop_s": HOP_S,
    "max_formants": 5,
    "formant_max_hz": 5000.0,
    "window_s": 0.025,
    "preemphasis_hz": 50.0,
}
RANGE_SETTINGS = {
    "search_floor_hz": 50.0,
    "search_ceiling_hz": 600.0,
    "pitch_floor_divisor": 1.5,
    "pitch_ceiling_quartile_multiplier": 2.5,
    "pitch_pinned_percentile": 95.0,
    "pitch_excursion_multiplier": 1.5,
    "pitch_pinned_octave_ratio": 2.0,
}


def _module(name: str, **attributes: object) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module
    return module


class _Wave(numpy.ndarray):
    """A waveform with the `numpy()` of the 1.x tensor."""

    def numpy(self) -> numpy.ndarray:
        return numpy.asarray(self)


class _Audio:
    def __init__(self, waveform: numpy.ndarray, sampling_rate: int) -> None:
        self.waveform = waveform.view(_Wave)
        self.sampling_rate = sampling_rate


class _Logger:
    def error(self, *args: object) -> None:
        print("1.x logged:", *args, file=sys.stderr)


def _install_stubs() -> None:
    _module("senselab")
    _module("senselab.audio")
    _module("senselab.audio.data_structures", Audio=_Audio)
    _module("senselab.utils")
    _module("senselab.utils.data_structures", logger=_Logger())
    _module("senselab.utils.portable_audio_io", read_audio=None)
    _module(
        "joblib",
        Memory=object,
        Parallel=lambda **_: lambda jobs: [job() for job in jobs],
        delayed=lambda fn: lambda *a, **k: lambda: fn(*a, **k),
    )
    _module("senselab.audio.tasks")
    _module("senselab.audio.tasks.features_extraction")


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _array(values: object) -> str:
    """Return `values` as the hex of their little-endian float64 bytes, so a NaN and every digit survive."""
    return numpy.asarray(values, dtype="<f8").tobytes().hex()


def _reference(
    praat: types.ModuleType, phonation: types.ModuleType, smile: types.ModuleType, samples: numpy.ndarray, rate: int
) -> dict[str, Any]:
    """Return the 1.x summary, eGeMAPS functionals and phonation tracks of `samples`."""
    audio = _Audio(samples[None, :], rate)
    summary = praat.extract_praat_parselmouth_features_from_audios([audio], **SUMMARY_FLAGS)[0]
    floor, ceiling = phonation.derive_f0_range(audio, **RANGE_SETTINGS)
    speech_rate = praat.extract_speech_rate(audio)
    cpp = praat.extract_cpp_descriptors(audio)
    marks = phonation.period_marks(audio, 0.0, samples.size / rate, f0_min_hz=floor, f0_max_hz=ceiling)
    times, f0, strength = phonation.f0_track(audio, f0_min_hz=floor, f0_max_hz=ceiling, hop_s=HOP_S)
    hnr_times, hnr = phonation.hnr_track(
        audio,
        f0_min_hz=floor,
        hop_s=HOP_S,
        silence_threshold=HNR_SILENCE_THRESHOLD,
        periods_per_window=HNR_PERIODS_PER_WINDOW,
    )
    formants = phonation.formant_track(audio, **FORMANT_SETTINGS)
    return {
        "opensmile": [float(v) for v in smile.extract_opensmile_features_from_audios([audio])[0].values()],
        "summary": {k: float(v) for k, v in summary.items()},
        "speech_rate": {k: float(v) for k, v in speech_rate.items()},
        "cpp": {k: float(v) for k, v in cpp.items()},
        "period_marks_range": [floor, ceiling],
        "period_marks": [
            {"time_s": float(mark.time_s), "period_s": float(mark.period_s), "amplitude": float(mark.amplitude)}
            for mark in marks
        ],
        "tracks": {
            "f0_times": _array(times),
            "f0_hz": _array(f0),
            "f0_strength": _array(strength),
            "hnr_times": _array(hnr_times),
            "hnr_db": _array(hnr),
            "formant_times": _array(formants.times_s),
            **{f"f{k + 1}_hz": _array(formants.f_hz[k]) for k in range(4)},
            **{f"b{k + 1}_hz": _array(formants.bandwidth_hz[k]) for k in range(4)},
        },
    }


def _at_range(
    praat: types.ModuleType, phonation: types.ModuleType, audio: _Audio, floor: float, ceiling: float
) -> dict[str, Any]:
    """Return the 1.x pass-2 summary, f0 track and hnr track of `audio` over the f0 range `[floor, ceiling]`."""
    snd = praat.get_sound(audio)
    pitch = praat.extract_pitch_descriptors(snd, floor, ceiling, HOP_S)
    intensity = praat.extract_intensity_descriptors(snd, floor, HOP_S)
    harmonicity = praat.extract_harmonicity_descriptors(snd, floor, HOP_S)
    tilt = praat.extract_slope_tilt(snd, floor, ceiling)
    formants = praat.measure_f1f2_formants_bandwidths(snd, floor, ceiling, HOP_S)
    moments = praat.extract_spectral_moments(snd, floor, ceiling, WINDOW_S, HOP_S)
    summary = {
        "duration": praat.extract_audio_duration(snd)["duration"],
        "mean_f0_hertz": pitch["mean_f0_hertz"],
        "std_f0_hertz": pitch["stdev_f0_hertz"],
        "mean_intensity_db": intensity["mean_db"],
        "std_intensity_db": intensity["std_db"],
        "range_ratio_intensity": intensity["range_db_ratio"],
        "mean_hnr_db": harmonicity["hnr_db_mean"],
        "std_hnr_db": harmonicity["hnr_db_std_dev"],
        **tilt,
        **{f"{s}_f{k}_loc": formants[f"f{k}_{s}"] for k in (1, 2) for s in ("mean", "std")},
        **{f"{s}_b{k}_loc": formants[f"b{k}_{s}"] for k in (1, 2) for s in ("mean", "std")},
        **moments,
        **praat.extract_jitter(snd, floor, ceiling),
        **praat.extract_shimmer(snd, floor, ceiling),
    }
    times, f0, _ = phonation.f0_track(audio, f0_min_hz=floor, f0_max_hz=ceiling, hop_s=HOP_S)
    hnr_times, hnr = phonation.hnr_track(
        audio,
        f0_min_hz=floor,
        hop_s=HOP_S,
        silence_threshold=HNR_SILENCE_THRESHOLD,
        periods_per_window=HNR_PERIODS_PER_WINDOW,
    )
    return {
        "summary": {k: float(v) for k, v in summary.items()},
        "tracks": {
            "f0_times": _array(times),
            "f0_hz": _array(f0),
            "hnr_times": _array(hnr_times),
            "hnr_db": _array(hnr),
        },
    }


def _excursions(praat: types.ModuleType, phonation: types.ModuleType, signals: types.ModuleType) -> dict[str, Any]:
    """Return, for each excursion voice, 1.x's narrowed range and its pass 2 over the explicit `EXCURSION_RANGES`."""
    out = {}
    for name, (floor, ceiling) in EXCURSION_RANGES.items():
        samples = signals.excursion(name)
        narrowed = praat.extract_pitch_values(praat.get_sound(_Audio(samples[None, :], signals.RATE)))
        out[name] = {
            "range": [floor, ceiling],
            "narrowed": {k: float(narrowed[k]) for k in ("pitch_floor", "pitch_ceiling")},
            **_at_range(praat, phonation, _Audio(samples[None, :], signals.RATE), floor, ceiling),
        }
    return out


def _utterances(archive: Path, count: int) -> list[tuple[str, numpy.ndarray]]:
    """Return the first `count` utterances of the LibriSpeech `archive` as `(name, 16 kHz samples)`."""
    import soundfile  # noqa: PLC0415 - only the LibriSpeech mode reads audio files

    found: list[tuple[str, numpy.ndarray]] = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            handle = tar.extractfile(member) if member.name.endswith(".flac") else None
            if handle is None:
                continue
            samples, rate = soundfile.read(io.BytesIO(handle.read()), dtype="float32")
            assert rate == RATE, f"{member.name} is at {rate} Hz"
            found.append((Path(member.name).stem, samples))
            if len(found) == count:
                break
    return found


def main(checkout: Path, out: Path, archive: Path | None = None, count: int = 0, ranges: Path | None = None) -> None:
    """Run the 1.x functions of `checkout` on the signal, or on `count` utterances of `archive`; write `out`.

    With `ranges`, a JSON mapping of utterance name to `[floor, ceiling]`, each utterance also gets 1.x's pass 2 there.
    """
    _install_stubs()
    signals = _load("voice_signals", SIGNALS)
    praat = _load("senselab.audio.tasks.features_extraction.praat_parselmouth", checkout / PRAAT)
    phonation = _load("senselab.audio.tasks.phonation.api", checkout / PHONATION)
    smile = _load("senselab.audio.tasks.features_extraction.opensmile", checkout / OPENSMILE)
    if archive is None:
        voiced = signals.voiced()
        golden = _reference(praat, phonation, smile, voiced, signals.RATE)
        golden["odd"] = _reference(praat, phonation, smile, voiced[:ODD_SAMPLES], signals.RATE)
        golden["excursions"] = _excursions(praat, phonation, signals)
    else:
        given = json.loads(ranges.read_text()) if ranges else {}
        golden = {
            "items": [
                {
                    "id": name,
                    "samples": _array(samples),
                    **_reference(praat, phonation, smile, samples, RATE),
                    **(
                        {"ranged": _at_range(praat, phonation, _Audio(samples[None, :], RATE), *given[name])}
                        if name in given
                        else {}
                    ),
                }
                for name, samples in _utterances(archive, count)
            ]
        }
    out.write_text(json.dumps(golden, indent=1, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("count", type=int, nargs="?", default=0)
    parser.add_argument("ranges", type=Path, nargs="?")
    arguments = parser.parse_args()
    main(arguments.checkout, arguments.out, arguments.archive, arguments.count, arguments.ranges)
