"""The pitch trackers under test, each built once by `build(name, device, settings)` and called per recording.

A tracker maps 16 kHz mono float32 samples to a `Track`: frame times, f0 in Hz, the voicing decision and, where the
method has one, its voicing confidence. Times are each library's own frame times.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy

PENN_REPO = "maxrmorrison/fcnf0-plus-plus"
PENN_REVISION = "74911e26f43ad38790a42592e77f9d8be0a5dd1c"
PENN_FILE = "fcnf0++.pt"


@dataclass(frozen=True)
class Track:
    """A tracker's output at its own frames."""

    times: numpy.ndarray
    f0: numpy.ndarray
    voiced: numpy.ndarray
    confidence: numpy.ndarray


Tracker = Callable[[numpy.ndarray], Track]


@dataclass(frozen=True)
class Spec:
    """A tracker's identity: how it is built, where it runs and its licence."""

    build: Callable[[str, Mapping[str, Any]], tuple[Tracker, dict[str, str]]]
    devices: tuple[str, ...]
    licence: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _praat_track(pitch: Any) -> Track:  # noqa: ANN401 - a parselmouth Pitch
    f0 = numpy.asarray(pitch.selected_array["frequency"], dtype=numpy.float64)
    nan = numpy.full(f0.size, numpy.nan)
    return Track(numpy.asarray(pitch.xs(), dtype=numpy.float64), f0, f0 > 0, nan)


def narrowed_range(
    voiced: numpy.ndarray, narrow: Mapping[str, float], floor: float, ceiling: float
) -> tuple[float, float, bool]:
    """1.x `extract_pitch_values`: the narrowed range of the wide pass's voiced frames, and whether it fell back."""
    low, upper_quartile, high = numpy.percentile(
        voiced, [narrow["floor_percentile"], narrow["ceiling_quartile"], narrow["pinned_percentile"]]
    )
    if float(high) < narrow["pinned_octave_ratio"] * floor:
        return floor, ceiling, True
    return (
        max(floor, float(low) / narrow["floor_divisor"]),
        min(
            ceiling,
            max(
                float(upper_quartile) * narrow["ceiling_quartile_multiplier"],
                float(high) * narrow["excursion_multiplier"],
            ),
        ),
        False,
    )


def widened_range(
    voiced: numpy.ndarray, settings: Mapping[str, Any], extremes: tuple[float, float]
) -> tuple[float, float]:
    """2.x `derive_range`: the 1.x range widened to `extremes` with the margin to spare, inside the search range."""
    floor, ceiling = float(settings["search"]["floor_hz"]), float(settings["search"]["ceiling_hz"])
    low, high, fell_back = narrowed_range(voiced, settings["praat"]["narrow"], floor, ceiling)
    if fell_back:
        return low, high
    margin = float(settings["praat"]["widen_margin"])
    return max(floor, min(low, extremes[0] / margin)), min(ceiling, max(high, extremes[1] * margin))


def _range_rule(rule: str, settings: Mapping[str, Any]) -> Callable[[numpy.ndarray], tuple[float, float]]:
    search = settings["search"]
    floor, ceiling = float(search["floor_hz"]), float(search["ceiling_hz"])
    if rule == "narrow":
        return lambda v: narrowed_range(v, settings["praat"]["narrow"], floor, ceiling)[:2]
    if rule == "minmax":
        return lambda v: widened_range(v, settings, (float(v.min()), float(v.max())))
    percentiles = settings["praat"]["robust_percentiles"]
    return lambda v: widened_range(v, settings, tuple(float(x) for x in numpy.percentile(v, percentiles)))


def _praat_two_pass(rule: str) -> Callable[[str, Mapping[str, Any]], tuple[Tracker, dict[str, str]]]:
    """Wide autocorrelation pass over the search range, then an autocorrelation pass over the range `rule` derives."""

    def build(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
        import parselmouth

        search, step = settings["search"], float(settings["praat"]["time_step_s"])
        rate = float(settings["audio"]["rate_hz"])
        derive = _range_rule(rule, settings)

        def track(samples: numpy.ndarray) -> Track:
            snd = parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=rate)
            wide = snd.to_pitch_ac(time_step=step, pitch_floor=search["floor_hz"], pitch_ceiling=search["ceiling_hz"])
            voiced = wide.selected_array["frequency"]
            voiced = voiced[voiced > 0]
            if voiced.size == 0:
                return _praat_track(wide)
            floor, ceiling = derive(voiced)
            return _praat_track(snd.to_pitch_ac(time_step=step, pitch_floor=floor, pitch_ceiling=ceiling))

        return track, {"parselmouth": parselmouth.VERSION, "praat": parselmouth.PRAAT_VERSION}

    return build


def _praat_one_pass(
    method: str, floor_key: str, octave_jump_cost: float | None = None
) -> Callable[[str, Mapping[str, Any]], tuple[Tracker, dict[str, str]]]:
    """One Praat pass (`ac` or `cc`) from `search[floor_key]` to the search ceiling."""

    def build(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
        import parselmouth

        search, praat = settings["search"], settings["praat"]
        rate = float(settings["audio"]["rate_hz"])
        kwargs = {
            "time_step": float(praat["time_step_s"]),
            "pitch_floor": float(search[floor_key]),
            "pitch_ceiling": float(search["ceiling_hz"]),
            "octave_jump_cost": float(praat["octave_jump_cost"] if octave_jump_cost is None else octave_jump_cost),
        }

        def track(samples: numpy.ndarray) -> Track:
            snd = parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=rate)
            return _praat_track(getattr(snd, f"to_pitch_{method}")(**kwargs))

        return track, {"parselmouth": parselmouth.VERSION, "praat": parselmouth.PRAAT_VERSION}

    return build


def lx_track(samples: numpy.ndarray, rate: int, settings: Mapping[str, Any]) -> Track:
    """Praat autocorrelation on the laryngograph channel at its own rate; locates the reference frame times."""
    import parselmouth

    snd = parselmouth.Sound(samples.astype(numpy.float64), sampling_frequency=float(rate))
    search = settings["search"]
    return _praat_track(
        snd.to_pitch_ac(
            time_step=float(settings["praat"]["lx_time_step_s"]),
            pitch_floor=float(search["floor_hz"]),
            pitch_ceiling=float(search["ceiling_hz"]),
        )
    )


def _pyin(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
    import librosa

    rate, hop = int(settings["audio"]["rate_hz"]), round(settings["audio"]["hop_s"] * settings["audio"]["rate_hz"])
    search = settings["search"]
    # Two periods of the search floor must fit the frame: the next power of two above 2 * rate / floor.
    frame = int(2 ** numpy.ceil(numpy.log2(2 * rate / search["floor_hz"])))

    def track(samples: numpy.ndarray) -> Track:
        f0, voiced, prob = librosa.pyin(
            samples,
            fmin=search["floor_hz"],
            fmax=search["ceiling_hz"],
            sr=rate,
            frame_length=frame,
            hop_length=hop,
            center=True,
            fill_na=None,
        )
        times = librosa.times_like(f0, sr=rate, hop_length=hop)
        return Track(times, f0.astype(numpy.float64), voiced.astype(bool), prob.astype(numpy.float64))

    return track, {"librosa": librosa.__version__, "pyin_frame_length": str(frame)}


def _torch_threads() -> dict[str, str]:
    import torch

    return {"torch": torch.__version__, "torch_threads": str(torch.get_num_threads())}


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def _crepe(model: str) -> Callable[[str, Mapping[str, Any]], tuple[Tracker, dict[str, str]]]:
    def build(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
        import torch
        import torchcrepe

        rate, hop = int(settings["audio"]["rate_hz"]), round(settings["audio"]["hop_s"] * settings["audio"]["rate_hz"])
        voicing, search = settings["voicing"], settings["search"]

        def track(samples: numpy.ndarray) -> Track:
            audio = torch.from_numpy(samples)[None]
            pitch, periodicity = torchcrepe.predict(
                audio,
                rate,
                hop_length=hop,
                fmin=search["floor_hz"],
                fmax=search["ceiling_hz"],
                model=model,
                return_periodicity=True,
                batch_size=int(settings["neural"]["batch_frames"][device]),
                device=device,
                pad=True,
            )
            periodicity = torchcrepe.filter.median(periodicity, int(voicing["crepe_median_frames"]))
            _sync(device)
            f0 = pitch[0].cpu().numpy().astype(numpy.float64)
            conf = periodicity[0].cpu().numpy().astype(numpy.float64)
            return Track(numpy.arange(f0.size) * hop / rate, f0, conf >= voicing["crepe_periodicity"], conf)

        weights = Path(torchcrepe.__file__).parent / "assets" / f"{model}.pth"
        return track, {"torchcrepe_weights_sha256": _sha256(weights), **_torch_threads()}

    return build


def _penn(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
    import huggingface_hub
    import penn
    import torch

    checkpoint = Path(huggingface_hub.hf_hub_download(PENN_REPO, PENN_FILE, revision=PENN_REVISION))
    rate, hop_s = int(settings["audio"]["rate_hz"]), float(settings["audio"]["hop_s"])
    search, threshold = settings["search"], float(settings["voicing"]["penn_periodicity"])
    gpu = 0 if device == "cuda" else None

    def track(samples: numpy.ndarray) -> Track:
        pitch, periodicity = penn.from_audio(
            torch.from_numpy(samples)[None],
            rate,
            hopsize=hop_s,
            fmin=search["floor_hz"],
            fmax=search["ceiling_hz"],
            checkpoint=checkpoint,
            batch_size=int(settings["neural"]["batch_frames"][device]),
            center="zero",
            gpu=gpu,
        )
        _sync(device)
        f0 = pitch[0].cpu().numpy().astype(numpy.float64)
        conf = periodicity[0].cpu().numpy().astype(numpy.float64)
        return Track(numpy.arange(f0.size) * hop_s, f0, conf >= threshold, conf)

    return track, {
        "penn": penn.__version__ if hasattr(penn, "__version__") else "see requirements.txt",
        "penn_checkpoint": f"{PENN_REPO}@{PENN_REVISION}/{PENN_FILE}",
        "penn_checkpoint_sha256": _sha256(checkpoint),
        **_torch_threads(),
    }


def _swiftf0(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
    import os

    import swift_f0

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    detector = swift_f0.SwiftF0(threads=threads)
    rate, search = int(settings["audio"]["rate_hz"]), settings["search"]
    threshold = float(settings["voicing"]["swiftf0_confidence"])
    model = Path(swift_f0.__file__).parent / "model.onnx"

    def track(samples: numpy.ndarray) -> Track:
        result = detector.detect(samples, rate, fmin=search["floor_hz"], fmax=search["ceiling_hz"])
        conf = numpy.asarray(result.confidence, dtype=numpy.float64)
        times = numpy.asarray(result.timestamps, dtype=numpy.float64)
        return Track(times, numpy.asarray(result.pitch_hz, dtype=numpy.float64), conf >= threshold, conf)

    return track, {"swift_f0_model_sha256": _sha256(model), "onnxruntime_threads": str(threads)}


def _fcpe(device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
    import torch
    import torchfcpe

    model = torchfcpe.spawn_bundled_infer_model(device=device)
    rate, threshold = int(settings["audio"]["rate_hz"]), float(settings["voicing"]["fcpe_threshold"])
    hop = int(model.get_hop_size()) * rate / int(model.get_model_sr())

    def track(samples: numpy.ndarray) -> Track:
        """The local-argmax f0 of every frame; voiced where the peak of the latent exceeds the threshold."""
        with torch.no_grad():
            mel = model.wav2mel(torch.from_numpy(samples)[None, :, None].to(model.tensor_device_marker.device), rate)
            latent = model.model(mel)
            cents = model.model.latent2cents_local_decoder(latent, mask=False)
            f0 = model.model.cent_to_f0(cents)[0, :, 0]
            conf = latent.max(dim=-1).values[0]
        _sync(device)
        f0, conf = (x.cpu().numpy().astype(numpy.float64) for x in (f0, conf))
        times = numpy.arange(f0.size) * hop / rate
        return Track(times, f0, conf > threshold, conf)

    weights = Path(torchfcpe.__file__).parent / "assets" / "fcpe_c_v001.pt"
    return track, {"torchfcpe_weights_sha256": _sha256(weights), **_torch_threads()}


TRACKERS: dict[str, Spec] = {
    "praat_1x": Spec(_praat_two_pass("narrow"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_wide": Spec(_praat_one_pass("ac", "floor_hz"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_default": Spec(_praat_one_pass("ac", "praat_default_floor_hz"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_minmax_m1.2": Spec(_praat_two_pass("minmax"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_p1p99_m1.2": Spec(_praat_two_pass("robust"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_wide_ojc0.7": Spec(_praat_one_pass("ac", "floor_hz", 0.7), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_wide_ojc1.0": Spec(_praat_one_pass("ac", "floor_hz", 1.0), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "praat_cc_wide": Spec(_praat_one_pass("cc", "floor_hz"), ("cpu",), "GPL-3.0 (parselmouth, Praat)"),
    "pyin": Spec(_pyin, ("cpu",), "ISC (librosa)"),
    "crepe_full": Spec(_crepe("full"), ("cpu", "cuda"), "MIT (torchcrepe; CREPE weights MIT)"),
    "crepe_tiny": Spec(_crepe("tiny"), ("cpu", "cuda"), "MIT (torchcrepe; CREPE weights MIT)"),
    "penn": Spec(_penn, ("cpu", "cuda"), "MIT (penn; FCNF0++ checkpoint MIT)"),
    "swiftf0": Spec(_swiftf0, ("cpu",), "MIT (swift-f0)"),
    "fcpe": Spec(_fcpe, ("cpu", "cuda"), "MIT (torchfcpe)"),
}


def build(name: str, device: str, settings: Mapping[str, Any]) -> tuple[Tracker, dict[str, str]]:
    """Return tracker `name` on `device` and the versions and checkpoint digests it ran with."""
    spec = TRACKERS[name]
    if device not in spec.devices:
        raise ValueError(f"{name} runs on {spec.devices}, not {device}")
    return spec.build(device, settings)
