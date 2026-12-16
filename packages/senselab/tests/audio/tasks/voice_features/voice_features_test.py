"""`audio.voice_features`: its summaries and tracks, refusals, columns and backends, on the stub and against 1.x."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import voice_signals_fixture as voice_signals
import yaml
from pydantic import ValidationError
from senselab.audio.tasks.voice_features import (
    common,
    opensmile_backend,  # noqa: F401 - declares the backend
    praat_backend,
)
from senselab.audio.tasks.voice_features import opensmile as osm
from senselab.audio.tasks.voice_features import praat as pr
from senselab.audio.tasks.voice_features.declaration import VoiceFeaturesParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, BackendParams
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, IrregularGroup, Recording
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, compare
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "praat_1x.json").read_text())
EGEMAPS_DIGEST = "09a99dccd5995f20d3979302ad705c0d07d45c5a3e339f27d0cfd20e9893a3d5"
"""The sha256 of the 88 functionals of opensmile 2.6.0's eGeMAPSv02, joined by newlines in the library's order."""
NS = 1_000_000_000
_CROSS_HOST_FILE = yaml.safe_load((HERE / "data" / "cross_host.yaml").read_text())


def _cross_host(samples: dict[str, float] | None = None) -> Any:  # noqa: ANN401
    """Return the run-config bounds a golden taken on another host is compared under, `samples` where given."""
    bounds = dict(_CROSS_HOST_FILE["thresholds"])
    return RunConfigFile.load(
        {"format": _CROSS_HOST_FILE["format"], "thresholds": {**bounds, **({"samples": samples} if samples else {})}}
    ).thresholds


CROSS_HOST = _cross_host()
"""The bounds of a summary and of the frame times: the packaged ones, loosened for `value`, `time_ns` exact."""
TRACK_BOUNDS = {group: _cross_host(bound) for group, bound in _CROSS_HOST_FILE["track_groups"].items()}
"""The bounds each group of tracks is compared under, by the group names of `cross_host.yaml`."""


def _track_group(channel: str) -> str:
    """Return the name in `TRACK_BOUNDS` of the bound of track channel `channel`."""
    return {"f0_hz": "f0", "f0_strength": "f0", "hnr_db": "hnr"}.get(channel) or (
        "formant_frequencies" if channel.startswith("f") else "formant_bandwidths"
    )


BACKENDS = {"praat": pr, "opensmile": osm}
OWNED = {
    "praat_pitch_values",
    "praat_pitch_descriptors",
    "praat_intensity_descriptors",
    "praat_harmonicity_descriptors",
    "praat_slope_tilt",
    "praat_f1f2_formants_bandwidths",
    "praat_spectral_moments",
    "praat_audio_duration",
    "praat_jitter",
    "praat_shimmer",
    "praat_praat_parselmouth_features_from_audios",
    "opensmile_features",
    "phonation_hnr_track",
    "phonation_f0_track",
    "phonation_formant_track",
}
"""The C-5 members ported here; `praat_speech_rate`, `praat_cpp_descriptors` and `phonation_period_marks` stay open."""


def _intervals(wire: Any) -> Intervals:  # noqa: ANN401 - a wire form
    value = from_wire_form(wire)
    assert isinstance(value, Intervals)
    return value


def _recording(wire: Any) -> Recording:  # noqa: ANN401 - a wire form
    value = from_wire_form(wire)
    assert isinstance(value, Recording)
    return value


def _irregular(recording: Recording, name: str) -> IrregularGroup:
    group = recording.groups[name]
    assert isinstance(group, IrregularGroup)
    return group


def _backend(task: str, name: str) -> Any:  # noqa: ANN401 - a BackendSpec
    return next(b for b in REGISTRY.backends(task) if b.name == name)


def _audio(samples: numpy.ndarray, rate: int = 16000, channels: int = 1) -> Audio:
    return Audio.from_array(numpy.tile(numpy.asarray(samples, dtype=numpy.float32), (channels, 1)), rate)


def _tone(seconds: float = 1.0, rate: int = 16000, gain: float = 0.3) -> numpy.ndarray:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    return (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _params(backend: str, **given: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return a request's params as the runtime builds them: the task's and the backend's, each default-filled."""
    declared = {"praat": praat_backend.PraatParams, "opensmile": BackendParams}[backend]
    return {
        **VoiceFeaturesParams().model_dump(mode="json"),
        "backend_params": declared().model_dump(mode="json"),
        **given,
    }


WIDENED = {"backend_params": praat_backend.PraatParams(pitch_range_margin=1.2).model_dump(mode="json")}
"""Params that opt in to widening the derived f0 range, which the default does not."""


def _run(backend: str, items: list[dict[str, Any]], **given: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    module = BACKENDS[backend]
    results: list[dict[str, Any]] = module.handle(
        module.load({"stub": True, "device": "cpu"}), items, _params(backend, **given)
    )
    return results


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two results hold equal wire forms."""
    return json.dumps(_plain(a["outputs"]), sort_keys=True) == json.dumps(_plain(b["outputs"]), sort_keys=True)


def _plain(value: object) -> object:
    if isinstance(value, numpy.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def golden_array(hexed: str) -> numpy.ndarray:
    """Return the float64 array a golden holds as the hex of its little-endian bytes."""
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def _array(key: str) -> numpy.ndarray:
    return golden_array(GOLDEN["tracks"][key])


@pytest.mark.logic
@pytest.mark.parametrize("backend", ["praat", "opensmile"])
def test_summary_is_one_interval_of_named_unit_columns(backend: str) -> None:
    """The recording is one interval from 0 to its length on the audio's clock; each column is a requested feature."""
    audio = _audio(_tone(1.5))
    names = ["duration", "mean_f0_hertz"] if backend == "praat" else [osm.EGEMAPS_FEATURES[0], osm.EGEMAPS_FEATURES[-1]]
    out = _run(backend, [_item("a", audio)], features=names)[0]["outputs"]
    summary, tracks = _intervals(out["features"]), from_wire_form(out["tracks"])
    assert isinstance(tracks, Absent)
    assert (tracks.cause_class, tracks.cause) == ("content", "not-measured")
    assert summary.start_ns.tolist() == [0] and summary.end_ns.tolist() == [1_500_000_000]
    assert summary.clock_id == audio.anchor.clock_id and summary.value_names == tuple(names)
    assert summary.values is not None and summary.values.shape == (1, 2) and numpy.isfinite(summary.values).all()
    assert summary.time_step_ns == (5_000_000 if backend == "praat" else 62_500)


@pytest.mark.logic
def test_summary_end_is_the_exact_integer_ns_of_the_length() -> None:
    """22052 samples at 22050 Hz are 1_000_090_702 ns: the length of the audio, rounded down to whole ns."""
    audio = _audio(numpy.sin(numpy.arange(22052) / 20.0), rate=22050)
    out = _run("opensmile", [_item("a", audio)], features=[osm.EGEMAPS_FEATURES[0]])[0]["outputs"]
    assert _intervals(out["features"]).end_ns.tolist() == [1_000_090_702]


@pytest.mark.logic
def test_track_output_is_one_recording_of_irregular_groups_on_the_audios_clock() -> None:
    """Channels sharing frame times share a group; each channel keeps its name and unit; the summary is `Absent`."""
    audio = _audio(_tone(1.0))
    out = _run("praat", [_item("a", audio)], output="track", features=["f0_hz", "f0_strength", "hnr_db", "b2_hz"])[0]
    assert isinstance(from_wire_form(out["outputs"]["features"]), Absent)
    recording = _recording(out["outputs"]["tracks"])
    assert recording.anchor.clock_id == audio.anchor.clock_id and list(recording.groups) == ["f0", "hnr", "formants"]
    f0, hnr, formants = (_irregular(recording, n) for n in ("f0", "hnr", "formants"))
    assert [(c.name, c.units) for c in f0.channels] == [("f0_strength", "1"), ("f0_hz", "Hz")][::-1]
    assert [(c.name, c.units) for c in hnr.channels] == [("hnr_db", "dB")]
    assert [(c.name, c.units) for c in formants.channels] == [("b2_hz", "Hz")]
    assert numpy.isnan(f0.data[:, 0]).sum() == 2 and numpy.isfinite(f0.data[:, 1:]).all()
    assert f0.timestamps_ns.dtype == numpy.int64 and (numpy.diff(f0.timestamps_ns) > 0).all()


@pytest.mark.logic
def test_hop_length_is_the_step_of_the_frame_times_in_exact_ns() -> None:
    """A hop of 0.01 s puts the frames 10_000_000 ns apart, and a hop that is no whole ns rounds each time alone."""
    audio = _audio(_tone(1.0))
    out = _run("praat", [_item("a", audio)], output="track", features=["f0_hz"], hop_length_s=0.01)
    group = _irregular(_recording(out[0]["outputs"]["tracks"]), "f0")
    assert (
        numpy.unique(numpy.diff(group.timestamps_ns)).tolist() == [10_000_000] and group.timestamps_ns[0] == 5_000_000
    )
    assert common.ns_of(0.0012345678) == 1_234_568 and common.ns_of(0.0012345674) == 1_234_567


@pytest.mark.logic
def test_recording_wire_holds_whole_ns_times_nan_and_one_unit_per_channel() -> None:
    """Frames at fractional ns are rounded; a NaN stays; the anchor is the audio's, passed through."""
    wire = common.recording_wire(
        {
            "g": (
                numpy.array([0.0000000004, 0.0150000006]),
                {"a": numpy.array([1.0, numpy.nan]), "b": numpy.array([3.0, 4.0])},
            )
        },
        {"a": "Hz", "b": "dB"},
        {"clock_id": "clk", "absolute_start_ns": None},
    )
    group = _irregular(_recording(wire), "g")
    assert group.timestamps_ns.tolist() == [0, 15_000_001] and [c.units for c in group.channels] == ["Hz", "dB"]
    assert numpy.isnan(group.data[0, 1]) and group.data[1].tolist() == [3.0, 4.0]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("backend", "features", "output"),
    [
        ("praat", ["f0_hz"], "summary"),
        ("praat", ["mean_f0_hertz"], "track"),
        ("praat", ["bogus"], "summary"),
        ("opensmile", ["mean_f0_hertz"], "summary"),
    ],
)
def test_feature_not_offered_by_backend_refused(backend: str, features: list[str], output: str) -> None:
    """A feature outside the backend's list for that output is refused, naming it and what is offered."""
    with pytest.raises(UnsupportedInput, match=features[0]):
        _run(backend, [_item("a", _audio(_tone()))], features=features, output=output)


@pytest.mark.logic
def test_opensmile_refuses_what_it_fixes_at_plan_time() -> None:
    """eGeMAPSv02 fixes its framing and gives a summary: a track, an f0 range, a window or a hop is not supported."""
    spec = _backend("audio.voice_features", "opensmile")
    assert spec.unsupported(VoiceFeaturesParams()) == []
    for given in ({"output": "track"}, {"f0_range_hz": (75.0, 500.0)}, {"win_length_s": 0.02}, {"hop_length_s": 0.01}):
        assert len(spec.unsupported(VoiceFeaturesParams(**given))) == 1, given
    assert _backend("audio.voice_features", "praat").unsupported(VoiceFeaturesParams(output="track")) == []


@pytest.mark.logic
@pytest.mark.parametrize(
    ("backend", "given", "named"),
    [
        ("praat", {"features": ("mean_f0",)}, "mean_f0"),
        ("praat", {"features": ("mean_f0_hertz", "f0_hz")}, "f0_hz"),
        ("praat", {"output": "track", "features": ("mean_f0_hertz",)}, "mean_f0_hertz"),
        ("opensmile", {"features": ("mean_f0_hertz",)}, "mean_f0_hertz"),
    ],
)
def test_a_feature_the_backend_does_not_offer_is_refused_at_plan_time(
    backend: str, given: dict[str, Any], named: str
) -> None:
    """`unsupported` names the features outside the list the backend offers for the chosen output."""
    refused = _backend("audio.voice_features", backend).unsupported(VoiceFeaturesParams(**given))
    assert len(refused) == 1 and named in refused[0] and "offers" in refused[0]


@pytest.mark.logic
def test_every_feature_a_backend_lists_is_accepted_at_plan_time() -> None:
    """The lists a backend offers are the lists its worker takes; the default `None` takes all of them."""
    praat, opensmile = (_backend("audio.voice_features", n) for n in ("praat", "opensmile"))
    for output in ("summary", "track"):
        assert praat.unsupported(VoiceFeaturesParams(output=output, features=pr.OFFERED[output])) == []
    assert opensmile.unsupported(VoiceFeaturesParams(features=osm.EGEMAPS_FEATURES)) == []
    assert praat.unsupported(VoiceFeaturesParams()) == [] and opensmile.unsupported(VoiceFeaturesParams()) == []


PRAAT_UNITS = (
    ("duration", "s"),
    ("pitch_floor", "Hz"),
    ("pitch_ceiling", "Hz"),
    ("pitch_frames", "1"),
    ("pitch_frames_outside_range", "1"),
    ("pitch_range_fell_back", "1"),
    ("pitch_range_widened", "1"),
    ("mean_f0_hertz", "Hz"),
    ("std_f0_hertz", "Hz"),
    ("mean_intensity_db", "dB"),
    ("std_intensity_db", "dB"),
    ("range_ratio_intensity_db", "1"),
    ("mean_hnr_db", "dB"),
    ("std_hnr_db", "dB"),
    ("spectral_slope", "dB"),
    ("spectral_tilt", "dB/Hz"),
    ("mean_f1_loc", "Hz"),
    ("std_f1_loc", "Hz"),
    ("mean_b1_loc", "Hz"),
    ("std_b1_loc", "Hz"),
    ("mean_f2_loc", "Hz"),
    ("std_f2_loc", "Hz"),
    ("mean_b2_loc", "Hz"),
    ("std_b2_loc", "Hz"),
    ("spectral_gravity", "Hz"),
    ("spectral_std_dev", "Hz"),
    ("spectral_skewness", "1"),
    ("spectral_kurtosis", "1"),
    ("local_jitter", "1"),
    ("localabsolute_jitter", "s"),
    ("rap_jitter", "1"),
    ("ppq5_jitter", "1"),
    ("ddp_jitter", "1"),
    ("local_shimmer", "1"),
    ("localDB_shimmer", "dB"),
    ("apq3_shimmer", "1"),
    ("apq5_shimmer", "1"),
    ("apq11_shimmer", "1"),
    ("dda_shimmer", "1"),
)
"""Each praat summary feature and its unit, written out by hand from what Praat measures."""
OPENSMILE_UNIT_COUNTS = {"1": 47, "dB": 12, "1/s": 6, "Hz": 6, "semitone": 5, "semitone/s": 4, "dB/Hz": 4, "s": 4}
"""How many of the 88 functionals have each unit: counted by hand from the eGeMAPSv02 configuration."""


@pytest.mark.logic
def test_each_summary_column_carries_its_own_unit() -> None:
    """The units of a call are the columns' own, in the columns' order, for both backends."""
    item = _item("a", _audio(_tone(1.0)))
    summary = _intervals(_run("praat", [item])[0]["outputs"]["features"])
    assert tuple(zip(summary.value_names, summary.value_units, strict=True)) == PRAAT_UNITS
    picked = _intervals(_run("praat", [item], features=["spectral_tilt", "duration"])[0]["outputs"]["features"])
    assert picked.value_units == ("dB/Hz", "s")
    smile = _intervals(_run("opensmile", [item])[0]["outputs"]["features"])
    assert {u: smile.value_units.count(u) for u in set(smile.value_units)} == OPENSMILE_UNIT_COUNTS
    assert dict(zip(smile.value_names, smile.value_units, strict=True))["slopeV0-500_sma3nz_amean"] == "dB/Hz"


@pytest.mark.logic
def test_params_refuse_repeats_and_a_range_out_of_order() -> None:
    """A repeated feature, an f0 range that is not low < high, and a non-positive hop are not params."""
    bad: tuple[dict[str, Any], ...] = (
        {"features": ["duration", "duration"]},
        {"f0_range_hz": (500.0, 75.0)},
        {"f0_range_hz": (0.0, 75.0)},
        {"hop_length_s": 0.0},
        {"features": []},
    )
    for given in bad:
        with pytest.raises(ValidationError):
            VoiceFeaturesParams(**given)


@pytest.mark.logic
@pytest.mark.parametrize("backend", ["praat", "opensmile"])
def test_input_the_backend_cannot_take_is_a_content_fault_of_its_item(backend: str) -> None:
    """Stereo and audio shorter than the minimum fail that item only; the exact minimum is accepted."""
    minimum = -(-common.MIN_INPUT_NS * 16000 // NS)
    good = _item("good", _audio(_tone()))
    results = _run(
        backend,
        [
            _item("stereo", _audio(_tone(), channels=2)),
            _item("short", _audio(_tone(1.0)[: minimum - 1])),
            _item("edge", _audio(_tone(1.0)[:minimum])),
            good,
        ],
    )
    assert isinstance(results[0]["error"], ContentFault) and isinstance(results[1]["error"], ContentFault)
    assert "outputs" in results[2] and "outputs" in results[3]


@pytest.mark.logic
def test_praat_takes_16_khz_and_opensmile_takes_any_rate() -> None:
    """Praat is tuned at 16 kHz, so another rate is refused; openSMILE reads the rate it is given."""
    other = _item("a", _audio(_tone(1.0, rate=22050), rate=22050))
    assert isinstance(_run("praat", [other])[0]["error"], ContentFault)
    assert "outputs" in _run("opensmile", [other])[0]


@pytest.mark.logic
def test_praat_refuses_an_unknown_backend_param_and_opensmile_any() -> None:
    """A backend param the worker does not know is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run("praat", [_item("a", _audio(_tone()))], backend_params={"bogus": 1})
    with pytest.raises(ValueError, match="takes no"):
        _run("opensmile", [_item("a", _audio(_tone()))], backend_params={"bogus": 1})
    with pytest.raises(ValueError, match="summary or track"):
        _run("praat", [_item("a", _audio(_tone()))], output="bogus")
    with pytest.raises(ValueError, match="summary only"):
        _run("opensmile", [_item("a", _audio(_tone()))], output="track")


@pytest.mark.logic
@pytest.mark.parametrize("backend", ["praat", "opensmile"])
def test_faults_stay_with_their_item(backend: str) -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(_tone(1.0 + n / 10))) for n, i in enumerate("abc")]
    clean = _run(backend, items)
    faulted = _run(backend, items, **{FAULT_KEY: {"fail_items": ["a"], "oom_items": ["b"]}})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert _same(faulted[2], clean[2])


@pytest.mark.logic
def test_batch_invariant_praat() -> None:
    """Each item's summary and tracks are the same alone as in a batch of mixed lengths."""
    items = [_item(f"i{n}", _audio(_tone(0.5 + n / 4))) for n in range(5)]
    for given in ({}, {"output": "track", "features": ["f0_hz", "f1_hz"]}):
        batched = _run("praat", items, **given)
        assert all(_same(_run("praat", [item], **given)[0], many) for item, many in zip(items, batched, strict=True))


@pytest.mark.logic
def test_batch_invariant_opensmile() -> None:
    """Each item's summary is the same alone as in a batch of mixed lengths and rates."""
    items = [_item(f"i{n}", _audio(_tone(0.5 + n / 4, rate=16000 + 2000 * n), rate=16000 + 2000 * n)) for n in range(5)]
    batched = _run("opensmile", items)
    assert all(_same(_run("opensmile", [item])[0], many) for item, many in zip(items, batched, strict=True))


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each member ported here is a call of the task its inventory row names, and the 1.x defaults are the params'."""
    members = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    for name in OWNED:
        member = members[name]
        assert (member.task, member.status) == ("audio.voice_features", "ported"), name
        VoiceFeaturesParams.model_validate({k: v for k, v in member.params.items() if v is not None})
        assert _backend(member.task, member.backend or "")
    declared = praat_backend.PraatParams().model_dump()
    former = members["praat_pitch_values"].former_defaults
    assert (float(former["search_floor_hz"]), float(former["search_ceiling_hz"])) == (50.0, 600.0)
    assert (declared["search_floor_hz"], declared["search_ceiling_hz"]) == (50.0, 600.0)
    constants = {  # the 1.x `DEFAULT_PITCH_*` constants the inventory names, at their 1.x values
        "pitch_floor_divisor": 1.5,
        "pitch_ceiling_quartile_multiplier": 2.5,
        "pitch_pinned_percentile": 95.0,
        "pitch_excursion_multiplier": 1.5,
        "pitch_pinned_octave_ratio": 2.0,
    }
    assert {k: declared[k] for k in constants} == constants and set(constants) <= set(former)
    formants = {k: float(v) for k, v in members["praat_f1f2_formants_bandwidths"].former_defaults.items()}
    assert (formants["max_formants"], formants["maximum_formant_hz"], formants["pre_emphasis_from_hz"]) == (
        5,
        5000.0,
        50.0,
    )
    assert formants["window_length"] == pr.DEFAULT_WINDOW_SECONDS
    assert float(members["praat_pitch_descriptors"].former_defaults["frame_shift"]) == pr.DEFAULT_HOP_SECONDS
    assert members["opensmile_features"].former_defaults == {
        "feature_set": "'eGeMAPSv02'",
        "feature_level": "'Functionals'",
    }


@pytest.mark.logic
def test_egemaps_columns_stable() -> None:
    """The 88 eGeMAPSv02 functionals, in the library's order, each with a unit; the list is the committed digest's."""
    assert len(osm.EGEMAPS_FEATURES) == len(set(osm.EGEMAPS_FEATURES)) == 88
    assert hashlib.sha256("\n".join(osm.EGEMAPS_FEATURES).encode()).hexdigest() == EGEMAPS_DIGEST
    assert all(osm.UNITS[name] for name in osm.EGEMAPS_FEATURES)
    assert osm.UNITS["F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope"] == "semitone/s"
    assert osm.UNITS["loudness_sma3_stddevNorm"] == "1" and osm.UNITS["VoicedSegmentsPerSec"] == "1/s"
    assert osm.UNITS["F2bandwidth_sma3nz_amean"] == "Hz" and osm.UNITS["MeanVoicedSegmentLengthSec"] == "s"
    with pytest.raises(ValueError, match="no unit"):
        osm.unit_of("unknownFeature")


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.voice_features::", "praat::", "opensmile::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backends satisfy the generated contract, the workers running on their load stubs."""
    case()


def _real(real_worker: RealWorkers, backend: str, audio: Audio, **given: Any) -> dict[str, Any]:  # noqa: ANN401
    [result] = real_worker("audio.voice_features", backend).run([_item("a", audio)], _params(backend, **given))
    assert "outputs" in result, result.get("error")
    return dict(result["outputs"])


@pytest.mark.env
def test_praat_known_tone_f0(real_worker: RealWorkers) -> None:
    """A 200 Hz harmonic tone reads 200 Hz as the mean f0 and as the median voiced track sample, within 1 Hz."""
    t = numpy.arange(32000) / 16000
    tone = sum(numpy.sin(2 * numpy.pi * 200.0 * k * t) / k for k in range(1, 6)) * 0.2
    audio = _audio(numpy.asarray(tone))
    summary = _intervals(_real(real_worker, "praat", audio, features=["mean_f0_hertz"])["features"])
    assert summary.values is not None and abs(summary.values[0, 0] - 200.0) < 1.0
    group = _irregular(
        _recording(_real(real_worker, "praat", audio, output="track", features=["f0_hz"])["tracks"]), "f0"
    )
    voiced = group.data[0][~numpy.isnan(group.data[0])]
    assert voiced.size > 100 and abs(float(numpy.median(voiced)) - 200.0) < 1.0


@pytest.mark.env
def test_egemaps_columns_of_the_library_are_the_golden(real_worker: RealWorkers) -> None:
    """On speech-like audio the library gives exactly the committed columns, each finite."""
    out = _real(real_worker, "opensmile", _audio(voice_signals.voiced()))
    summary = _intervals(out["features"])
    assert summary.values is not None and numpy.isfinite(summary.values).all()
    assert hashlib.sha256("\n".join(summary.value_names).encode()).hexdigest() == EGEMAPS_DIGEST


def _golden_summary(real_worker: RealWorkers, features: list[str]) -> Intervals:
    out = _real(real_worker, "praat", _audio(voice_signals.voiced()), features=features)
    return _intervals(out["features"])


def _agrees_with_summary(
    real_worker: RealWorkers,
    reference: dict[str, Any],
    audio: Audio,
    features: list[str],
    **given: Any,  # noqa: ANN401
) -> None:
    """The summary of `features` agrees with the committed golden `reference` under `CROSS_HOST`."""
    actual = _real(real_worker, "praat", audio, features=features, **given)["features"]
    expected = common.intervals_wire(
        features,
        actual["value_units"],
        [reference[f] for f in features],
        actual["clock_id"],
        int(actual["end_ns"][0]),
        int(actual["time_step_ns"]),
    )
    found = compare({"features": expected}, {"features": actual}, CROSS_HOST)
    assert found.agree, [(d.path, d.detail) for d in found.differences]


def _agrees_with_frames(real_worker: RealWorkers, reference: dict[str, Any], audio: Audio, which: set[str]) -> None:
    """Each track group of `which` has the committed golden's frame times exactly and its values under `CROSS_HOST`."""
    for group in ("f0", "hnr", "formants"):
        rows = [(name, frames) for g, name, frames in TRACK_FRAMES if g == group]
        if group not in which:
            continue
        names = [n for n, _ in rows]
        actual = _real(real_worker, "praat", audio, output="track", features=names)["tracks"]
        golden = {n: _golden_frames(reference, frames, n)[1] for n, frames in rows}
        times = golden_array(reference["tracks"][rows[0][1]])
        assert actual["groups"][group]["timestamps_ns"].tolist() == [common.ns_of(float(t)) for t in times], group
        _agrees_with_tracks(group, times, golden, actual)


def _agrees_with_tracks(group: str, times: numpy.ndarray, golden: dict[str, numpy.ndarray], actual: Any) -> None:  # noqa: ANN401
    """Each channel of `actual`'s `group` agrees with `golden` under the bound of its group of `TRACK_BOUNDS`."""
    found = actual["groups"][group]
    by_name = {c["name"]: found["data"][i] for i, c in enumerate(found["channels"])}
    for bound in sorted({_track_group(n) for n in by_name}):
        names = [n for n in by_name if _track_group(n) == bound]
        units = {n: pr.TRACKS[n][1] for n in names}
        want = common.recording_wire({group: (times, {n: golden[n] for n in names})}, units, actual["anchor"])
        got = common.recording_wire({group: (times, {n: by_name[n] for n in names})}, units, actual["anchor"])
        result = compare({"tracks": want}, {"tracks": got}, TRACK_BOUNDS[bound])
        assert result.agree, (group, bound, [(d.path, d.detail) for d in result.differences][:3])


def _parity(real_worker: RealWorkers, members: set[str], features: list[str]) -> None:
    inventory = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    assert {inventory[n].status for n in members} == {"ported"}
    _agrees_with_summary(real_worker, GOLDEN["summary"], _audio(voice_signals.voiced()), features)


def _ported(features: Sequence[str]) -> list[str]:
    """Return the features of `features` that 1.x also gives, so that 2.x's `pitch_range_widened` is left out."""
    return [f for f in features if f in GOLDEN["summary"]]


@pytest.mark.env
def test_member_praat_pitch_values_parity(real_worker: RealWorkers) -> None:
    """The frames and the fallback equal 1.x's `extract_pitch_values`; its range is 2.x's, widened where it moved."""
    names = ["pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_range_fell_back", "pitch_range_widened"]
    summary = _golden_summary(real_worker, names)
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    _is_a_superset_of_the_1x_range(got, GOLDEN["summary"])
    assert (got["pitch_frames"], got["pitch_range_fell_back"]) == (
        GOLDEN["summary"]["pitch_frames"],
        GOLDEN["summary"]["pitch_range_fell_back"],
    )
    assert got["pitch_range_widened"] == 0.0 and got["pitch_floor"] == GOLDEN["summary"]["pitch_floor"]


def _is_a_superset_of_the_1x_range(got: dict[str, float], reference: dict[str, Any]) -> None:
    """The range 2.x derived holds 1.x's, and `pitch_range_widened` says whether it holds more."""
    assert got["pitch_floor"] <= reference["pitch_floor"] and got["pitch_ceiling"] >= reference["pitch_ceiling"]
    moved = (got["pitch_floor"], got["pitch_ceiling"]) != (reference["pitch_floor"], reference["pitch_ceiling"])
    assert got["pitch_range_widened"] == float(moved)


@pytest.mark.env
def test_member_praat_pitch_descriptors_parity(real_worker: RealWorkers) -> None:
    """The mean and deviation of f0 equal 1.x's."""
    _parity(real_worker, {"praat_pitch_descriptors"}, ["mean_f0_hertz", "std_f0_hertz"])


@pytest.mark.env
def test_member_praat_intensity_descriptors_parity(real_worker: RealWorkers) -> None:
    """The intensity mean, deviation and extreme ratio equal 1.x's."""
    _parity(
        real_worker,
        {"praat_intensity_descriptors"},
        ["mean_intensity_db", "std_intensity_db", "range_ratio_intensity_db"],
    )


@pytest.mark.env
def test_member_praat_harmonicity_descriptors_parity(real_worker: RealWorkers) -> None:
    """The mean and deviation of the harmonics-to-noise ratio equal 1.x's."""
    _parity(real_worker, {"praat_harmonicity_descriptors"}, ["mean_hnr_db", "std_hnr_db"])


@pytest.mark.env
def test_member_praat_slope_tilt_parity(real_worker: RealWorkers) -> None:
    """The spectral slope and tilt equal 1.x's."""
    _parity(real_worker, {"praat_slope_tilt"}, ["spectral_slope", "spectral_tilt"])


@pytest.mark.env
def test_member_praat_f1f2_formants_bandwidths_parity(real_worker: RealWorkers) -> None:
    """The formant means and deviations at the glottal pulses equal 1.x's."""
    _parity(
        real_worker,
        {"praat_f1f2_formants_bandwidths"},
        [f"{s}_{k}{o}_loc" for s in ("mean", "std") for k in ("f", "b") for o in (1, 2)],
    )


@pytest.mark.env
def test_member_praat_spectral_moments_parity(real_worker: RealWorkers) -> None:
    """The four spectral moments equal 1.x's."""
    _parity(
        real_worker,
        {"praat_spectral_moments"},
        ["spectral_gravity", "spectral_std_dev", "spectral_skewness", "spectral_kurtosis"],
    )


@pytest.mark.env
def test_member_praat_audio_duration_parity(real_worker: RealWorkers) -> None:
    """The duration equals 1.x's."""
    _parity(real_worker, {"praat_audio_duration"}, ["duration"])


@pytest.mark.env
def test_member_praat_jitter_parity(real_worker: RealWorkers) -> None:
    """The five jitter measures equal 1.x's."""
    _parity(
        real_worker,
        {"praat_jitter"},
        ["local_jitter", "localabsolute_jitter", "rap_jitter", "ppq5_jitter", "ddp_jitter"],
    )


@pytest.mark.env
def test_member_praat_shimmer_parity(real_worker: RealWorkers) -> None:
    """The six shimmer measures equal 1.x's."""
    _parity(
        real_worker,
        {"praat_shimmer"},
        ["local_shimmer", "localDB_shimmer", "apq3_shimmer", "apq5_shimmer", "apq11_shimmer", "dda_shimmer"],
    )


@pytest.mark.env
def test_member_praat_praat_parselmouth_features_from_audios_parity(real_worker: RealWorkers) -> None:
    """Every summary feature the task gives by default equals 1.x's composite; the two it leaves out stay open."""
    members = {"praat_praat_parselmouth_features_from_audios"}
    _parity(real_worker, members, _ported(list(pr.SUMMARY)))
    summary = _golden_summary(real_worker, ["pitch_range_widened"])
    assert summary.values is not None and summary.values[0, 0] == 0.0


@pytest.mark.env
def test_member_opensmile_features_parity(real_worker: RealWorkers) -> None:
    """The functionals, in the library order, equal 1.x `extract_opensmile_features_from_audios` on the same samples."""
    summary = _intervals(_real(real_worker, "opensmile", _audio(voice_signals.voiced()))["features"])
    assert summary.values is not None
    assert hashlib.sha256("\n".join(summary.value_names).encode()).hexdigest() == EGEMAPS_DIGEST
    assert summary.values[0].tolist() == pytest.approx(GOLDEN["opensmile"], rel=1e-6, abs=1e-9)


def _golden_frames(reference: dict[str, Any], frames: str, name: str) -> tuple[list[int], numpy.ndarray]:
    """Return 1.x's frame times in whole ns and the values of track `name` at them, a missing one NaN."""
    times = golden_array(reference["tracks"][frames])
    values = golden_array(reference["tracks"][name])
    if name == "hnr_db":
        values = numpy.where(values == pr.HNR_UNDEFINED_DB, numpy.nan, values)
    return [common.ns_of(float(t)) for t in times], values


def _track_of(real_worker: RealWorkers, audio: Audio, group: str, name: str) -> tuple[list[int], numpy.ndarray]:
    out = _real(real_worker, "praat", audio, output="track", features=[name])
    found = _irregular(_recording(out["tracks"]), group)
    row = [c.name for c in found.channels].index(name)
    return found.timestamps_ns.tolist(), numpy.asarray(found.data[row], dtype=numpy.float64)


TRACK_FRAMES = [("f0", "f0_hz", "f0_times"), ("f0", "f0_strength", "f0_times"), ("hnr", "hnr_db", "hnr_times")] + [
    ("formants", f"{p}{k}_hz", "formant_times") for p in ("f", "b") for k in range(1, 5)
]
"""Each track: its group, its channel and the 1.x frame times it was taken at."""


def _same_frames(real_worker: RealWorkers, reference: dict[str, Any], audio: Audio, which: set[str]) -> None:
    for group, name, frames in TRACK_FRAMES:
        if group not in which:
            continue
        times, values = _track_of(real_worker, audio, group, name)
        want_times, want = _golden_frames(reference, frames, name)
        assert times == want_times, name
        assert numpy.array_equal(values, want, equal_nan=True), name


@pytest.mark.env
def test_member_phonation_f0_track_parity(real_worker: RealWorkers) -> None:
    """The f0 and strength tracks are 1.x's frames at 1.x's frame times, NaN where 1.x had NaN."""
    _agrees_with_frames(real_worker, GOLDEN, _audio(voice_signals.voiced()), {"f0"})


@pytest.mark.env
def test_member_phonation_hnr_track_parity(real_worker: RealWorkers) -> None:
    """The harmonics-to-noise track is 1.x's frames at 1.x's frame times, Praat's -200 dB a missing value."""
    _agrees_with_frames(real_worker, GOLDEN, _audio(voice_signals.voiced()), {"hnr"})


@pytest.mark.env
def test_member_phonation_formant_track_parity(real_worker: RealWorkers) -> None:
    """F1 to F4 and their bandwidths are 1.x's frames at 1.x's frame times, NaN where 1.x had NaN."""
    _agrees_with_frames(real_worker, GOLDEN, _audio(voice_signals.voiced()), {"formants"})


ODD_SAMPLES = 16_021
"""A length that is not a whole number of hops, as in the reference of `GOLDEN["odd"]`."""


@pytest.mark.env
def test_tracks_and_summary_of_a_length_off_the_hop_equal_1x_frame_for_frame(real_worker: RealWorkers) -> None:
    """At 16021 samples Praat's frames sit off the `k * hop` instants; the times and values are still 1.x's."""
    audio = _audio(voice_signals.voiced()[:ODD_SAMPLES])
    _agrees_with_frames(real_worker, GOLDEN["odd"], audio, {"f0", "hnr", "formants"})
    summary = _intervals(_real(real_worker, "praat", audio, features=["pitch_range_widened"])["features"])
    assert summary.values is not None and summary.values[0, 0] == 0.0
    _agrees_with_summary(real_worker, GOLDEN["odd"]["summary"], audio, _ported(list(pr.SUMMARY)))


def _burst() -> numpy.ndarray:
    """A 40 ms voiced burst in 2 s of near silence."""
    x = 1e-4 * numpy.random.default_rng(1).standard_normal(32000)
    t = numpy.arange(640) / 16000
    x[16000:16640] += 0.3 * numpy.sin(2 * numpy.pi * 150 * t) + 0.1 * numpy.sin(2 * numpy.pi * 300 * t)
    return x


@pytest.mark.env
def test_a_short_burst_in_silence_leaves_only_what_is_undefined_missing(real_worker: RealWorkers) -> None:
    """The features the burst defines are numbers; the undefined ones, whichever they are, are NaN, and none faults."""
    summary = _intervals(_real(real_worker, "praat", _audio(_burst()))["features"])
    assert summary.values is not None
    row = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert row["duration"] == 2.0 and numpy.isfinite(row["mean_intensity_db"])
    assert numpy.isnan(list(row.values())).any() and numpy.isfinite(list(row.values())).sum() > len(row) // 2


@pytest.mark.env
def test_white_noise_has_a_duration_and_nothing_that_needs_a_pitch(real_worker: RealWorkers) -> None:
    """Noise has no pitch: every feature that takes the f0 range is NaN, and `duration`, which does not, is a number."""
    noise = 0.1 * numpy.random.default_rng(2).standard_normal(32000)
    summary = _intervals(_real(real_worker, "praat", _audio(noise))["features"])
    assert summary.values is not None
    row = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert row["duration"] == 2.0
    assert all(numpy.isnan(v) for k, v in row.items() if k != "duration")
    only = _intervals(
        _real(real_worker, "praat", _audio(noise), features=["duration", "mean_intensity_db"])["features"]
    )
    assert only.values is not None and only.values[0].tolist()[0] == 2.0 and numpy.isnan(only.values[0, 1])


@pytest.mark.env
def test_formant_tracks_of_unvoiced_audio_need_no_pitch_and_f0_is_missing_throughout(real_worker: RealWorkers) -> None:
    """Noise gives formant frames with values; its f0 track exists at Praat's frames, every f0 NaN."""
    audio = _audio(0.1 * numpy.random.default_rng(3).standard_normal(32000))
    _, formant = _track_of(real_worker, audio, "formants", "f1_hz")
    times, f0 = _track_of(real_worker, audio, "f0", "f0_hz")
    assert numpy.isfinite(formant).any() and len(times) > 100 and numpy.isnan(f0).all()


@pytest.mark.env
def test_a_given_f0_range_runs_the_default_features_and_echoes_the_range(real_worker: RealWorkers) -> None:
    """With `f0_range_hz` the range columns are the given range, the derivation's own columns are missing."""
    t = numpy.arange(32000) / 16000
    tone = 0.2 * sum(numpy.sin(2 * numpy.pi * 200.0 * k * t) / k for k in range(1, 6))
    summary = _intervals(
        _real(real_worker, "praat", _audio(numpy.asarray(tone)), f0_range_hz=[75.0, 500.0])["features"]
    )
    assert summary.values is not None
    row = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert (row["pitch_floor"], row["pitch_ceiling"]) == (75.0, 500.0)
    derived = ["pitch_frames", "pitch_frames_outside_range", "pitch_range_fell_back", "pitch_range_widened"]
    assert numpy.isnan([row[n] for n in derived]).all()
    assert abs(row["mean_f0_hertz"] - 200.0) < 1.0


def _interior(name: str) -> tuple[float, float]:
    """Return the part of excursion `name` whose analysis windows lie wholly inside the excursion, in seconds."""
    _, _, start = voice_signals.EXCURSIONS[name]
    margin = 0.03
    return start + margin, start + voice_signals.EXCURSION_LENGTH_S - margin


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_a_brief_excursion_stays_voiced_and_is_not_halved_in_the_f0_track(real_worker: RealWorkers, name: str) -> None:
    """Within the excursion every f0 frame is a number within 5% of its f0: the range reaches past the excursion."""
    brief = voice_signals.EXCURSIONS[name][1]
    audio = _audio(voice_signals.excursion(name))
    group = _irregular(
        _recording(_real(real_worker, "praat", audio, output="track", features=["f0_hz"], **WIDENED)["tracks"]), "f0"
    )
    low, high = _interior(name)
    inside = (group.timestamps_ns >= low * NS) & (group.timestamps_ns < high * NS)
    f0 = group.data[0][inside]
    assert f0.size >= 10 and numpy.isfinite(f0).all()
    assert numpy.abs(f0 / brief - 1.0).max() < 0.05


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_the_range_of_an_excursion_voice_holds_1xs_and_says_it_moved(real_worker: RealWorkers, name: str) -> None:
    """The narrowed range of 1.x cut the excursion off; the widened range holds it, and `pitch_range_widened` is 1."""
    reference = GOLDEN["excursions"][name]
    names = ["pitch_floor", "pitch_ceiling", "pitch_range_widened"]
    out = _real(real_worker, "praat", _audio(voice_signals.excursion(name)), features=names, **WIDENED)
    summary = _intervals(out["features"])
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    _is_a_superset_of_the_1x_range(got, reference["narrowed"])
    assert got["pitch_range_widened"] == 1.0
    brief = voice_signals.EXCURSIONS[name][1]
    assert got["pitch_floor"] <= brief and got["pitch_ceiling"] >= brief


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_over_one_explicit_range_pass_2_and_the_f0_track_equal_1x(real_worker: RealWorkers, name: str) -> None:
    """Given 1.x's floor and ceiling, 2.x gives 1.x's pass-2 features and its f0 frames, times and values."""
    reference = GOLDEN["excursions"][name]
    audio = _audio(voice_signals.excursion(name))
    given = {"f0_range_hz": reference["range"]}
    features = [f for f in pr.SUMMARY if f in reference["summary"]]
    _agrees_with_summary(real_worker, reference["summary"], audio, features, **given)
    track = _real(real_worker, "praat", audio, output="track", features=["f0_hz"], **given)["tracks"]
    times = golden_array(reference["tracks"]["f0_times"])
    assert track["groups"]["f0"]["timestamps_ns"].tolist() == [common.ns_of(float(t)) for t in times]
    _agrees_with_tracks("f0", times, {"f0_hz": golden_array(reference["tracks"]["f0_hz"])}, track)


def _row(value: float, time_ns: int = 1_000_000) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a summary and a one-frame track holding `value`, the track's frame at `time_ns`."""
    summary = common.intervals_wire(["x"], ["Hz"], [value], "c", NS, 5_000_000)
    anchor = {"clock_id": "c", "absolute_start_ns": None}
    track = common.recording_wire(
        {"g": (numpy.array([time_ns / NS]), {"y": numpy.array([value])})}, {"y": "Hz"}, anchor
    )
    return summary, track


@pytest.mark.logic
def test_the_cross_host_bounds_accept_what_hosts_differ_by_and_refuse_more_and_any_time() -> None:
    """A summary within 1e-3 agrees, 1% does not; a 10% f0 and a 30% bandwidth shift do not; times are exact."""
    summary, track = _row(100.0)
    near_summary, near_track = _row(100.05)
    assert compare({"s": summary}, {"s": near_summary}, CROSS_HOST).agree
    assert compare({"s": summary}, {"s": _row(101.0)[0]}, CROSS_HOST).agree is False
    assert compare({"t": track}, {"t": _row(100.0005)[1]}, TRACK_BOUNDS["f0"]).agree
    assert compare({"t": track}, {"t": _row(110.0)[1]}, TRACK_BOUNDS["f0"]).agree is False
    assert compare({"t": track}, {"t": _row(130.0)[1]}, TRACK_BOUNDS["formant_bandwidths"]).agree is False
    assert compare({"t": track}, {"t": _row(100.0, time_ns=1_000_001)[1]}, CROSS_HOST).agree is False
    assert compare({"s": summary}, {"s": near_summary}, RunConfigFile.load().thresholds).agree is False


@pytest.mark.env
def test_frames_outside_the_range_are_counted_without_widening_and_none_with_it(real_worker: RealWorkers) -> None:
    """The 120 to 330 Hz excursion lies above the narrowed range: its frames are counted; widening takes them in."""
    audio = _audio(voice_signals.excursion("120 to 330"))
    names = ["pitch_ceiling", "pitch_frames_outside_range", "pitch_range_widened"]
    default = _intervals(_real(real_worker, "praat", audio, features=names)["features"])
    widened = _intervals(_real(real_worker, "praat", audio, features=names, **WIDENED)["features"])
    assert default.values is not None and widened.values is not None
    assert default.values[0, 1] > 0 and default.values[0, 2] == 0.0
    assert widened.values[0, 1] == 0 and widened.values[0, 2] == 1.0 and widened.values[0, 0] > default.values[0, 0]
