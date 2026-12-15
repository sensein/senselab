"""`audio.voice_features`: its summaries and tracks, refusals, columns and backends, on the stub and against 1.x."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
import voice_signals_fixture as voice_signals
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
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, RegularGroup
from senselab_core.kernel.wire import from_wire_form, wire_form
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


def _group(wire: Any) -> RegularGroup:  # noqa: ANN401 - a wire form
    value = from_wire_form(wire)
    assert isinstance(value, RegularGroup)
    return value


def _backend(task: str, name: str) -> Any:  # noqa: ANN401 - a BackendSpec
    return next(b for b in REGISTRY.backends(task) if b.name == name)


def _audio(samples: numpy.ndarray, rate: int = 16000, channels: int = 1) -> Audio:
    return Audio.from_array(numpy.tile(numpy.asarray(samples, dtype=numpy.float32), (channels, 1)), rate)


def _tone(seconds: float = 1.0, rate: int = 16000, gain: float = 0.3) -> numpy.ndarray:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    return (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    return {**VoiceFeaturesParams().model_dump(mode="json"), "backend_params": {}, **given}


def _run(backend: str, items: list[dict[str, Any]], **given: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    module = BACKENDS[backend]
    results: list[dict[str, Any]] = module.handle(module.load({"stub": True, "device": "cpu"}), items, _params(**given))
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


def golden_array(values: list[float | None]) -> numpy.ndarray:
    """Return a golden's list, its None a NaN, as floats."""
    return numpy.array([numpy.nan if v is None else v for v in values], dtype=numpy.float64)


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


@pytest.mark.logic
def test_summary_end_is_the_exact_integer_ns_of_the_length() -> None:
    """22052 samples at 22050 Hz are 1_000_090_702 ns: the length of the audio, rounded down to whole ns."""
    audio = _audio(numpy.sin(numpy.arange(22052) / 20.0), rate=22050)
    out = _run("opensmile", [_item("a", audio)], features=[osm.EGEMAPS_FEATURES[0]])[0]["outputs"]
    assert _intervals(out["features"]).end_ns.tolist() == [1_000_090_702]


@pytest.mark.logic
def test_track_output_is_one_regular_series_per_feature_and_summary_is_absent() -> None:
    """A track is sampled every `hop_length_s` from 0; each is a one-channel group of its feature's name and unit."""
    audio = _audio(_tone(1.0))
    out = _run("praat", [_item("a", audio)], output="track", features=["f0_hz", "hnr_db", "b2_hz"])[0]["outputs"]
    assert isinstance(from_wire_form(out["features"]), Absent)
    groups = [_group(g) for g in out["tracks"]]
    assert [(g.channels[0].name, g.channels[0].units) for g in groups] == [
        ("f0_hz", "Hz"),
        ("hnr_db", "dB"),
        ("b2_hz", "Hz"),
    ]
    assert all(g.sampling_rate == 200.0 and g.data is not None and g.data.shape == (1, 200) for g in groups)


@pytest.mark.logic
def test_hop_length_sets_the_track_rate() -> None:
    """A hop of 0.01 s gives 100 samples a second over 1 s: one at each instant `k * hop` inside the audio."""
    out = _run("praat", [_item("a", _audio(_tone(1.0)))], output="track", features=["f0_hz"], hop_length_s=0.01)
    (group,) = [_group(g) for g in out[0]["outputs"]["tracks"]]
    assert group.sampling_rate == 100.0 and group.data is not None and group.data.shape == (1, 100)


@pytest.mark.logic
def test_grid_places_each_frame_on_its_nearest_instant_and_zero_outside() -> None:
    """Frames at 0.01, 0.02, 0.03 s on a 0.01 s grid of 5 instants: the first and last instants lie outside."""
    got = common.on_grid(numpy.array([0.01, 0.02, 0.03]), numpy.array([1.0, 2.0, 3.0]), 0.01, 5)
    assert got.tolist() == [0.0, 1.0, 2.0, 3.0, 0.0]
    shifted = common.on_grid(numpy.array([0.012, 0.022]), numpy.array([1.0, 2.0]), 0.01, 3)
    assert shifted.tolist() == [0.0, 1.0, 2.0]
    assert common.on_grid(numpy.array([]), numpy.array([]), 0.01, 3).tolist() == [0.0, 0.0, 0.0]


@pytest.mark.logic
def test_grid_length_counts_the_instants_inside_the_audio() -> None:
    """A second at 0.005 s has 200 instants; a sample over a whole number of hops adds one."""
    assert common.grid_length(16000, 16000.0, 0.005) == 200
    assert common.grid_length(16001, 16000.0, 0.005) == 201
    assert common.grid_length(1, 16000.0, 0.005) == 1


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
    [result] = real_worker("audio.voice_features", backend).run([_item("a", audio)], _params(**given))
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
    track = _group(_real(real_worker, "praat", audio, output="track", features=["f0_hz"])["tracks"][0])
    assert track.data is not None
    voiced = track.data[0][track.data[0] > 0]
    assert abs(float(numpy.median(voiced)) - 200.0) < 1.0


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


def _parity(real_worker: RealWorkers, members: set[str], features: list[str]) -> None:
    inventory = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    assert {inventory[n].status for n in members} == {"ported"}
    summary = _golden_summary(real_worker, features)
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert got == pytest.approx({f: GOLDEN["summary"][f] for f in features}, rel=1e-9)


@pytest.mark.env
def test_member_praat_pitch_values_parity(real_worker: RealWorkers) -> None:
    """The derived f0 range and the frames it rests on equal 1.x's `extract_pitch_values`."""
    _parity(
        real_worker, {"praat_pitch_values"}, ["pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_range_fell_back"]
    )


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
    _parity(real_worker, members, list(pr.SUMMARY))


@pytest.mark.env
def test_member_opensmile_features_parity(real_worker: RealWorkers) -> None:
    """The functionals are the library's eGeMAPSv02 on the same samples, to float32 precision."""
    import opensmile  # noqa: PLC0415 - the test env of ORCD has the library through the lock

    audio = _audio(voice_signals.voiced())
    reference = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals
    ).process_signal(voice_signals.voiced(), 16000)
    summary = _intervals(_real(real_worker, "opensmile", audio)["features"])
    assert summary.values is not None and summary.values[0] == pytest.approx(
        reference.iloc[0].to_numpy(), rel=1e-6, abs=1e-9
    )


def _track(real_worker: RealWorkers, name: str) -> numpy.ndarray:
    out = _real(real_worker, "praat", _audio(voice_signals.voiced()), output="track", features=[name])
    track = _group(out["tracks"][0])
    assert track.data is not None
    return numpy.asarray(track.data[0], dtype=numpy.float64)


def _golden_on_grid(frames: str, key: str, count: int) -> numpy.ndarray:
    on_grid = common.on_grid(_array(frames), numpy.nan_to_num(_array(key), nan=0.0), 0.005, count)
    return numpy.asarray(on_grid.astype(numpy.float32), dtype=numpy.float64)


@pytest.mark.env
def test_member_phonation_f0_track_parity(real_worker: RealWorkers) -> None:
    """The f0 and strength tracks are 1.x's frames on the `k * hop` grid, 0 where 1.x had NaN."""
    assert numpy.array_equal(_track(real_worker, "f0_hz"), _golden_on_grid("f0_times", "f0_hz", 400))
    assert numpy.array_equal(_track(real_worker, "f0_strength"), _golden_on_grid("f0_times", "f0_strength", 400))


@pytest.mark.env
def test_member_phonation_hnr_track_parity(real_worker: RealWorkers) -> None:
    """The harmonics-to-noise track is 1.x's frames on the `k * hop` grid."""
    assert numpy.array_equal(_track(real_worker, "hnr_db"), _golden_on_grid("hnr_times", "hnr_db", 400))


@pytest.mark.env
def test_member_phonation_formant_track_parity(real_worker: RealWorkers) -> None:
    """F1 to F4 and their bandwidths are 1.x's frames on the `k * hop` grid, 0 where 1.x had NaN."""
    for key in [f"{p}{k}_hz" for p in ("f", "b") for k in range(1, 5)]:
        assert numpy.array_equal(_track(real_worker, key), _golden_on_grid("formant_times", key, 400)), key
