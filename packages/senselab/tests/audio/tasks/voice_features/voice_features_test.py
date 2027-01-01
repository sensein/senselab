"""`audio.voice_features`: its summaries and tracks, refusals, columns and backends, on the stub and against 1.x."""

import hashlib
import json
from collections.abc import Callable, Sequence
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
from senselab_core.kernel.results import Events, Intervals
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
    "praat_speech_rate",
    "praat_pitch_values",
    "praat_pitch_descriptors",
    "praat_intensity_descriptors",
    "praat_harmonicity_descriptors",
    "praat_slope_tilt",
    "praat_cpp_descriptors",
    "praat_f1f2_formants_bandwidths",
    "praat_spectral_moments",
    "praat_audio_duration",
    "praat_jitter",
    "praat_shimmer",
    "praat_praat_parselmouth_features_from_audios",
    "opensmile_features",
    "phonation_hnr_track",
    "phonation_period_marks",
    "phonation_f0_track",
    "phonation_formant_track",
}
"""The C-5 members ported here."""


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
    assert (tracks.cause_class, tracks.cause) == ("content", "not-requested")
    assert summary.start_ns.tolist() == [0] and summary.end_ns.tolist() == [1_500_000_000]
    assert summary.clock_id == audio.anchor.clock_id and summary.value_names == tuple(names)
    assert summary.values is not None and summary.values.shape == (1, 2) and numpy.isfinite(summary.values).all()
    assert summary.time_step_ns == (5_000_000 if backend == "praat" else 62_500)


@pytest.mark.logic
def test_speech_rate_summary_gives_nuclei_as_events_on_the_audios_clock() -> None:
    """A summary asking for a speech-rate feature also gives `nuclei` as `Events`, finite and in order."""
    audio = _audio(_tone(1.5))
    out = _run("praat", [_item("a", audio)], features=["speaking_rate", "mean_pause_dur"])[0]["outputs"]
    nuclei = from_wire_form(out["nuclei"])
    assert isinstance(nuclei, Events) and nuclei.clock_id == audio.anchor.clock_id
    assert nuclei.time_step_ns == 16_000_000 and (numpy.diff(nuclei.time_ns) > 0).all()
    assert nuclei.value is not None and numpy.isfinite(nuclei.value).all()
    assert isinstance(from_wire_form(out["period_marks"]), Absent)


@pytest.mark.logic
def test_a_summary_without_a_speech_rate_feature_has_no_nuclei() -> None:
    """`nuclei` is not requested when no speech-rate feature is, and the default summary asks for all of them."""
    out = _run("praat", [_item("a", _audio(_tone()))], features=["duration"])[0]["outputs"]
    assert isinstance(from_wire_form(out["nuclei"]), Absent)
    default = _run("praat", [_item("a", _audio(_tone()))])[0]["outputs"]
    assert not isinstance(from_wire_form(default["nuclei"]), Absent)


@pytest.mark.logic
def test_period_marks_are_events_of_period_durations_on_the_audios_clock() -> None:
    """A track call asking for `period_marks` gives them as `Events` whose value is each period, in s."""
    audio = _audio(_tone(1.0))
    out = _run("praat", [_item("a", audio)], output="track", features=["period_marks"])[0]["outputs"]
    marks = from_wire_form(out["period_marks"])
    assert isinstance(marks, Events) and marks.clock_id == audio.anchor.clock_id
    assert marks.time_step_ns == 62_500 and (numpy.diff(marks.time_ns) > 0).all()
    assert marks.value is not None and numpy.allclose(marks.value, 0.008)
    assert isinstance(from_wire_form(out["tracks"]), Absent)


@pytest.mark.logic
def test_period_marks_beside_a_track_keep_the_tracks() -> None:
    """Asking for `period_marks` with a track feature gives both the tracks and the marks."""
    out = _run("praat", [_item("a", _audio(_tone()))], output="track", features=["hnr_db", "period_marks"])[0]
    assert isinstance(_recording(out["outputs"]["tracks"]).groups["hnr"], IrregularGroup)
    assert isinstance(from_wire_form(out["outputs"]["period_marks"]), Events)


@pytest.mark.logic
@pytest.mark.parametrize("backend", ["praat", "opensmile"])
def test_every_output_is_given_by_a_backend_and_opensmile_gives_no_events(backend: str) -> None:
    """Both outputs are present in every result; `opensmile` gives neither `nuclei` nor `period_marks`."""
    out = _run(backend, [_item("a", _audio(_tone()))])[0]["outputs"]
    assert set(out) == {"features", "tracks", "nuclei", "period_marks"}
    if backend == "opensmile":
        assert isinstance(from_wire_form(out["nuclei"]), Absent)
        assert isinstance(from_wire_form(out["period_marks"]), Absent)


@pytest.mark.logic
def test_events_wire_holds_whole_ns_times_and_no_value_when_none() -> None:
    """An `Events` wire form rounds its times to ns, numbers its rows, and carries no value when none is given."""
    wire = common.events_wire([0.0000000004, 0.0150000006], None, "clk", 62_500)
    found = from_wire_form(wire)
    assert isinstance(found, Events)
    assert found.time_ns.tolist() == [0, 15_000_001] and found.value is None and found.label.tolist() == [0, 1]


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
def test_hop_length_is_the_step_of_the_praat_frame_times_and_the_f0_step_is_fcpes_in_exact_ns() -> None:
    """A hop of 0.01 s puts the hnr frames 10_000_000 ns apart; f0 sits at FCPE's fixed 10 ms whatever the hop."""
    audio = _audio(_tone(1.0))
    for hop, step in ((0.01, 10_000_000), (0.004, 4_000_000)):
        out = _run("praat", [_item("a", audio)], output="track", features=["hnr_db", "f0_hz"], hop_length_s=hop)
        recording = _recording(out[0]["outputs"]["tracks"])
        hnr, f0 = _irregular(recording, "hnr"), _irregular(recording, "f0")
        assert numpy.unique(numpy.diff(hnr.timestamps_ns)).tolist() == [step] and hnr.timestamps_ns[0] == step // 2
        assert numpy.unique(numpy.diff(f0.timestamps_ns)).tolist() == [round(pr.FCPE_HOP_SECONDS * NS)]
    assert common.ns_of(0.0012345678) == 1_234_568 and common.ns_of(0.0012345674) == 1_234_567


@pytest.mark.logic
def test_a_hop_is_refused_at_plan_time_where_the_f0_track_is_asked_for() -> None:
    """FCPE's step is fixed at 10 ms: a `hop_length_s` with the f0 track (named, or all by default) is refused."""
    spec = _backend("audio.voice_features", "praat")
    for features in (None, ("f0_hz",), ("hnr_db", "f0_strength")):
        refused = spec.unsupported(VoiceFeaturesParams(output="track", features=features, hop_length_s=0.005))
        assert len(refused) == 1 and "hop_length_s=0.005" in refused[0] and "10 ms" in refused[0], features
    for allowed in (
        {"output": "track", "features": ("hnr_db", "f1_hz"), "hop_length_s": 0.005},
        {"output": "track", "features": ("f0_hz",)},
        {"output": "summary", "hop_length_s": 0.005},
    ):
        assert spec.unsupported(VoiceFeaturesParams(**allowed)) == [], allowed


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
    ("pitch_range_from_fcpe", "1"),
    ("mean_f0_hertz", "Hz"),
    ("std_f0_hertz", "Hz"),
    ("mean_intensity_db", "dB"),
    ("std_intensity_db", "dB"),
    ("range_ratio_intensity", "1"),
    ("mean_hnr_db", "dB"),
    ("std_hnr_db", "dB"),
    ("hnr_frames_left_out", "1"),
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
    ("jitter_periods_left_out", "1"),
    ("local_shimmer", "1"),
    ("localDB_shimmer", "dB"),
    ("apq3_shimmer", "1"),
    ("apq5_shimmer", "1"),
    ("apq11_shimmer", "1"),
    ("dda_shimmer", "1"),
    ("shimmer_periods_left_out", "1"),
    ("time_without_periods", "1"),
    ("mean_cpp", "dB"),
    ("std_dev_cpp", "dB"),
    ("cpp_frames", "1"),
    ("speaking_rate", "1/s"),
    ("articulation_rate", "1/s"),
    ("phonation_ratio", "1"),
    ("pause_rate", "1/s"),
    ("mean_pause_dur", "s"),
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


def _agrees_with_frames(
    real_worker: RealWorkers,
    reference: dict[str, Any],
    audio: Audio,
    which: set[str],
    **given: Any,  # noqa: ANN401
) -> None:
    """Each track group of `which` has the committed golden's frame times exactly and its values under `CROSS_HOST`."""
    for group in ("hnr", "formants"):
        rows = [(name, frames) for g, name, frames in TRACK_FRAMES if g == group]
        if group not in which:
            continue
        names = [n for n, _ in rows]
        actual = _real(real_worker, "praat", audio, output="track", features=names, **given)["tracks"]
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


def _golden_range(reference: dict[str, Any]) -> dict[str, Any]:
    """Return the params that hand 2.x the f0 range 1.x derived, so that Praat measures at the range of `reference`."""
    return {"f0_range_hz": [reference["pitch_floor"], reference["pitch_ceiling"]]}


def _parity(real_worker: RealWorkers, members: set[str], features: list[str]) -> None:
    inventory = {m.name: m for g in load_inventory(MEMBERS).groups for m in g.members}
    assert {inventory[n].status for n in members} == {"ported"}
    _agrees_with_summary(
        real_worker, GOLDEN["summary"], _audio(voice_signals.voiced()), features, **_golden_range(GOLDEN["summary"])
    )


SUMMARY_GROUP = {name: group for name, (group, _) in pr.SUMMARY.items()}


def _ported(features: Sequence[str]) -> list[str]:
    """Return the features of `features` that 1.x also gives and Praat measures, so f0 and the range are left out."""
    return [f for f in features if f in GOLDEN["summary"] and SUMMARY_GROUP[f] not in {"pitch", "range"}]


@pytest.mark.env
def test_the_range_columns_say_fcpe_gave_the_range_of_a_voiced_recording(real_worker: RealWorkers) -> None:
    """On the voiced fixture the range is FCPE's rule, from FCPE's voiced frames, and not 1.x's narrowing."""
    summary = _golden_summary(
        real_worker, ["pitch_floor", "pitch_ceiling", "pitch_frames", "pitch_range_fell_back", "pitch_range_from_fcpe"]
    )
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert got["pitch_range_from_fcpe"] == 1.0 and got["pitch_range_fell_back"] == 0.0 and got["pitch_frames"] > 50
    assert 50.0 <= got["pitch_floor"] < 120.0 and 140.0 < got["pitch_ceiling"] <= 600.0


@pytest.mark.env
def test_member_praat_pitch_descriptors_are_fcpes_and_close_to_1xs(real_worker: RealWorkers) -> None:
    """The mean f0 of a voice gliding 120 to 140 Hz is FCPE's, within 2 Hz of 1.x's; the deviation is finite."""
    summary = _golden_summary(real_worker, ["mean_f0_hertz", "std_f0_hertz"])
    assert summary.values is not None
    mean, std = summary.values[0].tolist()
    assert abs(mean - GOLDEN["summary"]["mean_f0_hertz"]) < 2.0 and 0.0 < std < 20.0


@pytest.mark.env
def test_member_praat_intensity_descriptors_parity(real_worker: RealWorkers) -> None:
    """The intensity mean, deviation and extreme ratio equal 1.x's."""
    _parity(
        real_worker,
        {"praat_intensity_descriptors"},
        ["mean_intensity_db", "std_intensity_db", "range_ratio_intensity"],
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
    """Over 1.x's own range every Praat feature of the task's default equals 1.x's composite; f0 is FCPE's."""
    members = {"praat_praat_parselmouth_features_from_audios"}
    _parity(real_worker, members, _ported(list(pr.SUMMARY)))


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


def _track_of(
    real_worker: RealWorkers,
    audio: Audio,
    group: str,
    name: str,
    **given: Any,  # noqa: ANN401
) -> tuple[list[int], numpy.ndarray]:
    out = _real(real_worker, "praat", audio, output="track", features=[name], **given)
    found = _irregular(_recording(out["tracks"]), group)
    row = [c.name for c in found.channels].index(name)
    return found.timestamps_ns.tolist(), numpy.asarray(found.data[row], dtype=numpy.float64)


TRACK_FRAMES = [("hnr", "hnr_db", "hnr_times")] + [
    ("formants", f"{p}{k}_hz", "formant_times") for p in ("f", "b") for k in range(1, 5)
]
"""Each Praat track: its group, its channel and the 1.x frame times it was taken at; f0 is FCPE's."""


def _same_frames(
    real_worker: RealWorkers,
    reference: dict[str, Any],
    audio: Audio,
    which: set[str],
    **given: Any,  # noqa: ANN401
) -> None:
    for group, name, frames in TRACK_FRAMES:
        if group not in which:
            continue
        times, values = _track_of(real_worker, audio, group, name, **given)
        want_times, want = _golden_frames(reference, frames, name)
        assert times == want_times, name
        assert numpy.array_equal(values, want, equal_nan=True), name


@pytest.mark.env
def test_member_phonation_hnr_track_parity(real_worker: RealWorkers) -> None:
    """Over 1.x's range the harmonics-to-noise track is 1.x's frames at 1.x's times, Praat's -200 dB a missing value."""
    _agrees_with_frames(
        real_worker, GOLDEN, _audio(voice_signals.voiced()), {"hnr"}, **_golden_range(GOLDEN["summary"])
    )


@pytest.mark.env
def test_member_phonation_formant_track_parity(real_worker: RealWorkers) -> None:
    """F1 to F4 and their bandwidths are 1.x's frames at 1.x's frame times, NaN where 1.x had NaN."""
    _agrees_with_frames(real_worker, GOLDEN, _audio(voice_signals.voiced()), {"formants"})


ODD_SAMPLES = 16_021
"""A length that is not a whole number of hops, as in the reference of `GOLDEN["odd"]`."""


@pytest.mark.env
def test_tracks_and_summary_of_a_length_off_the_hop_equal_1x_frame_for_frame(real_worker: RealWorkers) -> None:
    """At 16021 samples Praat's frames sit off the `k * hop` instants; over 1.x's range they are still 1.x's."""
    audio = _audio(voice_signals.voiced()[:ODD_SAMPLES])
    odd = GOLDEN["odd"]["summary"]
    _agrees_with_frames(real_worker, GOLDEN["odd"], audio, {"hnr", "formants"}, **_golden_range(odd))
    _agrees_with_summary(real_worker, odd, audio, _ported(list(pr.SUMMARY)), **_golden_range(odd))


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
    ranged = {k for k, (group, _) in pr.SUMMARY.items() if group in pr.READS_RANGE | {"pitch", "range"}}
    assert all(numpy.isnan(row[k]) for k in ranged)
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
    derived = ["pitch_frames", "pitch_range_fell_back", "pitch_range_from_fcpe"]
    assert numpy.isnan([row[n] for n in derived]).all() and row["pitch_frames_outside_range"] == 0.0
    assert abs(row["mean_f0_hertz"] - 200.0) < 1.0


def _interior(name: str) -> tuple[float, float]:
    """Return the part of excursion `name` whose analysis windows lie wholly inside the excursion, in seconds."""
    _, _, start = voice_signals.EXCURSIONS[name]
    margin = 0.03
    return start + margin, start + voice_signals.EXCURSION_LENGTH_S - margin


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_fcpe_recovers_a_brief_excursion_in_the_f0_track(real_worker: RealWorkers, name: str) -> None:
    """Within the excursion every f0 frame is a number within 5% of its f0: FCPE follows it, no octave error."""
    brief = voice_signals.EXCURSIONS[name][1]
    audio = _audio(voice_signals.excursion(name))
    group = _irregular(
        _recording(_real(real_worker, "praat", audio, output="track", features=["f0_hz"])["tracks"]), "f0"
    )
    low, high = _interior(name)
    inside = (group.timestamps_ns >= low * NS) & (group.timestamps_ns < high * NS)
    f0 = group.data[0][inside]
    assert f0.size >= 6 and numpy.isfinite(f0).all()
    assert numpy.abs(f0 / brief - 1.0).max() < 0.05


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_the_range_of_an_excursion_voice_holds_the_excursion_and_comes_from_fcpe(
    real_worker: RealWorkers, name: str
) -> None:
    """The range FCPE gives reaches past both the steady f0 and the excursion, and no frame is left outside."""
    base, brief, _ = voice_signals.EXCURSIONS[name]
    names = ["pitch_floor", "pitch_ceiling", "pitch_range_from_fcpe", "pitch_frames_outside_range"]
    summary = _intervals(_real(real_worker, "praat", _audio(voice_signals.excursion(name)), features=names)["features"])
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert got["pitch_range_from_fcpe"] == 1.0
    assert got["pitch_floor"] <= min(base, brief) and got["pitch_ceiling"] >= max(base, brief)


@pytest.mark.env
def test_the_threshold_decides_which_frames_of_the_f0_track_are_voiced(real_worker: RealWorkers) -> None:
    """A higher threshold voices a subset of the frames a lower one does, and on a voice with a pause fewer."""
    audio = _audio(voice_signals.voiced())
    voiced = {}
    for threshold in (0.01, 0.3, 0.9):
        backend = {
            "backend_params": praat_backend.PraatParams(fcpe_voicing_threshold=threshold).model_dump(mode="json")
        }
        track = _recording(_real(real_worker, "praat", audio, output="track", features=["f0_hz"], **backend)["tracks"])
        voiced[threshold] = numpy.isfinite(_irregular(track, "f0").data[0])
    assert (voiced[0.3] <= voiced[0.01]).all() and (voiced[0.9] <= voiced[0.3]).all()
    assert voiced[0.9].sum() < voiced[0.01].sum()


@pytest.mark.env
def test_fcpe_gives_each_recording_the_same_values_alone_and_in_a_batch(real_worker: RealWorkers) -> None:
    """Three recordings of different lengths in one call give what each gives alone, summary and f0 track."""
    audios = [_audio(voice_signals.voiced(seconds)) for seconds in (1.0, 1.7, 2.4)]
    items = [_item(f"i{n}", a) for n, a in enumerate(audios)]
    for given in ({}, {"output": "track", "features": ["f0_hz", "f0_strength"]}):
        batched = real_worker("audio.voice_features", "praat").run(items, _params("praat", **given))
        for item, many in zip(items, batched, strict=True):
            [alone] = real_worker("audio.voice_features", "praat").run([item], _params("praat", **given))
            assert _same(alone, many)


@pytest.mark.env
@pytest.mark.parametrize("name", list(voice_signals.EXCURSIONS))
def test_over_one_explicit_range_pass_2_equals_1x(real_worker: RealWorkers, name: str) -> None:
    """Given 1.x's floor and ceiling, 2.x gives 1.x's pass-2 features; f0 is FCPE's."""
    reference = GOLDEN["excursions"][name]
    audio = _audio(voice_signals.excursion(name))
    features = _ported(list(pr.SUMMARY))
    _agrees_with_summary(real_worker, reference["summary"], audio, features, f0_range_hz=reference["range"])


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


def _glide(
    start_hz: float, end_hz: float, seconds: float = 1.0
) -> tuple[numpy.ndarray, Callable[[numpy.ndarray], numpy.ndarray]]:
    """A harmonic tone gliding linearly from `start_hz` to `end_hz`, and its f0 in Hz at a time in seconds."""

    def f0_at(t: numpy.ndarray) -> numpy.ndarray:
        return start_hz + (end_hz - start_hz) * t / seconds

    t = numpy.arange(round(seconds * 16000)) / 16000
    phase = 2 * numpy.pi * numpy.cumsum(f0_at(t)) / 16000
    tone = sum(numpy.sin(k * phase) / k for k in range(1, 5))
    return numpy.asarray(0.2 * tone, dtype=numpy.float32), f0_at


@pytest.mark.env
@pytest.mark.parametrize(("start_hz", "end_hz"), [(100.0, 400.0), (400.0, 100.0)])
def test_each_f0_frame_is_labelled_with_the_time_its_f0_is_that_of(
    real_worker: RealWorkers, start_hz: float, end_hz: float
) -> None:
    """On a 300 Hz per second glide a frame's f0 is the glide's at its label within 0.8 Hz; 5 ms is 1.5 Hz."""
    samples, f0_at = _glide(start_hz, end_hz)
    group = _irregular(
        _recording(_real(real_worker, "praat", _audio(samples), output="track", features=["f0_hz"])["tracks"]), "f0"
    )
    times = group.timestamps_ns / NS
    inside = (times > 0.15) & (times < 0.85) & numpy.isfinite(group.data[0])
    assert inside.sum() > 50
    error = group.data[0][inside] - f0_at(times[inside])
    assert abs(error.mean()) < 0.8 and numpy.abs(error).mean() < 0.8, (error.mean(), numpy.abs(error).mean())


def _harmonic_tone(hertz: float, seconds: float = 1.5) -> numpy.ndarray:
    t = numpy.arange(round(seconds * 16000)) / 16000
    tone = sum(numpy.sin(2 * numpy.pi * hertz * k * t) / k for k in range(1, 4))
    return numpy.asarray(0.2 * tone, dtype=numpy.float32)


@pytest.mark.env
@pytest.mark.parametrize("hertz", [30.0, 45.0, 80.0, 400.0, 700.0, 900.0])
def test_a_tone_of_any_pitch_has_an_ordered_range_or_none_and_never_a_range_with_every_measure_missing(
    real_worker: RealWorkers, hertz: float
) -> None:
    """The range is in 50 to 600 Hz with its floor under its ceiling, or missing; a range means the measures exist."""
    names = ["pitch_floor", "pitch_ceiling", "pitch_range_from_fcpe", "mean_intensity_db", "mean_f0_hertz"]
    summary = _intervals(_real(real_worker, "praat", _audio(_harmonic_tone(hertz)), features=names)["features"])
    assert summary.values is not None
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    ranged = numpy.isfinite(got["pitch_floor"])
    assert ranged == numpy.isfinite(got["pitch_ceiling"]) == numpy.isfinite(got["mean_intensity_db"]), got
    if ranged:
        assert 50.0 <= got["pitch_floor"] < got["pitch_ceiling"] <= 600.0, got
    if numpy.isfinite(got["mean_f0_hertz"]):
        assert abs(got["mean_f0_hertz"] / hertz - 1.0) < 0.05, got


@pytest.mark.env
def test_a_given_range_leaves_the_f0_mean_and_track_alone_and_counts_the_voiced_frames_outside_it(
    real_worker: RealWorkers,
) -> None:
    """With [75, 125] on a voice gliding 120 to 140 Hz, FCPE's f0 is unchanged and the frames above 125 are counted."""
    audio = _audio(voice_signals.voiced())
    names = ["mean_f0_hertz", "std_f0_hertz", "pitch_frames_outside_range"]
    default = _intervals(_real(real_worker, "praat", audio, features=names)["features"])
    given = _intervals(_real(real_worker, "praat", audio, features=names, f0_range_hz=[75.0, 125.0])["features"])
    assert default.values is not None and given.values is not None
    assert given.values[0, :2].tolist() == default.values[0, :2].tolist()
    assert given.values[0, 2] > 20 and default.values[0, 2] == 0
    track = _real(real_worker, "praat", audio, output="track", features=["f0_hz"])["tracks"]
    ranged = _real(real_worker, "praat", audio, output="track", features=["f0_hz"], f0_range_hz=[75.0, 125.0])["tracks"]
    assert compare({"tracks": track}, {"tracks": ranged}, CROSS_HOST).agree


@pytest.mark.env
def test_fcpe_at_one_chunking_gives_the_same_output_twice(real_worker: RealWorkers) -> None:
    """9 s of speech-like audio in chunks of 2.5 s gives identical f0 and confidence on a second run."""
    audio = _audio(_chunked_item())
    chunked = {
        "backend_params": praat_backend.PraatParams(fcpe_chunk_s=2.5, fcpe_overlap_s=1.0).model_dump(mode="json")
    }
    names = {"output": "track", "features": ["f0_hz", "f0_strength"]}
    first = _irregular(_recording(_real(real_worker, "praat", audio, **names, **chunked)["tracks"]), "f0")
    second = _irregular(_recording(_real(real_worker, "praat", audio, **names, **chunked)["tracks"]), "f0")
    assert first.timestamps_ns.size > 800 and first.timestamps_ns.tolist() == second.timestamps_ns.tolist()
    assert numpy.array_equal(first.data, second.data, equal_nan=True)


@pytest.mark.env
def test_an_item_no_longer_than_the_chunk_equals_the_single_pass(real_worker: RealWorkers) -> None:
    """A 9 s item with a chunk of 9 s or of 240 s is one pass either way, so f0 and confidence are identical."""
    audio = _audio(_chunked_item())
    names = {"output": "track", "features": ["f0_hz", "f0_strength"]}
    tracks = []
    for chunk in (9.0, 240.0):
        backend = praat_backend.PraatParams(fcpe_chunk_s=chunk, fcpe_overlap_s=1.0).model_dump(mode="json")
        found = _real(real_worker, "praat", audio, **names, backend_params=backend)["tracks"]
        tracks.append(_irregular(_recording(found), "f0"))
    assert tracks[0].timestamps_ns.tolist() == tracks[1].timestamps_ns.tolist()
    assert numpy.array_equal(tracks[0].data, tracks[1].data, equal_nan=True)


def _chunked_item() -> numpy.ndarray:
    """9 s of speech-like audio: two voices and an excursion voice."""
    return numpy.concatenate(
        [voice_signals.voiced(3.0), voice_signals.excursion("120 to 330")[:48000], voice_signals.voiced(3.0)]
    )


SHARES = ["jitter_periods_left_out", "shimmer_periods_left_out", "time_without_periods", "hnr_frames_left_out"]


def _pulses(spread: float) -> numpy.ndarray:
    """Return two seconds of decaying pulses at 125 Hz whose periods and amplitudes vary by the share `spread`."""
    rng = numpy.random.default_rng(3)
    x, at = numpy.zeros(32000), 0.05
    decay = numpy.arange(400)
    pulse = numpy.exp(-decay / 60) * numpy.sin(2 * numpy.pi * 600 * decay / 16000)
    while at < 1.95:
        x[int(at * 16000) :][:400] += max(0.05, 1 + 3 * spread * rng.standard_normal()) * pulse
        at += 0.008 * max(0.4, 1 + spread * rng.standard_normal())
    return numpy.asarray(0.2 * x / numpy.abs(x).max())


@pytest.mark.env
def test_a_rough_voice_is_measured_on_fewer_of_its_periods_and_the_result_says_how_many(
    real_worker: RealWorkers,
) -> None:
    """Regular pulses are all compared; of irregular ones a share is not, and each share is a number beside it."""
    regular, rough = (
        _intervals(_real(real_worker, "praat", _audio(_pulses(spread)), features=SHARES)["features"]).values
        for spread in (0.0, 0.2)
    )
    assert regular is not None and rough is not None
    assert regular[0, :2].tolist() == [0.0, 0.0] and (rough[0, :3] > regular[0, :3]).all()
