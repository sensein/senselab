"""The `pyannote` backend of `audio.diarize`: its turns, faults, model and the isolated worker's contract."""

import subprocess
import types
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_diarization import pyannote as pa
from senselab.audio.tasks.speaker_diarization import (
    pyannote_backend,
)
from senselab.audio.tasks.speaker_diarization import turns as turns_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
SINCNET_STEP_NS = 16_875_000  # invariant: 270 samples at 16 kHz, SincNet's strides 10 * 3 * 3 * 3
PARAMS: dict[str, Any] = {"num_speakers": None, "min_speakers": None, "max_speakers": None, "backend_params": {}}
PYANNOTE = next(b for b in REGISTRY.backends("audio.diarize") if b.name == "pyannote")


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two results hold equal turns."""
    x, y = a["outputs"]["turns"], b["outputs"]["turns"]
    return x.keys() == y.keys() and all(numpy.array_equal(x[k], y[k]) for k in x)


def _run(items: list[dict[str, Any]], faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = pa.load({"stub": True, "device": "cpu"})
    return pa.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


@pytest.mark.contract
def test_turns_are_intervals_on_the_audios_clock() -> None:
    """The output round-trips as `intervals@3.0`, ordered, inside the audio, labelled by speaker."""
    audio = _tone(2.0)
    wired = _run([_item("a", audio)])[0]["outputs"]["turns"]
    out = from_wire_form(wired)
    assert isinstance(out, Intervals)
    assert out.clock_id == audio.anchor.clock_id and len(out.label) == 2
    assert list(out.start_ns) == sorted(out.start_ns) and int(out.end_ns.max()) <= 2_000_000_000


@pytest.mark.logic
def test_speaker_hint_sets_the_count_and_unset_hints_are_not_passed() -> None:
    """`num_speakers` reaches the model; silence-length audio gives an empty table, not a fault."""
    wired = _run([_item("a", _tone(3.0))], num_speakers=3)[0]["outputs"]["turns"]
    assert len(wired["label"]) == 3
    assert turns_wire.intervals([], "c", 0, SINCNET_STEP_NS)["label"].size == 0


@pytest.mark.logic
def test_turns_are_clamped_and_ordered() -> None:
    """Out-of-range and unordered turns become ordered integer ns inside `[0, duration]`."""
    wired = turns_wire.intervals([("B", 0.5, 9.0), ("A", -1.0, 0.25)], "c", 1_000_000_000, SINCNET_STEP_NS)
    assert list(wired["label"]) == ["A", "B"]
    assert list(wired["start_ns"]) == [0, 500_000_000] and list(wired["end_ns"]) == [250_000_000, 1_000_000_000]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_tone(channels=2), "mono"), (_tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_below_the_declared_minimum_is_a_content_fault() -> None:
    """One sample under the declared minimum fails as a content fault; the minimum itself is diarized."""
    n = -(-pa.MIN_INPUT_NS * pa.EXPECTED_RATE // 1_000_000_000)
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert n == 991 and isinstance(short["error"], ContentFault) and "outputs" in ok


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert _same(faulted[2], clean[2])


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """A backend param the worker does not know is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _tone())], backend_params={"bogus": 1})


@pytest.mark.logic
def test_the_settings_given_reach_the_model_and_the_others_keep_their_defaults() -> None:
    """The declared defaults are those of the worker; a given one replaces its own alone, and the counts are a note."""
    seen: list[Any] = []

    class Model:
        time_step_ns = SINCNET_STEP_NS

        def diarize(self, samples: Any, hints: Any, exclusive: bool, grouping: Any) -> Any:  # noqa: ANN401
            seen.append((exclusive, grouping))
            return [], {pa.WINDOW_VOICES: 9, pa.NOT_GROUPED: 4}

    declared = pyannote_backend.PyannoteParams().model_dump()
    assert declared == {"exclusive": True, **pa.GROUPING}
    for given in (declared, {}, {"speaker_penalty": 2}):
        [result] = pa.handle(pa.State(Model()), [_item("a", _tone())], {**PARAMS, "backend_params": given})
        assert result["notes"] == [{"backend": "pyannote", "counts": {pa.WINDOW_VOICES: 9, pa.NOT_GROUPED: 4}}]
    assert seen == [(True, pa.GROUPING)] * 2 + [(True, {**pa.GROUPING, "speaker_penalty": 2.0})]


@pytest.mark.logic
def test_a_setting_takes_what_the_library_takes() -> None:
    """The two weights have no upper limit. A share of 0 would take silence for voices, and a penalty divides."""
    take = pyannote_backend.PyannoteParams.model_validate
    assert take({"evidence_weight": 3, "speaker_penalty": 15}).speaker_penalty == 15
    for name, value in (
        ("evidence_weight", -1),
        ("speaker_penalty", 0),
        ("min_active_ratio", 0),
        ("min_active_ratio", 1.1),
    ):
        with pytest.raises(ValidationError, match=name):
            take({name: value})


@pytest.mark.logic
def test_voices_are_chosen_by_the_share_given_and_the_rest_are_counted() -> None:
    """The clustering's own method makes the choice, at its own share until another is set."""

    class Clustering:
        def filter_embeddings(self, embeddings: Any, segmentations: Any = None, min_active_ratio: float = 0.2) -> Any:  # noqa: ANN401
            window, voice = numpy.where(segmentations.data.mean(axis=1) >= min_active_ratio)
            return embeddings[window, voice], window, voice

    clustering, heard = Clustering(), numpy.zeros((2, 10, 3))
    heard[0, :5, 0] = heard[0, 5:6, 1] = heard[1, :3, 2] = 1
    windows = types.SimpleNamespace(data=heard)
    voices = pa.WindowVoices(clustering)
    assert voices.min_active_ratio == 0.2
    for share, left_out, taken in ((0.2, 1, 2), (0.4, 2, 1), (0.01, 0, 3)):
        voices.min_active_ratio = share
        chosen, *_ = clustering.filter_embeddings(numpy.ones((2, 3, 4)), segmentations=windows)
        assert voices.counts == {pa.WINDOW_VOICES: 3, pa.NOT_GROUPED: left_out} and len(chosen) == taken


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": pa.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            pa.load(init)


@pytest.mark.contract
def test_backend_serves_the_community_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `pyannote` over the default `audio.diarize` model, placed by its worker sources."""
    spec = PYANNOTE
    assert spec.name == "pyannote" and spec.models == (pa.MODEL_ID,) and spec.batch_invariant
    assert spec.min_input_ns == pa.MIN_INPUT_NS
    assert spec.env.kind == "isolated" and spec.env.name == "pyannote" and spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(pa.MODEL_ID)
    assert list(entry.backends) == ["pyannote"] and list(entry.stacks) == [spec.stack] and entry.license.gated
    placed = resolve_execution(
        REGISTRY.spec("audio.diarize"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "pyannote"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.diarize::", "pyannote::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' turns unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.diarize", "pyannote")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert _same(faulted[0], clean[0]) and _same(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
@pytest.mark.parametrize("exclusive", [True, False])
def test_edge_inputs_with_real_weights(real_worker: RealWorkers, exclusive: bool) -> None:
    """One sample, silence, clipping, long input and wrong rates each give turns or a typed fault."""
    worker = real_worker("audio.diarize", "pyannote")
    params = {**PARAMS, "backend_params": {"exclusive": exclusive}}
    cases = {
        "one-sample": _tone(1 / 16000),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "long": _tone(70.0),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {n: _item(n, a) for n, a in cases.items()}, params)
    assert all(isinstance(from_wire_form(o["turns"]), Intervals) for o in outputs.values())


@pytest.mark.env
@pytest.mark.model
def test_declared_minimum_is_the_loaded_models_receptive_field(real_worker: RealWorkers) -> None:
    """In the backend's env, the segmentation model's receptive field is `SEGMENTATION_RECEPTIVE_FIELD_SAMPLES`."""
    spec = PYANNOTE
    entry = CATALOGUE.entry(pa.MODEL_ID)
    python = packaged().open_env(spec, real_worker.profile, real_worker.device).python
    code = (
        "import os, sys\n"
        "from pyannote.audio import Pipeline\n"
        "p = Pipeline.from_pretrained(sys.argv[1], revision=sys.argv[2], token=os.environ.get('HF_TOKEN'))\n"
        "print(p._segmentation.model.receptive_field_size(num_frames=1))\n"
    )
    done = subprocess.run(
        [python, "-c", code, entry.id, entry.revision], capture_output=True, text=True, check=True, timeout=1200
    )
    assert int(done.stdout.split()[-1]) == pa.SEGMENTATION_RECEPTIVE_FIELD_SAMPLES


@pytest.mark.logic
def test_turns_state_the_segmentation_models_frame_step() -> None:
    """Turns carry the step of the segmentation model's frames, `SEGMENTATION_STEP_SAMPLES` at the model's rate."""
    [result] = _run([_item("a", _tone(2.0))])
    turns = from_wire_form(result["outputs"]["turns"])
    assert isinstance(turns, Intervals)
    step = turns_wire.frame_step_ns(pa.SEGMENTATION_STEP_SAMPLES, pa.EXPECTED_RATE)
    assert turns.time_step_ns == step == SINCNET_STEP_NS


@pytest.mark.env
@pytest.mark.model
def test_declared_frame_step_is_the_loaded_models(real_worker: RealWorkers) -> None:
    """In the backend's env the segmentation model's frame step is `SEGMENTATION_STEP_SAMPLES`, and turns carry it."""
    spec = PYANNOTE
    entry = CATALOGUE.entry(pa.MODEL_ID)
    python = packaged().open_env(spec, real_worker.profile, real_worker.device).python
    code = (
        "import os, sys\n"
        "from pyannote.audio import Pipeline\n"
        "p = Pipeline.from_pretrained(sys.argv[1], revision=sys.argv[2], token=os.environ.get('HF_TOKEN'))\n"
        "m = p._segmentation.model\n"
        "print(m.receptive_field_size(num_frames=2) - m.receptive_field_size(num_frames=1), m.hparams.sample_rate)\n"
    )
    done = subprocess.run(
        [python, "-c", code, entry.id, entry.revision], capture_output=True, text=True, check=True, timeout=1200
    )
    step, rate = (int(x) for x in done.stdout.split()[-2:])
    assert (step, rate) == (pa.SEGMENTATION_STEP_SAMPLES, pa.EXPECTED_RATE)
    [result] = real_worker("audio.diarize", "pyannote").run([_item("a", _tone(3.0))], PARAMS)
    assert result["outputs"]["turns"]["time_step_ns"] == turns_wire.frame_step_ns(step, rate)
