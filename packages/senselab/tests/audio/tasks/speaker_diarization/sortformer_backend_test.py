"""The `sortformer` backend of `audio.diarize`: its turns, faults, model and the isolated worker's contract."""

import ast
import sys
import types
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_diarization import sortformer as sf
from senselab.audio.tasks.speaker_diarization import (
    sortformer_backend,
)
from senselab.audio.tasks.speaker_diarization import turns as turns_wire
from senselab_core.kernel.declare import REGISTRY, UnsupportedParams, call_identity
from senselab_core.kernel.identity import ModelRef, ResolvedModel
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import RunConfig, packaged
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

import senselab as sl

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
FRAME_NS = 80_000_000  # invariant: 8 mel hops of 10 ms, the model's frame
PARAMS: dict[str, Any] = {"num_speakers": None, "min_speakers": None, "max_speakers": None, "backend_params": {}}
MODELS = pytest.mark.parametrize(
    "model", ["nvidia/diar_sortformer_4spk-v1", "nvidia/diar_streaming_sortformer_4spk-v2"], ids=["v1", "v2"]
)
SORTFORMER = next(b for b in REGISTRY.backends("audio.diarize") if b.name == "sortformer")


def _declared() -> dict[str, Any]:
    """The params a call with no backend params sends."""
    return {**PARAMS, "backend_params": sortformer_backend.SortformerParams().model_dump()}


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    x, y = a["outputs"]["turns"], b["outputs"]["turns"]
    return x.keys() == y.keys() and all(numpy.array_equal(x[k], y[k]) for k in x)


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = sf.load({"stub": True, "device": "cpu"})
    return sf.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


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
def test_turns_state_the_models_frame_step() -> None:
    """Turns carry the model's frame, 8 mel hops of 10 ms."""
    [result] = _run([_item("a", _tone(2.0))])
    turns = from_wire_form(result["outputs"]["turns"])
    assert isinstance(turns, Intervals) and turns.time_step_ns == sf.FRAME_STEP_NS == FRAME_NS


@pytest.mark.logic
def test_model_lines_become_turns() -> None:
    """A model line `start end speaker` is a turn; overlapping speakers are kept, not merged."""
    lines = ["0.080 4.950 speaker_0", "1.200 2.000 speaker_1"]
    assert sf.turns_from_lines(lines) == [("speaker_0", 0.08, 4.95), ("speaker_1", 1.2, 2.0)]
    assert sf.turns_from_lines([]) == []


@pytest.mark.logic
@pytest.mark.parametrize("line", ["", "0.0 1.0", "0.0 1.0 speaker_0 extra", "a b speaker_0"])
def test_a_malformed_model_line_is_refused_not_skipped(line: str) -> None:
    """A line that is not `start end speaker` fails the item; dropping it would hide a turn."""
    with pytest.raises(ValueError, match="model line"):
        sf.turns_from_lines(["0.0 1.0 speaker_0", line])


@pytest.mark.logic
def test_a_turn_past_the_audio_is_clamped_to_it() -> None:
    """The model's last frame can end after the audio; turns end inside `[0, duration]`."""
    wired = turns_wire.intervals([("speaker_0", 0.0, 0.07)], "c", 25_000_000, FRAME_NS)
    assert list(wired["end_ns"]) == [25_000_000] and wired["time_step_ns"] == FRAME_NS


@pytest.mark.logic
def test_turns_are_ordered_by_start_then_end_then_speaker() -> None:
    """Turns come out by start, not by speaker name; ties break by end and then by speaker."""
    wired = turns_wire.intervals(
        [("B", 0.0, 1.0), ("A", 0.5, 1.0), ("C", 0.5, 0.75), ("A", 0.5, 0.75)], "c", 10**9, FRAME_NS
    )
    assert list(wired["label"]) == ["B", "A", "C", "A"] and list(wired["end_ns"]) == [
        10**9,
        750_000_000,
        750_000_000,
        10**9,
    ]


@pytest.mark.logic
def test_a_model_whose_feature_frames_differ_from_the_declared_minimum_is_refused_at_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load counts the model's own feature frames at the minimum and one sample under it."""
    for hop, message in ((320, "minimum"), (80, "minimum")):

        class Loaded:
            parameters = staticmethod(fake_parameters)
            _cfg = types.SimpleNamespace(
                encoder=types.SimpleNamespace(subsampling_factor=8),
                preprocessor=types.SimpleNamespace(window_stride=0.01),
            )
            preprocessor = types.SimpleNamespace(
                featurizer=types.SimpleNamespace(get_seq_len=lambda lengths, hop=hop: lengths // hop)
            )

            def eval(self) -> "Loaded":
                return self

        fakes = {
            "huggingface_hub": types.SimpleNamespace(hf_hub_download=lambda *a, **k: "/local/model.nemo"),
            "nemo": types.ModuleType("nemo"),
            "nemo.collections": types.ModuleType("nemo.collections"),
            "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
            "nemo.collections.asr.models": types.SimpleNamespace(
                SortformerEncLabelModel=types.SimpleNamespace(restore_from=lambda **k: Loaded())
            ),
        }
        for name, module in fakes.items():
            monkeypatch.setitem(sys.modules, name, module)
        pytest.importorskip("torch")
        with pytest.raises(ValueError, match=message):
            sf.load(
                {
                    "model": {"source": "hf", "id": sf.MODEL_ID, "identity": "ab" * 20},
                    "device": "cpu",
                    "dtype": "float32",
                }
            )


@pytest.mark.logic
def test_a_model_with_another_frame_is_refused_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame the load reads from the model must be the declared one: a model of 4 mel hops per frame fails."""
    commit = "ab" * 20

    class Loaded:
        parameters = staticmethod(fake_parameters)
        _cfg = types.SimpleNamespace(
            encoder=types.SimpleNamespace(subsampling_factor=4), preprocessor=types.SimpleNamespace(window_stride=0.01)
        )

        def eval(self) -> "Loaded":
            return self

    fakes = {
        "huggingface_hub": types.SimpleNamespace(hf_hub_download=lambda *a, **k: "/local/model.nemo"),
        "nemo": types.ModuleType("nemo"),
        "nemo.collections": types.ModuleType("nemo.collections"),
        "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.models": types.SimpleNamespace(
            SortformerEncLabelModel=types.SimpleNamespace(restore_from=lambda **k: Loaded())
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="frame"):
        sf.load({"model": {"source": "hf", "id": sf.MODEL_ID, "identity": commit}, "device": "cpu", "dtype": "float32"})


@pytest.mark.logic
@pytest.mark.parametrize("hint", ["num_speakers", "min_speakers", "max_speakers"])
def test_a_speaker_hint_is_refused_by_the_worker_and_the_plan(hint: str) -> None:
    """Sortformer takes no speaker count: the declaration refuses a hint and the worker defends it."""
    given: dict[str, Any] = {hint: 2}
    with pytest.raises(ValueError, match=hint):
        _run([_item("a", _tone())], **given)
    task = REGISTRY.spec("audio.diarize")
    assert SORTFORMER.unsupported(task.params.model_validate({hint: 2}))
    assert not SORTFORMER.unsupported(task.params.model_validate({}))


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
    n = -(-sf.MIN_INPUT_NS * sf.EXPECTED_RATE // 1_000_000_000)
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert n == 320 == sf.MIN_MEL_FRAMES * sf.MEL_HOP_SAMPLES
    assert isinstance(short["error"], ContentFault) and "outputs" in ok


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
def test_a_turn_may_not_end_above_the_probability_that_starts_it() -> None:
    """NeMo would switch such speech on and off at every step; one value given is compared with the other's default."""
    take = sortformer_backend.SortformerParams.model_validate
    for given, both in (
        ({"onset": 0.2}, "`offset` 0.5 is above `onset` 0.2"),
        ({"offset": 0.8}, "`offset` 0.8 is above `onset` 0.5"),
        ({"onset": 0.3, "offset": 0.4}, "`offset` 0.4 is above `onset` 0.3"),
    ):
        with pytest.raises(ValidationError, match=both):
            take(given)
    assert take({"onset": 0.2, "offset": 0.2}).offset == take({"onset": 0.8, "offset": 0.2}).offset == 0.2


@pytest.mark.logic
@pytest.mark.parametrize("speakers", [3, 4])
def test_the_thresholds_reach_the_model_and_four_speakers_are_noted(speakers: int) -> None:
    """The declared defaults are the worker's; the model tells four speakers apart, so four may be more."""
    seen: list[Any] = []

    class Model:
        time_step_ns, streaming_mode = FRAME_NS, False

        def diarize(self, samples: Any, thresholds: Any, streaming: Any) -> Any:  # noqa: ANN401, ARG002
            seen.append(thresholds)
            return [(f"speaker_{i}", i / 4, (i + 1) / 4) for i in range(speakers)]

    declared = sortformer_backend.SortformerParams().model_dump()
    assert {name: declared[name] for name in sf.THRESHOLDS} == sf.THRESHOLDS
    for given in (declared, {}, {"offset": 0.2}):
        [result] = sf.handle(sf.State(Model()), [_item("a", _tone())], {**PARAMS, "backend_params": given})
        noted = [{"backend": "sortformer", "counts": {sf.AT_SPEAKER_LIMIT: 1}}]
        assert result.get("notes") == (noted if speakers == sf.MAX_SPEAKERS else None)
    assert seen == [sf.THRESHOLDS] * 2 + [{"onset": 0.5, "offset": 0.2}]


STREAMING = "nvidia/diar_streaming_sortformer_4spk-v2"
# invariant: the model card's "very high latency" configuration, in frames of 80 ms
CARD_SETTINGS = {
    "chunk_len": 340,
    "chunk_right_context": 40,
    "fifo_len": 40,
    "spkcache_update_period": 300,
    "spkcache_len": 188,
}


@pytest.mark.logic
def test_four_speakers_are_noted_as_the_most_the_model_tells_apart() -> None:
    """Four speakers carry `at_speaker_limit`, and three do not."""

    class Model:
        time_step_ns, streaming_mode = FRAME_NS, False

        def __init__(self, speakers: int) -> None:
            self.speakers = speakers

        def diarize(self, samples: Any, thresholds: Any, streaming: Any) -> Any:  # noqa: ANN401, ARG002
            return [(f"speaker_{i}", i / self.speakers, (i + 1) / self.speakers) for i in range(self.speakers)]

    four = sf.handle(sf.State(Model(4)), [_item("a", _tone())], PARAMS)[0]
    three = sf.handle(sf.State(Model(3)), [_item("a", _tone())], PARAMS)[0]
    assert four.get("notes") == [{"backend": "sortformer", "counts": {sf.AT_SPEAKER_LIMIT: 1}}]
    assert "notes" not in three


@pytest.mark.logic
def test_the_streaming_settings_are_the_cards_and_reach_the_model() -> None:
    """The defaults are the card's for recorded files, the worker takes them, and each can be changed."""
    seen: list[Any] = []

    class Model:
        time_step_ns, streaming_mode = FRAME_NS, False

        def diarize(self, samples: Any, thresholds: Any, streaming: Any) -> Any:  # noqa: ANN401, ARG002
            seen.append(streaming)
            return []

    declared = sortformer_backend.SortformerParams().model_dump()
    assert declared == {**sf.THRESHOLDS, **CARD_SETTINGS} and tuple(CARD_SETTINGS) == sf.STREAMING_SETTINGS
    changed = sortformer_backend.SortformerParams(chunk_len=124).model_dump()
    for given in (declared, changed):
        sf.handle(sf.State(Model()), [_item("a", _tone())], {**PARAMS, "backend_params": given})
    assert seen == [CARD_SETTINGS, {**CARD_SETTINGS, "chunk_len": 124}]
    for name in CARD_SETTINGS:
        with pytest.raises(ValidationError, match=name):
            sortformer_backend.SortformerParams.model_validate({name: -1})


def _loaded(streaming_mode: bool, seen: list[dict[str, int]]) -> Any:  # noqa: ANN401 - a Model around a fake NeMo
    """Return a `Model` whose NeMo model records its streaming settings at each call."""

    class Modules:
        def _check_streaming_parameters(self) -> None:
            seen.append(dict(vars(self)))

    class Nemo:
        sortformer_modules = Modules()

        def __init__(self) -> None:
            self.streaming_mode = streaming_mode

        def diarize(self, audio: Any, override_config: Any) -> Any:  # noqa: ANN401, ARG002
            return [["0.0 1.0 speaker_0"]]

    model = object.__new__(sf.Model)
    model.model, model.time_step_ns = Nemo(), FRAME_NS
    return model


@pytest.fixture
def fake_nemo(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two NeMo modules `Model.diarize` imports."""
    for name, module in {
        "nemo": types.ModuleType("nemo"),
        "nemo.collections": types.ModuleType("nemo.collections"),
        "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.parts": types.ModuleType("nemo.collections.asr.parts"),
        "nemo.collections.asr.parts.mixins": types.ModuleType("nemo.collections.asr.parts.mixins"),
        "nemo.collections.asr.parts.mixins.diarization": types.SimpleNamespace(DiarizeConfig=types.SimpleNamespace),
        "nemo.collections.asr.parts.utils": types.ModuleType("nemo.collections.asr.parts.utils"),
        "nemo.collections.asr.parts.utils.vad_utils": types.SimpleNamespace(
            load_postprocessing_from_yaml=lambda path: types.SimpleNamespace()
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.logic
@pytest.mark.usefixtures("fake_nemo")
def test_a_streaming_model_gets_the_settings_and_a_whole_recording_model_none() -> None:
    """A model in NeMo's streaming mode has each setting set and checked; the other is left as it was."""
    for mode, expected in ((True, [CARD_SETTINGS]), (False, [])):
        seen: list[dict[str, int]] = []
        samples = numpy.zeros(16000, dtype=numpy.float32)
        assert _loaded(mode, seen).diarize(samples, sf.THRESHOLDS, CARD_SETTINGS)
        assert seen == expected


@pytest.mark.logic
@pytest.mark.usefixtures("fake_nemo")
def test_a_streaming_model_without_its_settings_is_refused() -> None:
    """The model file's own settings are never used in their place."""
    with pytest.raises(ValueError, match="fifo_len"):
        _loaded(True, []).diarize(
            numpy.zeros(16000, dtype=numpy.float32),
            sf.THRESHOLDS,
            {name: value for name, value in CARD_SETTINGS.items() if name != "fifo_len"},
        )


@pytest.mark.logic
@pytest.mark.parametrize(
    ("streaming_mode", "given", "counts"),
    [
        (False, {}, {}),
        (True, {}, {}),
        (False, {"chunk_len": 124, "fifo_len": 124}, {sf.SETTINGS_NOT_USED: 2}),
        (True, {"chunk_len": 124, "fifo_len": 124}, {sf.PERIOD_NOT_USED: 1}),
        (True, {"spkcache_update_period": 299}, {sf.PERIOD_NOT_USED: 1}),
        (True, {"spkcache_update_period": 340}, {}),
        (True, {"spkcache_update_period": 341}, {sf.PERIOD_NOT_USED: 1}),
    ],
)
def test_a_streaming_setting_that_the_model_does_not_use_is_noted(
    streaming_mode: bool, given: dict[str, int], counts: dict[str, int]
) -> None:
    """Version 1 uses none; a streaming model uses no update period outside the range that has an effect."""

    class Model:
        time_step_ns = FRAME_NS

        def __init__(self) -> None:
            self.streaming_mode = streaming_mode

        def diarize(self, samples: Any, thresholds: Any, streaming: Any) -> Any:  # noqa: ANN401, ARG002
            return []

    params = {**PARAMS, "backend_params": sortformer_backend.SortformerParams(**given).model_dump()}
    [result] = sf.handle(sf.State(Model()), [_item("a", _tone())], params)
    assert result.get("notes", []) == ([{"backend": "sortformer", "counts": counts}] if counts else [])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("chunk_len", "fifo_len", "expected"),
    [(340, 40, (300, 340)), (124, 124, (124, 248)), (6, 188, (4, 192)), (340, 0, (340, 340))],
)
def test_the_update_periods_that_differ_in_effect_are_those_nemo_keeps(
    chunk_len: int, fifo_len: int, expected: tuple[int, int]
) -> None:
    """At each end the frames NeMo moves from its queue are those of every period beyond that end."""

    def moved(period: int) -> list[int]:
        queued, out = 0, []
        for _ in range(100):  # more chunks than the longest queue here holds
            total = queued + chunk_len
            pop = min(max(period, total - fifo_len), total) if total > fifo_len else 0
            queued = total - pop
            out.append(pop)
        return out

    least, greatest = sf.update_periods(chunk_len, fifo_len)
    assert (least, greatest) == expected
    assert moved(1) == moved(least) and moved(greatest) == moved(greatest + 1000)
    if least < greatest:
        assert moved(least) != moved(least + 1) and moved(greatest - 1) != moved(greatest)


@pytest.mark.logic
def test_the_two_models_are_two_files_and_never_share_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each model's `.nemo` file has its repository's name, and the key of a call holds the model."""
    assert [sf.nemo_file(m) for m in SORTFORMER.models] == [f"{m.partition('/')[2]}.nemo" for m in SORTFORMER.models]
    first, second = (
        call_identity(
            REGISTRY.spec("audio.diarize"),
            SORTFORMER,
            params=REGISTRY.spec("audio.diarize").params(),
            backend_params=sortformer_backend.SortformerParams(),
            model=ResolvedModel(
                ref=ModelRef.parse(f"{entry.id}@{entry.revision}"), identity=entry.revision, license=entry.license
            ),
            profile_slices={},
        )
        for entry in (CATALOGUE.entry(m) for m in SORTFORMER.models)
    )
    assert first != second


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": sf.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            sf.load(init)


@pytest.mark.logic
def test_the_model_file_is_fetched_and_restored_at_the_pinned_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hub is asked for the `.nemo` file at the 40-hex commit, and that local file is what NeMo restores."""
    calls: dict[str, Any] = {}

    def fetch(repo: str, filename: str, **kwargs: Any) -> str:  # noqa: ANN401 - the hub's signature
        calls["fetch"] = (repo, filename, kwargs)
        return "/local/model.nemo"

    class Loaded:
        parameters = staticmethod(fake_parameters)
        _cfg = types.SimpleNamespace(
            encoder=types.SimpleNamespace(subsampling_factor=8), preprocessor=types.SimpleNamespace(window_stride=0.01)
        )
        preprocessor = types.SimpleNamespace(
            featurizer=types.SimpleNamespace(get_seq_len=lambda lengths: lengths // 160)
        )

        def eval(self) -> "Loaded":
            calls["eval"] = True
            return self

    class Sortformer:
        @staticmethod
        def restore_from(**kwargs: Any) -> Loaded:  # noqa: ANN401 - NeMo's signature
            calls["restore"] = kwargs
            return Loaded()

    commit = "ab" * 20
    fakes = {
        "huggingface_hub": types.SimpleNamespace(hf_hub_download=fetch),
        "nemo": types.ModuleType("nemo"),
        "nemo.collections": types.ModuleType("nemo.collections"),
        "nemo.collections.asr": types.ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.models": types.SimpleNamespace(SortformerEncLabelModel=Sortformer),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    torch = pytest.importorskip("torch")
    state = sf.load(
        {"model": {"source": "hf", "id": sf.MODEL_ID, "identity": commit}, "device": "cpu", "dtype": "float32"}
    )
    assert calls["fetch"][:2] == (sf.MODEL_ID, "diar_sortformer_4spk-v1.nemo") and calls["fetch"][2] == {
        "revision": commit
    }
    assert calls["restore"] == {"restore_path": "/local/model.nemo", "map_location": torch.device("cpu")}
    assert calls["eval"] and state.model.time_step_ns == FRAME_NS


@pytest.mark.logic
def test_the_worker_names_no_revision_but_the_models_identity() -> None:
    """Every `revision` the worker passes is the pinned commit the model dict carries, never a literal or a ref."""
    tree = ast.parse(Path(sf.__file__).read_text("utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    revisions = [kw.value for call in calls for kw in call.keywords if kw.arg == "revision"]
    assert revisions and all(ast.unparse(v) == "str(model['identity'])" for v in revisions)


@pytest.mark.contract
@pytest.mark.parametrize(
    ("model", "license_id", "commercial"),
    [(sf.MODEL_ID, "CC-BY-NC-4.0", "no"), (STREAMING, "CC-BY-4.0", "yes")],
    ids=["v1", "v2"],
)
def test_backend_serves_the_sortformer_models_and_declares_its_isolated_env(
    model: str, license_id: str, commercial: str
) -> None:
    """The `sortformer` backend serves both pinned models, each with its license, isolated in the `nemo` env."""
    spec = SORTFORMER
    assert spec.models == (sf.MODEL_ID, STREAMING) and spec.batch_invariant and spec.devices == ("cuda", "cpu")
    assert spec.min_input_ns == sf.MIN_INPUT_NS
    assert spec.env.kind == "isolated" and spec.env.name == "nemo" and spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(model)
    assert (
        list(entry.backends) == ["sortformer"]
        and list(entry.stacks) == [spec.stack]
        and entry.tasks == ("audio.diarize",)
    )
    assert (
        entry.license.expression == license_id
        and entry.license.commercial_use == commercial
        and not entry.license.gated
    )
    assert entry.license.source.startswith(f"{model} README.md at {entry.revision}")
    placed = resolve_execution(
        REGISTRY.spec("audio.diarize"),
        entry,
        ExecutionProfile.load(),
        HOST,
        REGISTRY,
        CATALOGUE,
    )
    assert placed.backend.name == "sortformer"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.diarize::", "sortformer::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@MODELS
@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers, model: str) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' turns unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.diarize", "sortformer", model)
    clean = worker.run(items, _declared())
    faulted = worker.run(items, {**_declared(), FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert _same(faulted[0], clean[0]) and _same(faulted[2], clean[2])


@MODELS
@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers, model: str) -> None:
    """The minimum, silence, clipping, long input and wrong rates each give turns inside the audio or a typed fault."""
    worker = real_worker("audio.diarize", "sortformer", model)
    cases = {
        "minimum": _tone(sf.MIN_INPUT_NS / 1e9),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "long": _tone(70.0),  # longer than one chunk of the streaming model
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {n: _item(n, a) for n, a in cases.items()}, _declared())
    assert all(isinstance(from_wire_form(o["turns"]), Intervals) for o in outputs.values())


@MODELS
@pytest.mark.limits
@pytest.mark.model
def test_turns_stay_inside_audio_of_every_length_around_a_frame(real_worker: RealWorkers, model: str) -> None:
    """From the minimum to three frames past it, and off a frame, turns end by the audio."""
    worker = real_worker("audio.diarize", "sortformer", model)
    frame = FRAME_NS * sf.EXPECTED_RATE // 1_000_000_000
    minimum = -(-sf.MIN_INPUT_NS * sf.EXPECTED_RATE // 1_000_000_000)
    lengths = [*range(minimum, minimum + 3 * frame, 97), 2 * frame - 1, 2 * frame, 2 * frame + 1, 7 * frame + 5]
    for n in lengths:
        [result] = worker.run([_item(f"n{n}", Audio.from_array(_tone(n / 16000).read(), 16000))], _declared())
        assert "outputs" in result, (n, result)
        turns = from_wire_form(result["outputs"]["turns"])
        assert isinstance(turns, Intervals)
        assert turns.end_ns.size == 0 or int(turns.end_ns.max()) <= round(n / 16000 * 1_000_000_000), n


@MODELS
@pytest.mark.env
@pytest.mark.model
def test_declared_minimum_is_the_least_audio_with_two_feature_frames(real_worker: RealWorkers, model: str) -> None:
    """The loaded model's own frame count is under 2 one sample below `MIN_INPUT_NS` and 2 at it; it runs at it."""
    n = -(-sf.MIN_INPUT_NS * sf.EXPECTED_RATE // 1_000_000_000)
    python = packaged().open_env(SORTFORMER, real_worker.profile, real_worker.device).python
    entry = CATALOGUE.entry(model)
    code = (
        "import sys, numpy, torch\n"
        "from huggingface_hub import hf_hub_download\n"
        "from nemo.collections.asr.models import SortformerEncLabelModel\n"
        "path = hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3])\n"
        "m = SortformerEncLabelModel.restore_from(restore_path=path, map_location=torch.device(sys.argv[5])).eval()\n"
        "n = int(sys.argv[4])\n"
        "frames = [int(m.preprocessor.featurizer.get_seq_len(torch.tensor([k]))) for k in (n - 1, n)]\n"
        "x = numpy.sin(numpy.arange(n) / 7).astype(numpy.float32)\n"
        "m.diarize(audio=[x], sample_rate=16000, batch_size=1, num_workers=0, verbose=False)\n"
        "print(frames)\n"
    )
    argv = [python, "-c", code, entry.id, sf.nemo_file(entry.id), entry.revision, str(n), real_worker.device]
    assert subprocess_run(argv).stdout.split("\n")[-2] == f"[{sf.MIN_MEL_FRAMES - 1}, {sf.MIN_MEL_FRAMES}]"


@MODELS
@pytest.mark.env
@pytest.mark.model
def test_audio_below_the_minimum_is_refused_before_the_model_on_every_device(
    real_worker: RealWorkers, model: str
) -> None:
    """One sample under the minimum is a content fault of that item, never the library's own error."""
    n = -(-sf.MIN_INPUT_NS * sf.EXPECTED_RATE // 1_000_000_000)
    short, ok = real_worker("audio.diarize", "sortformer", model).run(
        [_item("short", _tone((n - 1) / 16000)), _item("ok", _tone(n / 16000))], _declared()
    )
    assert short["error"]["fault"] is FaultClass.CONTENT and "outputs" in ok


@MODELS
@pytest.mark.env
@pytest.mark.model
def test_declared_frame_step_is_the_loaded_models(real_worker: RealWorkers, model: str) -> None:
    """In the backend's env the model's frame is `FRAME_STEP_NS`, and turns carry it."""
    [result] = real_worker("audio.diarize", "sortformer", model).run([_item("a", _tone(3.0))], _declared())
    assert result["outputs"]["turns"]["time_step_ns"] == sf.FRAME_STEP_NS


@MODELS
@pytest.mark.env
@pytest.mark.model
def test_the_declared_settings_are_those_of_nemo_and_the_model(real_worker: RealWorkers, model: str) -> None:
    """In the backend's env, NeMo's own thresholds are `THRESHOLDS`, and the model has `MAX_SPEAKERS` outputs."""
    entry = CATALOGUE.entry(model)
    python = packaged().open_env(SORTFORMER, real_worker.profile, real_worker.device).python
    code = (
        "import sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "from nemo.collections.asr.models import SortformerEncLabelModel\n"
        "from nemo.collections.asr.parts.utils.vad_utils import load_postprocessing_from_yaml\n"
        "path = hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3])\n"
        "model = SortformerEncLabelModel.restore_from(restore_path=path, map_location='cpu')\n"
        "own = load_postprocessing_from_yaml(None)\n"
        "print(own.onset, own.offset, model.sortformer_modules.n_spk, model.streaming_mode)\n"
    )
    found = subprocess_run([python, "-c", code, entry.id, sf.nemo_file(entry.id), entry.revision]).stdout.split()[-4:]
    declared = [str(sf.THRESHOLDS["onset"]), str(sf.THRESHOLDS["offset"]), str(sf.MAX_SPEAKERS)]
    assert found == [*declared, str(model == sf.STREAMING_MODEL_ID)]


def subprocess_run(argv: list[str]) -> Any:  # noqa: ANN401 - a completed process
    """Run `argv` to completion and return the process, failing on a non-zero exit."""
    import subprocess  # noqa: PLC0415 - only the env tier runs one

    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=1200)


@pytest.mark.logic
def test_sortformer_is_refused_until_it_is_accepted_and_the_default_diarizer_is_not(tmp_path: Path) -> None:
    """The refusal of the non-commercial model names the default diarizer as allowed."""
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    dataset = sl.Dataset.layout(tmp_path / "bids")
    sortformer = sl.audio.Diarize(f"{sf.MODEL_ID}@{CATALOGUE.entry(sf.MODEL_ID).revision}")
    assert not sl.plan(sl.audio.Diarize(), dataset).refusals
    with pytest.warns(UserWarning, match="CC-BY-NC-4.0.*Allowed for audio.diarize: pyannote/"):
        planned = sl.plan(sortformer, dataset)
    with pytest.raises(LicenseRefused, match="CC-BY-NC-4.0"):
        planned.refuse_unlicensed()
    accepting = RunConfig(licenses=LicensePolicy(accept=frozenset({sf.MODEL_ID})))
    assert not sl.plan(sortformer, dataset, config=accepting).refusals


@pytest.mark.logic
def test_a_speaker_hint_with_no_model_is_refused_at_plan_naming_pyannote(tmp_path: Path) -> None:
    """The default Sortformer takes no speaker count: planning says to name the pyannote model by id."""
    path = tmp_path / "bids" / "sub-01" / "audio" / "sub-01_task-read_audio.wav"
    path.parent.mkdir(parents=True)
    soundfile.write(path, numpy.zeros(16000, dtype=numpy.float32), 16000)
    dataset = sl.Dataset.layout(tmp_path / "bids")
    with pytest.raises(UnsupportedParams, match=r"name.*pyannote/speaker-diarization-community-1"):
        sl.plan(sl.audio.Diarize(num_speakers=2), dataset)


@pytest.mark.logic
def test_the_backend_docstring_says_the_model_is_not_for_commercial_use() -> None:
    """Whoever reads the backend sees that its model's license refuses commercial use."""
    assert "not for commercial use" in (sortformer_backend.Sortformer.__doc__ or "")
