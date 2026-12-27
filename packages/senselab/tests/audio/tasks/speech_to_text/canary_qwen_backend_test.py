"""The `canary-qwen` backend of `audio.speech_to_text`: untimed text, limits, staging, faults and contract."""

import sys
import types
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speech_to_text import canary_qwen as cq
from senselab.audio.tasks.speech_to_text import (
    canary_qwen_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.speech_to_text.canary_qwen_backend import CanaryQwenParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.workers import companions_init
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PARAMS: dict[str, Any] = {"language": None, "timestamps": "word", "backend_params": {}}
CANARY = next(b for b in REGISTRY.backends("audio.speech_to_text") if b.name == "canary-qwen")
COMMIT = "cd" * 20
COMPANIONS = companions_init(CANARY)
[TOKENIZER] = (c.model for c in CANARY.companions)


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return bool(a["outputs"]["transcript"] == b["outputs"]["transcript"])


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = cq.load({"stub": True, "device": "cpu"})
    return cq.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


@pytest.mark.contract
@pytest.mark.parametrize("timestamps", ["word", "segment", "none"])
def test_transcript_is_one_untimed_segment_at_every_level(timestamps: str) -> None:
    """The model emits text only: one segment with no span, no extent and no grid, whatever level is asked."""
    [result] = _run([_item("a", _tone(2.0))], timestamps=timestamps)
    out = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(out, Transcript) and len(out.segments) == 1
    segment = out.segments[0]
    assert segment.text and segment.span is None and segment.children == () and segment.confidence is None
    assert out.extent is None and out.time_step_ns is None


@pytest.mark.logic
def test_an_empty_transcription_is_no_segment() -> None:
    """Silence the model answers with nothing is a transcript with no segments, not one empty segment."""
    out = from_wire_form(cq.transcript(""))
    assert isinstance(out, Transcript) and out.segments == ()


@pytest.mark.logic
def test_text_is_the_ids_up_to_the_first_end_token() -> None:
    """The text is decoded from the ids before the first end token, stripped; what follows is dropped."""

    def to_text(ids: list[int]) -> str:
        return " " + "".join(chr(96 + i) for i in ids) + " "

    assert cq.decode_ids([1, 2, 3, 9, 4], 9, 10, to_text) == "abc"
    assert cq.decode_ids([1, 2, 3], 9, 10, to_text) == "abc"
    assert cq.decode_ids([9], 9, 10, to_text) == ""


@pytest.mark.logic
def test_an_answer_cut_off_at_the_token_limit_is_a_content_fault() -> None:
    """`limit` ids with no end token is a cut-off answer: a fault, never a transcript that stops mid-sentence."""

    def to_text(ids: list[int]) -> str:
        return "x" * len(ids)

    with pytest.raises(ContentFault, match="cut off"):
        cq.decode_ids([1, 2, 3], 9, 3, to_text)
    assert cq.decode_ids([1, 2, 9], 9, 3, to_text) == "xx"


@pytest.mark.logic
def test_audio_past_the_models_maximum_is_a_content_fault() -> None:
    """The model takes 40 s: that length is transcribed, one sample more is a content fault naming the limit."""
    at, over = _run(
        [
            _item("at", _tone(cq.MAX_INPUT_SAMPLES / cq.EXPECTED_RATE)),
            _item("over", _tone((cq.MAX_INPUT_SAMPLES + 1) / 16000)),
        ]
    )
    assert "outputs" in at and isinstance(over["error"], ContentFault) and "cut it" in str(over["error"])
    assert cq.MAX_INPUT_SAMPLES == 640_000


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
    """One sample under the declared minimum fails as a content fault; the minimum itself is transcribed."""
    n = -(-cq.MIN_INPUT_NS * cq.EXPECTED_RATE // 1_000_000_000)
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert isinstance(short["error"], ContentFault) and "outputs" in ok
    assert n == 1280 and cq.MIN_INPUT_NS == cq.ENCODER_FRAME_NS == 80_000_000


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert _same(faulted[2], clean[2])


@pytest.mark.logic
def test_language_is_english_or_unset() -> None:
    """The model is English only: the declaration refuses another language and the worker defends it."""
    task = REGISTRY.spec("audio.speech_to_text")
    assert not CANARY.unsupported(task.params.model_validate({}))
    assert not CANARY.unsupported(task.params.model_validate({"language": "en"}))
    assert CANARY.unsupported(task.params.model_validate({"language": "de"}))
    with pytest.raises(ValueError, match="English"):
        _run([_item("a", _tone())], language="de")
    assert "outputs" in _run([_item("a", _tone())], language="en")[0]


@pytest.mark.logic
def test_backend_params_are_validated_and_default_filled() -> None:
    """`max_new_tokens` is 512 when unset or when the worker is given none, at least 1, and an int."""
    assert CanaryQwenParams().max_new_tokens == cq.MAX_NEW_TOKENS == 512
    for bad in (0, -1):
        with pytest.raises(ValueError):
            CanaryQwenParams(max_new_tokens=bad)
        with pytest.raises(ValueError, match="at least 1"):
            _run([_item("a", _tone())], backend_params={"max_new_tokens": bad})
    with pytest.raises(ValueError, match="at least 1"):
        _run([_item("a", _tone())], backend_params={"max_new_tokens": True})
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _tone())], backend_params={"bogus": 1})
    state = cq.load({"stub": True, "device": "cpu"})
    assert "outputs" in cq.handle(state, [_item("a", _tone())], {"language": None})[0]


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": cq.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            cq.load(init)


@pytest.mark.logic
def test_staging_lays_both_pinned_snapshots_beside_each_other(tmp_path: Path) -> None:
    """The checkpoint and the tokenizer are each downloaded at their commit, and NeMo finds them in one directory."""
    snapshots = {}
    for repo in (cq.MODEL_ID, TOKENIZER.id):
        directory = tmp_path / repo.replace("/", "--")
        directory.mkdir()
        for name in (*cq.CHECKPOINT_FILES, *cq.TOKENIZER_FILES):
            (directory / name).write_text(f"{repo}:{name}")
        snapshots[repo] = directory
    calls: list[tuple[str, str, list[str]]] = []

    def download(repo: str, *, revision: str, allow_patterns: list[str]) -> str:
        calls.append((repo, revision, allow_patterns))
        return str(snapshots[repo])

    target = tmp_path / "staged"
    target.mkdir()
    model = {"source": "hf", "id": cq.MODEL_ID, "identity": COMMIT}
    assert cq.stage(model, COMPANIONS["companions"][cq.TOKENIZER], target, download) == target
    assert [(r, v) for r, v, _ in calls] == [(cq.MODEL_ID, COMMIT), (TOKENIZER.id, TOKENIZER.ref)]
    assert (target / "model.safetensors").read_text() == f"{cq.MODEL_ID}:model.safetensors"
    assert (target / "config.json").read_text() == f"{cq.MODEL_ID}:config.json"
    assert (target / "tokenizer.json").read_text() == f"{TOKENIZER.id}:tokenizer.json"
    assert (target / cq.BACKBONE_DIR / "config.json").read_text() == f"{TOKENIZER.id}:config.json"
    assert not (target / "generation_config.json").exists()


@pytest.mark.logic
def test_the_model_loads_only_from_the_staged_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker stages at the pinned commit, closes the hub, then builds the model from the staged path alone."""
    order: list[str] = []
    seen: dict[str, Any] = {}

    def snapshot_download(repo: str, *, revision: str, allow_patterns: list[str]) -> str:  # noqa: ARG001
        order.append(f"download {repo}@{revision}")
        directory = Path(tempfile_dir) / repo.replace("/", "--")
        directory.mkdir(parents=True, exist_ok=True)
        for name in (*cq.CHECKPOINT_FILES, *cq.TOKENIZER_FILES):
            (directory / name).write_text(name)
        return str(directory)

    constants = types.SimpleNamespace(HF_HUB_OFFLINE=False)

    class Loaded:
        parameters = staticmethod(fake_parameters)

        def to(self, device: Any) -> "Loaded":  # noqa: ANN401 - a torch device
            seen["device"] = str(device)
            return self

        def eval(self) -> "Loaded":
            order.append("eval")
            return self

    class SALM:
        @staticmethod
        def from_pretrained(path: str) -> Loaded:
            order.append(f"from_pretrained offline={constants.HF_HUB_OFFLINE}")
            seen["path"] = path
            return Loaded()

    import tempfile  # noqa: PLC0415 - only this test needs a scratch directory

    with tempfile.TemporaryDirectory() as tempfile_dir:
        fakes = {
            "huggingface_hub": types.SimpleNamespace(snapshot_download=snapshot_download, constants=constants),
            "nemo": types.ModuleType("nemo"),
            "nemo.collections": types.ModuleType("nemo.collections"),
            "nemo.collections.speechlm2": types.ModuleType("nemo.collections.speechlm2"),
            "nemo.collections.speechlm2.models": types.SimpleNamespace(SALM=SALM),
        }
        for name, module in fakes.items():
            monkeypatch.setitem(sys.modules, name, module)
        pytest.importorskip("torch")
        state = cq.load(
            {
                "model": {"source": "hf", "id": cq.MODEL_ID, "identity": COMMIT},
                "device": "cpu",
                "dtype": "float32",
                **COMPANIONS,
            }
        )
    assert order == [
        f"download {cq.MODEL_ID}@{COMMIT}",
        f"download {TOKENIZER.id}@{TOKENIZER.ref}",
        "from_pretrained offline=True",
        "eval",
    ]
    assert seen["device"] == "cpu" and Path(seen["path"]).name.startswith("senselab-canary-qwen-")
    assert state.model is not None


@pytest.mark.contract
def test_backend_serves_the_canary_qwen_model_and_declares_its_isolated_env() -> None:
    """The `canary-qwen` backend serves the pinned 40 s model and its pinned tokenizer, in the `nemo` env."""
    spec = CANARY
    assert spec.models == (cq.MODEL_ID,) and spec.batch_invariant and spec.devices == ("cuda", "cpu")
    assert spec.min_input_ns == cq.MIN_INPUT_NS and spec.stack == "nemo"
    assert spec.env.kind == "isolated" and spec.env.name == "nemo" and spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(cq.MODEL_ID)
    assert list(entry.backends) == ["canary-qwen"] and entry.tasks == ("audio.speech_to_text",)
    assert entry.max_input is not None
    assert (entry.max_input.samples, entry.max_input.sampling_rate) == (cq.MAX_INPUT_SAMPLES, cq.EXPECTED_RATE)
    assert entry.license.expression == "CC-BY-4.0 AND Apache-2.0" and entry.license.commercial_use == "yes"
    assert entry.license.source.startswith(f"{cq.MODEL_ID} LICENSES at {entry.revision}")
    assert entry.license.verified["how"] == "manual" and not entry.license.gated
    tokenizer = CATALOGUE.entry(TOKENIZER.id)
    assert tokenizer.tasks == () and tokenizer.backends == ()
    assert tokenizer.license.expression == "Apache-2.0" and tokenizer.license.source.startswith(
        f"{TOKENIZER.id} LICENSE at {tokenizer.revision}"
    )
    placed = resolve_execution(
        REGISTRY.spec("audio.speech_to_text"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "canary-qwen"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.speech_to_text::", "canary-qwen::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' transcripts unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.speech_to_text", "canary-qwen")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert _same(faulted[0], clean[0]) and _same(faulted[2], clean[2])


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, silence, clipping and the 40 s maximum each give a transcript or a typed fault; past it, a fault."""
    worker = real_worker("audio.speech_to_text", "canary-qwen")
    over = _tone((cq.MAX_INPUT_SAMPLES + 1) / cq.EXPECTED_RATE)
    cases = {
        "minimum": _tone(cq.MIN_INPUT_NS / 1e9),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "maximum": _tone(cq.MAX_INPUT_SAMPLES / cq.EXPECTED_RATE),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {n: _item(n, a) for n, a in cases.items()}, PARAMS)
    assert all(isinstance(from_wire_form(o["transcript"]), Transcript) for o in outputs.values())
    [result] = worker.run([_item("over", over)], PARAMS)
    assert result["error"]["fault"] is FaultClass.CONTENT


@pytest.mark.env
@pytest.mark.model
def test_declared_minimum_is_the_checkpoints_encoder_frame(real_worker: RealWorkers) -> None:
    """In the backend's env the checkpoint's config gives the encoder frame `ENCODER_FRAME_NS`, the minimum."""
    python = packaged().open_env(CANARY, real_worker.profile, real_worker.device).python
    entry = CATALOGUE.entry(cq.MODEL_ID)
    code = (
        "import json, sys\n"
        "from fractions import Fraction\n"
        "from huggingface_hub import hf_hub_download\n"
        "c = json.load(open(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2])))['perception']\n"
        "step = Fraction(c['encoder']['subsampling_factor']) * Fraction(str(c['preprocessor']['window_stride']))\n"
        "print(round(step * 1_000_000_000))\n"
    )
    done = subprocess_run([python, "-c", code, entry.id, entry.revision])
    assert int(done.stdout.split()[-1]) == cq.ENCODER_FRAME_NS == cq.MIN_INPUT_NS


def subprocess_run(argv: list[str]) -> Any:  # noqa: ANN401 - a completed process
    """Run `argv` to completion and return the process, failing on a non-zero exit."""
    import subprocess  # noqa: PLC0415 - only the env tier runs one

    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=3600)
