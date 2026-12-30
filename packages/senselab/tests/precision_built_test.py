"""Each worker asks its library for the dtype its init names, and refuses what the library built instead."""

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from packaged_splitter_fixture import install_splitter, splitter_pinned
from senselab.audio.tasks.speech_to_text import crisperwhisper, huggingface, qwen_asr
from senselab.text.tasks.pii_spans import transformers as pii
from senselab_core.testing.workers import fake_parameters
from senselab_worker.precision import PrecisionMismatch

pytestmark = pytest.mark.logic

MODEL = {"source": "hf", "id": "m", "identity": "a" * 40}
PACKED = {"quantization_config": {"bits": 4}}


class _Libraries:
    """The model libraries: each records the dtype it was asked for and builds in `built`, with config `config`."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.built: str | None = None
        self.config: dict[str, Any] = {}
        self.encoder_hooks: list[Callable[..., Any]] = []

    def module(self, dtype: object) -> Any:  # noqa: ANN401 - what a torch module is read by
        self.asked.append(str(dtype).removeprefix("torch."))
        built = self.built or self.asked[-1]
        module = SimpleNamespace(
            parameters=lambda: fake_parameters(built),
            config=SimpleNamespace(chunk_length=30, max_source_positions=1500, **self.config),
            compute_type=built,
            train=lambda _: None,
            generate=None,
        )
        module.get_encoder = lambda: SimpleNamespace(
            register_forward_pre_hook=lambda hook, with_kwargs: self.encoder_hooks.append(hook)
        )
        module.to = lambda _: module
        module.eval = lambda: module
        return module

    def pretrained(self, _path: str, *, dtype: object, **_: object) -> Any:  # noqa: ANN401 - as `module`
        return self.module(dtype)

    def pipeline(self, _task: str, *, dtype: object = None, **_: object) -> Any:  # noqa: ANN401 - as `module`
        extractor = SimpleNamespace(chunk_length=30, sampling_rate=16000)
        return SimpleNamespace(model=self.module(dtype), feature_extractor=extractor)

    def qwen(self, _path: str, *, dtype: object, **_: object) -> Any:  # noqa: ANN401 - as `module`
        return SimpleNamespace(model=self.module(dtype), forced_aligner=None)

    def crisper(self, _path: str, *, compute_type: str, **_: object) -> Any:  # noqa: ANN401 - as `module`
        return SimpleNamespace(_engine=SimpleNamespace(model=self.module(compute_type)))


@pytest.fixture
def libraries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Libraries:
    """Replace every library a worker here builds its model with; the snapshot is a converted Whisper."""
    pytest.importorskip("torch")
    made = _Libraries()
    tokenizer = SimpleNamespace(from_pretrained=str)
    loader = SimpleNamespace(from_pretrained=made.pretrained)
    named: dict[str, dict[str, Any]] = {
        "huggingface_hub": {"snapshot_download": lambda *_, **__: str(tmp_path)},
        "transformers": {
            "pipeline": made.pipeline,
            "AutoModelForCausalLM": loader,
            "AutoTokenizer": tokenizer,
        },
        "qwen_asr": {
            "Qwen3ASRModel": SimpleNamespace(from_pretrained=made.qwen),
            "Qwen3ForcedAligner": SimpleNamespace(from_pretrained=made.qwen),
        },
        "qwen_asr.inference.utils": {"detect_and_fix_repetitions": str},
        "crisperwhisper": {"CrisperWhisperModel": made.crisper},
        "crisperwhisper.converter": {"ensure_ct2_model": None},
    }
    install_splitter(tmp_path / "installed", monkeypatch)
    for name, attributes in named.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    (tmp_path / "preprocessor_config.json").write_text('{"chunk_length": 30}')
    (tmp_path / "config.json").write_text('{"max_source_positions": 1500}')
    (tmp_path / "model.bin").touch()
    return made


def _init(dtype: str) -> dict[str, Any]:
    return {"model": MODEL, "device": "cpu", "dtype": dtype}


def _qwen(dtype: str) -> None:
    qwen_asr.load(_init(dtype) | {"companions": splitter_pinned({qwen_asr.ALIGNER: MODEL})})


def _aligner(dtype: str) -> None:
    state: Any = SimpleNamespace(device="cpu", dtype=dtype, _aligner=MODEL, asr=SimpleNamespace(forced_aligner=None))
    qwen_asr.Library.aligner(state)


BUILDS: dict[str, Callable[[str], object]] = {
    "whisper": lambda dtype: huggingface.load(_init(dtype)),
    "crisperwhisper ct2": lambda dtype: crisperwhisper.Library(MODEL, "cpu", dtype, "ct2"),
    "crisperwhisper transformers": lambda dtype: crisperwhisper.Library(MODEL, "cpu", dtype, "transformers"),
    "qwen-asr": _qwen,
    "qwen-asr aligner": _aligner,
    "pii transformers": lambda dtype: pii.load(_init(dtype)),
}


@pytest.mark.parametrize("name", BUILDS)
def test_a_worker_builds_in_the_dtype_of_its_init_and_refuses_another(name: str, libraries: _Libraries) -> None:
    """The library is asked for the dtype; a model it built in another is refused."""
    for dtype in ("float16", "float32"):
        BUILDS[name](dtype)
    assert libraries.asked == ["float16", "float32"]
    libraries.built = "float16"
    with pytest.raises(PrecisionMismatch, match="built in float16"):
        BUILDS[name]("float32")


@pytest.mark.parametrize("name", ["whisper", "crisperwhisper transformers"])
def test_a_whisper_worker_asks_its_encoder_for_no_attentions(name: str, libraries: _Libraries) -> None:
    """The loaded model's encoder is asked for no attentions, whatever its caller asks; the other arguments stay."""
    BUILDS[name]("float32")
    [hook] = libraries.encoder_hooks
    asked = {"output_attentions": True, "attention_mask": None}
    assert hook(None, (1,), asked) == ((1,), {"output_attentions": False, "attention_mask": None})


def test_the_pii_worker_takes_a_quantized_model_only_where_the_catalogue_records_its_precision(
    libraries: _Libraries,
) -> None:
    """`precision` in the init's model is the catalogue's word that the checkpoint is quantized."""
    libraries.config = PACKED
    recorded = _init("bfloat16") | {"model": MODEL | {"precision": "w4a16"}}
    pii.load(recorded)
    with pytest.raises(PrecisionMismatch, match="m is quantized"):
        pii.load(_init("bfloat16"))
    libraries.config = {}
    with pytest.raises(PrecisionMismatch, match="not quantized"):
        pii.load(recorded)
