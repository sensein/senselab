"""Behavior test: the HF ASR pipeline loads via the SHA-pinning resilient loader."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from senselab.audio.data_structures import Audio
from senselab.utils.data_structures import DeviceType, HFModel


def test_asr_pipeline_loads_via_load_hf_resilient(monkeypatch: pytest.MonkeyPatch) -> None:
    """_get_hf_asr_pipeline routes loading through load_hf_resilient, not a bare pipeline() with a mutable revision."""
    import senselab.audio.tasks.speech_to_text.huggingface as hf_asr

    # Avoid Hub validation when constructing the HFModel.
    monkeypatch.setattr("senselab.utils.data_structures.model.check_hf_repo_exists", lambda *a, **k: True)
    monkeypatch.setattr("senselab.utils.model_revision.resolve_revision", lambda *a, **k: "f" * 40)

    captured: dict = {}

    def fake_load(loader: object, *args: object, repo_id: str, revision: str = "main", **kwargs: object) -> str:
        captured["loader"] = loader
        captured["repo_id"] = repo_id
        captured["revision"] = revision
        captured["kwargs"] = kwargs
        return "PIPE"

    monkeypatch.setattr(hf_asr, "load_hf_resilient", fake_load)
    hf_asr.HuggingFaceASR._pipelines.clear()

    model: HFModel = HFModel(path_or_uri="openai/whisper-small", revision="main")
    pipe = hf_asr.HuggingFaceASR._get_hf_asr_pipeline(
        model,
        return_timestamps=False,
        max_new_tokens=10,
        chunk_length_s=30,
        batch_size=1,
        device=DeviceType.CPU,
    )

    assert pipe == "PIPE"
    assert captured["loader"] is hf_asr.pipeline
    assert captured["repo_id"] == "openai/whisper-small"
    # This is the *requested* ref reaching load_hf_resilient's own revision= parameter --
    # still correct under run-scoped pinning, since resolving that ref to a SHA is
    # load_hf_resilient's job (via resolve_model), not _get_hf_asr_pipeline's. The
    # assertion below is what actually guards against a mutable ref reaching the real
    # pipeline() loader.
    assert captured["revision"] == "main"
    # The mutable revision must NOT go straight to pipeline(); load_hf_resilient injects the resolved SHA.
    assert "revision" not in captured["kwargs"]
    assert captured["kwargs"]["model"] == "openai/whisper-small"
    assert captured["kwargs"]["task"] == "automatic-speech-recognition"


class _Pipe:
    """A pipeline stand-in that records how it was called."""

    def __init__(self, kind: str) -> None:
        self.type = kind
        self.feature_extractor = SimpleNamespace(sampling_rate=16000, n_samples=16000 * 30)
        self.tokenizer = None
        self.model = SimpleNamespace(
            config=SimpleNamespace(max_target_positions=448), generation_config=SimpleNamespace()
        )
        self.calls: list[tuple[int, dict]] = []

    def __call__(self, inputs: list[dict], **kwargs: Any) -> list[dict]:  # noqa: ANN401
        self.calls.append((len(inputs), kwargs))
        return [
            {"text": str(len(i["array"])), "chunks": [{"text": "a", "timestamp": (0.0, 1.0)}]}
            if kwargs.get("return_timestamps")
            else {"text": str(len(i["array"]))}
            for i in inputs
        ]


def _run(monkeypatch: pytest.MonkeyPatch, pipe: _Pipe, seconds: list[int], **kwargs: Any) -> list:  # noqa: ANN401
    from senselab.audio.tasks.speech_to_text.huggingface import HuggingFaceASR

    built: dict = {}

    def factory(**factory_kwargs: Any) -> _Pipe:  # noqa: ANN401
        built.update(factory_kwargs)
        return pipe

    monkeypatch.setattr(HuggingFaceASR, "_get_hf_asr_pipeline", factory)
    audios = [Audio(waveform=torch.zeros(1, 16000 * s), sampling_rate=16000) for s in seconds]
    lines = HuggingFaceASR.transcribe_audios_with_transformers(
        audios, model=cast(Any, SimpleNamespace()), device=DeviceType.CPU, **kwargs
    )
    assert built["chunk_length_s"] == kwargs.get("chunk_length_s")
    return lines


def test_whisper_runs_without_chunking_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whisper gets no chunk length, and short inputs stay in one call."""
    pipe = _Pipe("seq2seq_whisper")
    _run(monkeypatch, pipe, [5, 7])
    [(n, call)] = pipe.calls
    assert n == 2 and "chunk_length_s" not in call and "return_timestamps" not in call


def test_other_models_keep_thirty_second_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CTC model is called with ``chunk_length_s=30``, long input included."""
    pipe = _Pipe("ctc")
    _run(monkeypatch, pipe, [5, 70])
    [(n, call)] = pipe.calls
    assert n == 2 and call["chunk_length_s"] == 30 and "return_timestamps" not in call


def test_caller_chunk_length_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """A given chunk length reaches the factory and no call overrides it."""
    pipe = _Pipe("seq2seq_whisper")
    _run(monkeypatch, pipe, [70, 5], chunk_length_s=30)
    [(n, call)] = pipe.calls
    assert n == 2 and "chunk_length_s" not in call and "return_timestamps" not in call


@pytest.mark.parametrize("return_timestamps", [None, False])
def test_long_whisper_input_without_timestamps(monkeypatch: pytest.MonkeyPatch, return_timestamps: bool | None) -> None:
    """Inputs run singly; only the long one predicts timestamps, and they are not returned."""
    pipe = _Pipe("seq2seq_whisper")
    lines = _run(monkeypatch, pipe, [5, 70, 6], return_timestamps=return_timestamps)
    assert [n for n, _ in pipe.calls] == [1, 1, 1]
    assert [call.get("return_timestamps") for _, call in pipe.calls] == [None, True, None]
    assert [line.text for line in lines] == [str(16000 * s) for s in (5, 70, 6)]
    assert all(not line.chunks for line in lines)


@pytest.mark.parametrize(
    ("kind", "kwargs", "expected"),
    [
        ("seq2seq_whisper", {}, 444),
        ("seq2seq_whisper", {"max_new_tokens": 100}, None),
        ("seq2seq_whisper", {"chunk_length_s": 30}, None),
        ("ctc", {}, None),
    ],
)
def test_max_new_tokens(monkeypatch: pytest.MonkeyPatch, kind: str, kwargs: dict, expected: int | None) -> None:
    """Only Whisper without chunking and without a given value gets the model's limit at the call."""
    pipe = _Pipe(kind)
    _run(monkeypatch, pipe, [5], **kwargs)
    assert pipe.calls[0][1]["generate_kwargs"].get("max_new_tokens") == expected


@pytest.mark.parametrize(
    ("kind", "kwargs", "watched"),
    [("seq2seq_whisper", {}, True), ("seq2seq_whisper", {"chunk_length_s": 30}, True), ("ctc", {}, False)],
)
def test_token_limit_is_watched(monkeypatch: pytest.MonkeyPatch, kind: str, kwargs: dict, watched: bool) -> None:
    """Every Whisper call, chunked or not, counts the windows that end at the token limit."""
    import senselab.audio.tasks.speech_to_text.huggingface as hf_asr

    seen: list[object] = []
    real = hf_asr.capture_token_confidence

    def spy(*args: Any, **given: Any) -> Any:  # noqa: ANN401
        seen.append(given["at_limit"])
        return real(*args, **given)

    monkeypatch.setattr(hf_asr, "capture_token_confidence", spy)
    _run(monkeypatch, _Pipe(kind), [5], **kwargs)
    assert [value is not None for value in seen] == [watched]


def test_pipeline_cache_tells_chunking_modes_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default, ``0`` and ``30`` build separate pipelines; the default passes no chunk length."""
    import senselab.audio.tasks.speech_to_text.huggingface as hf_asr

    built: list[dict] = []

    def fake_load(loader: object, **kwargs: Any) -> str:  # noqa: ANN401
        built.append(kwargs)
        return f"PIPE{len(built)}"

    monkeypatch.setattr(hf_asr, "load_hf_resilient", fake_load)
    monkeypatch.setattr(hf_asr.HuggingFaceASR, "_pipelines", {})
    model = cast(Any, SimpleNamespace(path_or_uri="openai/whisper-tiny", revision="main"))
    pipes = [
        hf_asr.HuggingFaceASR._get_hf_asr_pipeline(model, "word", 10, chunk, 1, DeviceType.CPU)
        for chunk in (None, 0, 30, None)
    ]

    assert pipes == ["PIPE1", "PIPE2", "PIPE3", "PIPE1"]
    assert "chunk_length_s" not in built[0]
    assert [kwargs["chunk_length_s"] for kwargs in built[1:]] == [0, 30]
