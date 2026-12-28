"""The `speechbrain` backend of `audio.embeddings`: its vectors, faults, model and the isolated worker's contract."""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks import pinned_speechbrain as pinned
from senselab.audio.tasks.embeddings import speechbrain as sb
from senselab.audio.tasks.embeddings import (
    speechbrain_backend,  # noqa: F401 - declares the backend
)
from senselab.audio.tasks.embeddings import transformers as tf
from senselab.audio.tasks.embeddings.common import STUB_DIMENSION
from senselab.signal.tasks import crop, windows
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Embedding, Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters, run_alone
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
PARAMS: dict[str, Any] = {"backend_params": {}}
NS = 1_000_000_000
RATE = 16_000


def _tone(seconds: float = 1.0, rate: int = 16000, channels: int = 1, gain: float = 0.3, hz: float = 220) -> Audio:
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * hz * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _run(items: list[dict[str, Any]], faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = sb.load({"stub": True, "device": "cpu"})
    return sb.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _vector(result: dict[str, Any]) -> numpy.ndarray:
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return out.vector


@pytest.mark.contract
def test_output_is_an_embedding_in_the_models_space() -> None:
    """The output round-trips as `embedding@1.0`, finite, in the space the model names."""
    out = from_wire_form(_run([_item("a", _tone())])[0]["outputs"]["embedding"])
    assert isinstance(out, Embedding) and out.space.endswith(sb.MODEL_ID) and out.vector.shape == (STUB_DIMENSION,)


@pytest.mark.logic
def test_a_vector_does_not_depend_on_its_batch_mates() -> None:
    """Items of different durations, alone or together, give the same vectors: nothing is padded to a peer."""
    short, long = _item("s", _tone(0.5)), _item("l", _tone(3.0, hz=330))
    together = _run([short, long])
    assert numpy.array_equal(_vector(together[0]), _vector(_run([short])[0]))
    assert numpy.array_equal(_vector(together[1]), _vector(_run([long])[0]))
    assert not numpy.array_equal(_vector(together[0]), _vector(together[1]))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_tone(channels=2), "mono"), (_tone(rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_shorter_than_the_frontend_minimum_is_a_content_fault() -> None:
    """One sample under the declared minimum fails as a content fault; the minimum itself embeds."""
    n = sb.MIN_INPUT_NS * 16000 // 1_000_000_000
    short, ok = _run([_item("s", _tone((n - 1) / 16000)), _item("o", _tone(n / 16000))])
    assert n == 640 and sb.MIN_INPUT_NS == 40_000_000 and isinstance(short["error"], ContentFault)
    assert _vector(ok).shape == (STUB_DIMENSION,)


@pytest.mark.logic
def test_audio_shorter_than_the_training_length_is_counted() -> None:
    """One sample under 3.0 s counts `shorter_than_training` as 1, and exactly 3.0 s counts it as 0."""
    n = 3 * RATE
    short, exact = _run([_item("s", _tone((n - 1) / RATE)), _item("e", _tone(n / RATE))])
    assert short["notes"] == [{"backend": "speechbrain", "counts": {"shorter_than_training": 1}}]
    assert exact["notes"] == [{"backend": "speechbrain", "counts": {"shorter_than_training": 0}}]


@pytest.mark.logic
def test_transformers_results_have_no_shorter_than_training_note() -> None:
    """The `transformers` backend gives no validation note, however short the audio."""
    state = tf.load({"stub": True, "device": "cpu"})
    [result] = tf.handle(state, [_item("a", _tone(1.0))], PARAMS)
    assert "outputs" in result and "notes" not in result


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _tone(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_vector(faulted[2]), _vector(clean[2]))


@pytest.mark.logic
def test_the_layer_output_is_absent_and_other_layers_or_pooling_are_refused() -> None:
    """The backend gives the output layer mean-pooled: `layer_embeddings` is `Absent`, any other choice an error."""
    absent = from_wire_form(_run([_item("a", _tone())])[0]["outputs"]["layer_embeddings"])
    assert isinstance(absent, Absent) and absent.cause == "not-requested"
    choices: list[dict[str, Any]] = [{"layers": "all"}, {"pool": "none"}]
    for params in choices:
        with pytest.raises(ValueError, match="mean-pooled only"):
            _run([_item("a", _tone())], **params)


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """The backend takes no params; one given is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _tone())], backend_params={"bogus": 1})


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": sb.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            sb.load(init)


@pytest.mark.logic
def test_speechbrain_outputs_unchanged_by_signal_windows() -> None:
    """`signal.windows` then `signal.crop` cut the spans the removed windowing embedded: the same samples, vectors."""
    assert importlib.util.find_spec("senselab.audio.tasks.embeddings.windowing") is None
    audio = _tone(2.2)
    starts, ends = windows.windows_of(audio.frames, audio.sampling_rate, windows.WindowsParams(length_s=1.0, hop_s=0.5))
    assert [(s / NS, e / NS) for s, e in zip(starts, ends, strict=True)] == [
        (0.0, 1.0),
        (0.5, 1.5),
        (1.0, 2.0),
        (pytest.approx(1.2), pytest.approx(2.2)),
    ]
    spans = Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64),
        end_ns=numpy.array(ends, dtype=numpy.int64),
        label=numpy.arange(len(starts), dtype=numpy.int64),
        clock_id=audio.anchor.clock_id,
        time_step_ns=NS // RATE,
    )
    clips, _ = crop.crop_series(audio, spans, 0.0)
    assert len(clips) == len(starts)
    for clip, start, end in zip(clips, starts, ends, strict=True):
        direct = Audio.from_array(audio.read(start, end), audio.sampling_rate)
        assert numpy.array_equal(clip.read(), direct.read())
        assert numpy.array_equal(_vector(_run([_item("w", clip)])[0]), _vector(_run([_item("w", direct)])[0]))


@pytest.mark.logic
def test_snapshot_files_that_are_links_into_blobs_are_pinned(tmp_path: Path) -> None:
    """In a hub cache layout a snapshot file is a symlink into `blobs/`; the link and its target both pass."""
    repo = tmp_path / "models--speechbrain--spkrec-ecapa-voxceleb"
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "blobs" / "b1").write_bytes(b"w")
    (snapshot / "embedding_model.ckpt").symlink_to("../../blobs/b1")
    other = tmp_path / "models--other--repo"
    (other / "blobs").mkdir(parents=True)
    (other / "blobs" / "c1").write_bytes(b"w")
    (tmp_path / "elsewhere.ckpt").write_bytes(b"w")
    link = str(snapshot / "embedding_model.ckpt")
    paths = {
        "link": link,
        "target": os.path.realpath(link),
        "foreign_blob": str(other / "blobs" / "c1"),
        "elsewhere": str(tmp_path / "elsewhere.ckpt"),
        "hub": f"{sb.MODEL_ID}/embedding_model.ckpt",
    }
    assert set(pinned.unpinned_paths(paths, str(snapshot))) == {"foreign_blob", "elsewhere", "hub"}


@pytest.mark.logic
def test_xet_blobs_behind_the_snapshot_and_savedir_links_are_pinned(tmp_path: Path) -> None:
    """A large file's blob may itself link into the hub-wide `blobs/xx/` store; savedir links and a linked HF_HOME pass.

    Only that file, reached through the snapshot, is pinned: a sibling in the shared store is not.
    """
    real_home = tmp_path / "real"
    hub = real_home / "hub"
    repo = hub / "models--speechbrain--spkrec-ecapa-voxceleb"
    snapshot = repo / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (hub / "blobs" / "ed").mkdir(parents=True)
    (hub / "blobs" / "ed" / "ed9d").write_bytes(b"w")
    (hub / "blobs" / "ed" / "other").write_bytes(b"w")
    (repo / "blobs" / "b1").symlink_to("../../blobs/ed/ed9d")
    (snapshot / "embedding_model.ckpt").symlink_to("../../blobs/b1")
    (tmp_path / "home").symlink_to(real_home)
    linked = str(tmp_path / "home" / "hub" / repo.name / "snapshots" / ("a" * 40))
    savedir = tmp_path / "scratch"
    savedir.mkdir()
    (savedir / "embedding_model.ckpt").symlink_to(Path(linked) / "embedding_model.ckpt")
    (savedir / "stray.ckpt").symlink_to(hub / "blobs" / "ed" / "other")
    paths = {"embedding_model": str(savedir / "embedding_model.ckpt"), "stray": str(savedir / "stray.ckpt")}
    assert set(pinned.unpinned_paths(paths, linked)) == {"stray"}


@pytest.mark.logic
def test_checkpoint_paths_outside_the_pinned_snapshot_are_named() -> None:
    """A path still addressed to the hub repo, as the packaged `hyperparams.yaml` leaves it, is outside the snapshot."""
    snapshot = "/cache/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/" + "a" * 40
    paths = {"embedding_model": f"{snapshot}/embedding_model.ckpt", "hub": f"{sb.MODEL_ID}/embedding_model.ckpt"}
    assert pinned.unpinned_paths(paths, snapshot) == {"hub": f"{sb.MODEL_ID}/embedding_model.ckpt"}


@pytest.mark.logic
def test_the_encoder_loads_at_the_commit_with_its_checkpoints_overridden_to_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load names the 40-hex commit, overrides `pretrained_path` to the snapshot and refuses a path outside it.

    The length of the training pieces is known for the default model alone.
    """
    snapshot, commit = "/cache/snap", "a" * 40
    seen: dict[str, Any] = {}

    def snapshot_download(repo: str, revision: str) -> str:
        seen["download"] = (repo, revision)
        return snapshot

    class Classifier:
        paths = {"embedding_model": f"{snapshot}/embedding_model.ckpt"}

        @classmethod
        def from_hparams(cls, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
            seen["load"] = kwargs
            pretrainer = SimpleNamespace(paths=cls.paths)
            return SimpleNamespace(hparams=SimpleNamespace(pretrainer=pretrainer), parameters=fake_parameters)

    hub = SimpleNamespace(snapshot_download=snapshot_download)
    speaker = SimpleNamespace(EncoderClassifier=Classifier)
    for name, module in {
        "huggingface_hub": hub,
        "speechbrain": SimpleNamespace(),
        "speechbrain.inference": SimpleNamespace(),
        "speechbrain.inference.speaker": speaker,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    model = {"source": "hf", "id": sb.MODEL_ID, "identity": commit}
    sb.Encoder(model, "cpu", "float32")
    assert seen["download"] == (sb.MODEL_ID, commit)
    assert seen["load"]["source"] == snapshot and seen["load"]["overrides"] == {"pretrained_path": snapshot}
    for name, length in ((sb.MODEL_ID, 3 * NS), ("speechbrain/google_speech_command_xvector", None)):
        state = sb.load({"model": {**model, "id": name}, "device": "cpu", "dtype": "float32"})
        assert state.training_length_ns == length, name
    Classifier.paths = {"embedding_model": f"{sb.MODEL_ID}/embedding_model.ckpt"}
    with pytest.raises(RuntimeError, match="outside the pinned snapshot"):
        sb.Encoder(model, "cpu", "float32")


@pytest.mark.contract
def test_backend_serves_the_ecapa_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `speechbrain` over the catalogue's default `audio.embeddings` model."""
    (spec,) = [b for b in REGISTRY.backends("audio.embeddings") if b.name == "speechbrain"]
    assert spec.name == "speechbrain" and spec.models == (sb.MODEL_ID,) and spec.batch_invariant
    assert spec.min_input_ns == sb.MIN_INPUT_NS
    assert spec.env.kind == "isolated" and spec.env.name == "speechbrain" and spec.worker in spec.worker_sources
    entry = CATALOGUE.entry(sb.MODEL_ID)
    assert list(entry.backends) == ["speechbrain"] and list(entry.stacks) == [spec.stack]
    placed = resolve_execution(
        REGISTRY.spec("audio.embeddings"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "speechbrain"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.embeddings::", "speechbrain::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' vectors unchanged."""
    items = [_item(i, _tone(2.0 + n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.embeddings", "speechbrain")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_vector(faulted[0]), _vector(clean[0]))
    assert numpy.array_equal(_vector(faulted[2]), _vector(clean[2]))


@pytest.mark.limits
@pytest.mark.model
def test_short_span_keeps_its_vector_inside_a_batch_with_long_recordings(real_worker: RealWorkers) -> None:
    """A 0.5 s span embedded alone and inside a batch with 8 s and 2 s recordings gives the identical vector."""
    worker = real_worker("audio.embeddings", "speechbrain")
    short = _item("s", _tone(0.5, hz=300))
    mixed = worker.run([short, _item("l", _tone(8.0)), _item("m", _tone(2.0, hz=500))], PARAMS)
    alone = worker.run([short], PARAMS)
    assert numpy.array_equal(_vector(mixed[0]), _vector(alone[0]))


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """One sample, silence, clipping, long input and wrong rates each give a vector or a typed fault."""
    worker = real_worker("audio.embeddings", "speechbrain")
    cases = {
        "one-sample": _tone(1 / 16000),
        "silence": _tone(2.0, gain=0.0),
        "clipping": _tone(2.0, gain=40.0),
        "long": _tone(70.0),
        **{f"rate-{r}": _tone(1.0, r) for r in (8000, 22050, 48000)},
    }
    outputs = run_alone(worker, {n: _item(n, a) for n, a in cases.items()}, PARAMS)
    assert all(isinstance(from_wire_form(o["embedding"]), Embedding) for o in outputs.values())
