"""The backends of `audio.speaker_roles`: windows, labels, roles, settings, faults, and declarations."""

from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_roles import vtc, windows
from senselab.audio.tasks.speaker_roles import whisper_child_adult as wca
from senselab.audio.tasks.speaker_roles.spans import ROLES
from senselab.transformers_classifier import State
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

TASK = "audio.speaker_roles"
LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 16_000
FRAME = 0.02
WORKERS = pytest.mark.parametrize("worker", [wca, vtc], ids=["whisper-child-adult", "vtc"])


def _audio(seconds: float, rate: int = RATE, channels: int = 1) -> Audio:
    x = 0.1 * numpy.sin(2 * numpy.pi * 220 * numpy.arange(round(seconds * rate)) / rate)
    return Audio.from_array(numpy.tile(x.astype(numpy.float32), (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


class Scripted:
    """A model that gives the frames of `script` in every window, a character for each class of `classes`."""

    def __init__(self, classes: str, script: str, level: float = 0.9, frames: int = windows.WINDOW_FRAMES) -> None:
        """Repeat the last character of `script` to the end of the window."""
        text = script.ljust(frames, script[-1])
        self.frames = numpy.array([[level if c == k else (1 - level) / len(classes) for k in classes] for c in text])
        self.batches: list[int] = []

    def scores(self, given: numpy.ndarray) -> numpy.ndarray:
        """Return the script for each window."""
        self.batches.append(len(given))
        return numpy.stack([self.frames] * len(given))


def _run(worker: Any, items: list[dict[str, Any]], model: Any = None, faults: Any = None, **backend: Any) -> Any:  # noqa: ANN401
    state = worker.load({"stub": True, "device": "cpu"}) if model is None else State(model)
    return worker.handle(state, items, {"backend_params": backend, **({FAULT_KEY: faults} if faults else {})})


def _rows(result: dict[str, Any], port: str) -> list[tuple[str, float, float]]:
    """Return `(label, start, end)` of the rows, in seconds."""
    read = from_wire_form(result["outputs"][port])
    assert isinstance(read, Intervals) and read.time_step_ns == windows.STEP_NS
    return [(str(n), a / 1e9, b / 1e9) for n, a, b in zip(read.label, read.start_ns, read.end_ns, strict=True)]


@pytest.mark.logic
@pytest.mark.parametrize("seconds", [0.02, 3.01, 10.0, 10.02, 24.99])
@pytest.mark.parametrize("step", [10.0, 2.5])
def test_every_frame_of_a_recording_is_scored_and_none_after_its_end(seconds: float, step: float) -> None:
    """A frame's score is the mean over the windows that hold it, whatever the number of windows at once."""
    samples = numpy.arange(round(seconds * RATE), dtype=numpy.float64)

    def first_sample(given: numpy.ndarray) -> numpy.ndarray:
        return given[:, :: windows.FRAME_SAMPLES, None]

    one, many = (windows.averaged(first_sample, samples, windows.step_frames(step), at_once) for at_once in (1, 7))
    assert numpy.array_equal(one, many)
    assert numpy.array_equal(one[:, 0], samples[:: windows.FRAME_SAMPLES])


@pytest.mark.logic
@pytest.mark.parametrize(("seconds", "step", "count"), [(10, 10.0, 1), (10.02, 10.0, 2), (10, 2.5, 4), (12.5, 2.5, 5)])
def test_a_window_starts_at_every_step_within_the_recording(seconds: float, step: float, count: int) -> None:
    """The original of VTC-2 has the ones that reach beyond the end too, and its scores there are their mean."""
    script = Scripted("KOMF", "K")
    windows.averaged(script.scores, numpy.zeros(round(seconds * RATE)), windows.step_frames(step), 3)
    assert sum(script.batches) == count


@pytest.mark.logic
def test_a_frame_no_window_scores_is_silent() -> None:
    """HuBERT gives one frame fewer than a window holds; only the last window's shows."""
    got = windows.averaged(lambda w: numpy.ones((len(w), 499, 1)), numpy.ones(10 * RATE), 500, 4)
    assert got[:, 0].tolist() == [1.0] * 499 + [0.0]


@pytest.mark.logic
@WORKERS
@pytest.mark.parametrize("step", [0.0, 0.03, 10.02])
def test_a_window_step_is_a_whole_number_of_frames_up_to_a_window(worker: Any, step: float) -> None:  # noqa: ANN401
    """A longer step would leave audio unheard."""
    with pytest.raises(ValidationError, match="window_step_s"):
        _run(worker, [_item("a", _audio(1))], window_step_s=step)


@pytest.mark.logic
def test_vtc_labels_are_independent_and_their_roles_overlap() -> None:
    """Each voice type has its own cutoff, a frame can hold several, and the two of a role are one row."""
    script = Scripted("KOMF", "K" * 50 + "O" * 50 + "F" * 50 + "-")
    script.frames[25:75, 3] = 0.9
    [out] = _run(vtc, [_item("a", _audio(10))], script, window_step_s=10.0)
    assert _rows(out, "spans") == [
        ("KCHI", 0, 1.0),
        ("FEM", 0.5, 1.5),
        ("OCH", 1.0, 2.0),
        ("FEM", 2.0, 3.0),
    ]
    assert _rows(out, "roles") == [("child", 0, 2.0), ("adult", 0.5, 1.5), ("adult", 2.0, 3.0)]


@pytest.mark.logic
def test_vtc_settings_change_what_is_heard() -> None:
    """A cutoff above the score hears nothing, a gap is filled up to its length, and a short span is dropped."""
    once = {"window_step_s": 10.0}
    item = [_item("a", _audio(10))]
    script = Scripted("KOMF", "K" * 10 + "-" * 4 + "K" * 10 + "-" * 10 + "K" * 4 + "-")
    assert _rows(_run(vtc, item, script, **once)[0], "spans") == [("KCHI", 0, 0.48)]
    assert _rows(_run(vtc, item, script, **once, min_duration_s=0.0)[0], "spans") == [
        ("KCHI", 0, 0.48),
        ("KCHI", 0.68, 0.76),
    ]
    assert _rows(_run(vtc, item, script, **once, min_gap_s=0.0)[0], "spans") == [("KCHI", 0, 0.2), ("KCHI", 0.28, 0.48)]
    assert _rows(_run(vtc, item, script, **once, kchi_cutoff=0.95)[0], "spans") == []


@pytest.mark.logic
@WORKERS
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_time_that_is_no_number_of_seconds_is_refused(worker: Any, value: float) -> None:  # noqa: ANN401
    """Each setting in seconds says so as the setting's fault."""
    for name in [n for n in ("window_step_s", "min_gap_s", "min_duration_s") if worker is vtc or n == "window_step_s"]:
        with pytest.raises(ValidationError, match=name):
            _run(worker, [_item("a", _audio(1))], **{name: value})


@pytest.mark.logic
def test_whisper_child_adult_both_is_one_row_of_each_role() -> None:
    """The likeliest class of a frame is its label, and a frame of both people is in both roles."""
    script = Scripted("-CAB", "C" * 50 + "B" * 50 + "A" * 50 + "-")
    [out] = _run(wca, [_item("a", _audio(10))], script)
    assert _rows(out, "spans") == [("child", 0, 1.0), ("both", 1.0, 2.0), ("adult", 2.0, 3.0)]
    assert _rows(out, "roles") == [("child", 0, 2.0), ("adult", 1.0, 3.0)]


@pytest.mark.logic
def test_a_frame_gets_the_most_frequent_label_around_it() -> None:
    """A lone frame is dropped, the first class wins a tie, the ends keep their own, and 1 changes nothing."""
    best = numpy.array([1, 1, 2, 1, 0, 2, 2, 0, 0, 1, 2])
    assert wca.smoothed(best, 4, 3).tolist() == [1, 1, 1, 0, 0, 2, 2, 0, 0, 0, 2]
    assert wca.smoothed(best, 4, 1).tolist() == best.tolist()


@pytest.mark.logic
def test_whisper_child_adult_smooths_and_refuses_an_even_number_of_frames() -> None:
    """The setting decides whether a frame of silence splits a span."""
    item = [_item("a", _audio(10))]
    script = Scripted("-CAB", "C" * 50 + "-" + "C" * 49 + "-")
    assert _rows(_run(wca, item, script)[0], "spans") == [("child", 0, 2.0)]
    assert _rows(_run(wca, item, script, smooth_frames=1)[0], "spans") == [("child", 0, 1.0), ("child", 1.02, 2.0)]
    with pytest.raises(ValidationError, match="odd"):
        _run(wca, item, script, smooth_frames=2)


@pytest.mark.logic
def test_whisper_child_adult_weights_hold_their_low_rank_updates() -> None:
    """An update is added to the layer it is for, and only the positions of one window are kept."""
    layer = "backbone_model.encoder.layers.0.fc1"
    held = {
        f"{layer}.weight": numpy.zeros((3, 2)),
        f"{layer}.lora_A": numpy.ones((1, 2)),
        f"{layer}.lora_B": numpy.arange(3.0).reshape(3, 1),
        "backbone_model.encoder.embed_positions.weight": numpy.zeros((1500, 2)),
        "backbone_model.decoder.weight": numpy.zeros(1),
    }
    got = wca.encoder_weights(held)
    assert set(got) == {"layers.0.fc1.weight", "embed_positions.weight"}
    assert got["layers.0.fc1.weight"].tolist() == [[0, 0], [wca.RANK_SCALE] * 2, [2 * wca.RANK_SCALE] * 2]
    assert got["embed_positions.weight"].shape == (windows.WINDOW_FRAMES, 2)


@pytest.mark.logic
def test_vtc_weights_get_the_names_transformers_has() -> None:
    """The heads and anything else outside the encoder are left out."""
    held = {
        "model.encoder.feature_extractor.conv_layers.0.conv.weight": 1,
        "model.encoder.encoder.feature_projection.projection.bias": 2,
        "model.encoder.encoder.transformer.layers.0.attention.k_proj.bias": 3,
        "model.task_heads.linear_head_FEM.bias": 4,
    }
    assert vtc.encoder_weights(held) == {
        "feature_extractor.conv_layers.0.conv.weight": 1,
        "feature_projection.projection.bias": 2,
        "encoder.layers.0.attention.k_proj.bias": 3,
    }


def _vtc_checkpoint() -> dict[str, Any]:
    """Return weights of zeros under every name of VTC-2's checkpoint, in its shapes."""
    encoder, deep = "model.encoder.encoder.", "model.encoder.encoder.transformer."
    shapes: dict[str, tuple[int, ...]] = {
        f"model.encoder.feature_extractor.conv_layers.{k}.conv.weight": (512, 512 if k else 1, width)
        for k, width in enumerate((10, 3, 3, 3, 3, 2, 2))
    }
    shapes |= {f"model.encoder.feature_extractor.conv_layers.0.layer_norm.{n}": (512,) for n in ("weight", "bias")}
    shapes |= {f"{encoder}feature_projection.layer_norm.{n}": (512,) for n in ("weight", "bias")}
    shapes |= {
        f"{encoder}feature_projection.projection.weight": (768, 512),
        f"{encoder}feature_projection.projection.bias": (768,),
        f"{deep}pos_conv_embed.conv.bias": (768,),
        f"{deep}pos_conv_embed.conv.parametrizations.weight.original0": (1, 1, 128),
        f"{deep}pos_conv_embed.conv.parametrizations.weight.original1": (768, 48, 128),
    }
    square = {f"attention.{n}_proj": (768, 768) for n in "kvq"} | {"attention.out_proj": (768, 768)}
    wide = {"feed_forward.intermediate_dense": (3072, 768), "feed_forward.output_dense": (768, 3072)}
    norms = {"layer_norm": (768,), "final_layer_norm": (768,)}
    for name, shape in (square | wide | norms).items():
        shapes |= {f"{deep}layers.{k}.{name}.weight": shape for k in range(12)}
        shapes |= {f"{deep}layers.{k}.{name}.bias": shape[:1] for k in range(12)}
    shapes |= {f"{deep}layer_norm.{n}": (768,) for n in ("weight", "bias")}
    for label in vtc.LABELS:
        shapes |= {f"{vtc.HEAD}{label}.weight": (1, 768), f"{vtc.HEAD}{label}.bias": (1,)}
    torch = pytest.importorskip("torch")
    return {name: torch.zeros(shape) for name, shape in shapes.items()}


@pytest.mark.env
def test_vtc_builds_from_every_name_of_its_checkpoint() -> None:
    """Each weight has its place and none is missing; the scores of a window are HuBERT's 499 frames of it."""
    network = vtc.Network(_vtc_checkpoint(), "cpu", "float32")
    scores = network.scores(numpy.zeros((1, windows.WINDOW_SAMPLES), dtype=numpy.float32))
    assert scores.shape == (1, windows.WINDOW_FRAMES - 1, len(vtc.LABELS))


def _muted(seconds: float, *parts: tuple[float, float]) -> dict[str, Any]:
    samples = numpy.full(round(seconds * RATE), 1e-6, dtype=numpy.float32)
    for start, end in parts:
        samples[round(start * RATE) : round(end * RATE)] = 0
    return _item("muted", Audio.from_array(samples[None], RATE))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("item", "script", "where"),
    [
        pytest.param(_muted(30, (5, 16), (20, 29)), "F", [[5, 16]], id="a-window-long"),
        pytest.param(_muted(13, (9.5, 13)), "F", [[10, 13]], id="at-the-end"),
        pytest.param(_muted(12, (0, 12)), "F" * 50 + "-", [[0, 2]], id="heard-in-a-part"),
        pytest.param(_muted(30, (5, 16)), "-", None, id="nothing-heard"),
        pytest.param(_muted(30), "F", None, id="faint-sound"),
    ],
)
def test_vtc_notes_where_it_hears_a_voice_without_sound(
    item: dict[str, Any], script: str, where: list[list[int]] | None
) -> None:
    """The note has the time heard in windows whose samples are all 0; silence that is heard as silence has none."""
    [found] = _run(vtc, [item], Scripted("KOMF", script), window_step_s=1.0)
    name = windows.VOICE_WITHOUT_SOUND
    spans = None if where is None else [[a * 10**9, b * 10**9] for a, b in where]
    note = {"backend": "vtc", "counts": {name: len(where or [])}, "spans_ns": {name: spans}}
    assert found.get("notes") == (None if where is None else [note])


@pytest.mark.logic
@WORKERS
def test_the_stub_gives_spans_and_roles_within_the_audio(worker: Any) -> None:  # noqa: ANN401
    """Rows are ordered and inside the recording, and the only roles are child and adult."""
    [out] = _run(worker, [_item("a", _audio(13.01))])
    spans, roles = _rows(out, "spans"), _rows(out, "roles")
    assert spans and roles and {r[0] for r in roles} == set(ROLES)
    for rows in (spans, roles):
        assert [r[1] for r in rows] == sorted(r[1] for r in rows) and max(r[2] for r in rows) <= 13.01


@pytest.mark.logic
@WORKERS
def test_faults_stay_with_their_item(worker: Any) -> None:  # noqa: ANN401
    """Stereo, another rate, an injected fault, and out of memory fail their own item."""
    items = [
        _item("stereo", _audio(1, channels=2)),
        _item("rate", _audio(1, rate=8000)),
        _item("bad", _audio(1)),
        _item("oom", _audio(1)),
        _item("good", _audio(1)),
    ]
    found = _run(worker, items, faults={"fail_items": ["bad"], "oom_items": ["oom"]})
    kinds = [type(r.get("error")) for r in found]
    assert kinds == [ContentFault, ContentFault, ContentFault, ResourceFault, type(None)]
    assert "signal.resample" in str(found[1]["error"])


@pytest.mark.logic
@WORKERS
def test_unknown_params_and_refs_are_refused(worker: Any) -> None:  # noqa: ANN401
    """A setting no backend has is an error, and a model loads by its commit only."""
    with pytest.raises(ValidationError, match="bogus"):
        _run(worker, [_item("a", _audio(1))], bogus=1)
    with pytest.raises(ValueError, match="commit"):
        worker.load({"model": {"source": "hf", "id": worker.MODEL_ID, "identity": "main"}, "dtype": "float32"})


@pytest.mark.contract
def test_each_backend_serves_its_own_model_on_the_host() -> None:
    """The default is the model without a refusal."""
    found = {b.name: b for b in REGISTRY.backends(TASK)}
    assert {n: b.models for n, b in found.items()} == {
        "whisper-child-adult": (wca.MODEL_ID,),
        "vtc": (vtc.MODEL_ID,),
    }
    assert all(b.env.kind == "host" and b.min_input_ns == windows.STEP_NS for b in found.values())
    assert CATALOGUE.default(TASK).id == wca.MODEL_ID


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith((f"{TASK}::", "whisper-child-adult::", "vtc::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backends satisfy the generated contract on their stubs."""
    case()
