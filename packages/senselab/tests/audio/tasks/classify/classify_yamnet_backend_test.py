"""The `yamnet` backend of `audio.classify`: its frames and times, class names, archive and isolated declaration."""

import hashlib
import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.classify import yamnet as ym
from senselab.audio.tasks.classify import (
    yamnet_backend,  # noqa: F401 - declares the backend
)
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
RATE = 16_000
NS = 1_000_000_000
PARAMS: dict[str, Any] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}


def _ramp(seconds: float, rate: int = RATE, channels: int = 1) -> Audio:
    n = round(seconds * rate)
    x = (numpy.arange(n) / max(n, 1)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _run(items: list[dict[str, Any]], *, faults: dict[str, Any] | None = None, **params: Any) -> Any:  # noqa: ANN401
    state = ym.load({"stub": True})
    return ym.handle(state, items, {**PARAMS, **params, **({FAULT_KEY: faults} if faults else {})})


def _scores(result: dict[str, Any]) -> Intervals:
    out = from_wire_form(result["outputs"]["scores"])
    assert isinstance(out, Intervals)
    return out


@pytest.mark.logic
@pytest.mark.parametrize(
    ("samples", "frames"),
    [
        (1, 1),
        (15_599, 1),
        (15_600, 1),
        (15_601, 2),
        (23_280, 2),
        (23_281, 3),
        (16_000 * 5, 1 + (80_000 - 15_600 + 7_679) // 7_680),
    ],
)
def test_frame_count_is_one_patch_then_one_per_hop_rounded_up(samples: int, frames: int) -> None:
    """A series is padded to one patch of 15 600 samples, then to a whole number of 7 680-sample hops."""
    assert ym.frame_count(samples) == frames


@pytest.mark.contract
def test_output_is_intervals_of_scores_on_the_models_own_frames() -> None:
    """Frame k spans `[k * 0.48 s, k * 0.48 s + 0.96 s)` clamped to the audio, all labels scored in columns."""
    out = _scores(_run([_item("a", _ramp(2.3))])[0])
    n = ym.frame_count(round(2.3 * RATE))
    duration = round(2.3 * RATE) * NS // RATE
    assert n == 1 + -(-(36_800 - 15_600) // 7_680) == 4
    assert out.start_ns.tolist() == [k * 480_000_000 for k in range(n)]
    assert out.end_ns.tolist() == [min(k * 480_000_000 + 960_000_000, duration) for k in range(n)]
    assert out.label.tolist() == list(range(n)) and out.time_step_ns == 480_000_000
    assert out.value_names == ym.StubModel.names and out.value_units == ("1",) * len(ym.StubModel.names)
    assert out.values is not None and out.values.shape == (n, len(ym.StubModel.names)) and out.clock_id


@pytest.mark.logic
@pytest.mark.parametrize("seconds", [0.001, 0.5, 0.96, 0.975, 1.0, 1.5, 2.0, 7.33])
def test_every_frame_starts_inside_the_audio_and_the_last_one_ends_with_it(seconds: float) -> None:
    """On lengths that are not multiples of the hop, frames start before the end and times are ordered."""
    audio = _ramp(seconds)
    out = _scores(_run([_item("a", audio)])[0])
    duration = round(seconds * RATE) * NS // RATE
    assert out.start_ns[0] == 0 and (out.start_ns < duration).all() and (out.end_ns <= duration).all()
    assert (numpy.diff(out.start_ns) == 480_000_000).all() and (out.end_ns >= out.start_ns).all()
    assert out.end_ns[-1] == duration or out.end_ns[-1] == out.start_ns[-1] + 960_000_000


@pytest.mark.logic
def test_a_window_or_hop_is_refused() -> None:
    """YAMNet's frames are fixed; a window or hop that reaches the worker is an error, not ignored."""
    for params in ({"win_length_s": 1.0}, {"hop_length_s": 0.5}):
        given: dict[str, Any] = params
        with pytest.raises(ValueError, match="fixed"):
            _run([_item("a", _ramp(1.0))], **given)


@pytest.mark.logic
def test_scores_do_not_depend_on_batch_mates() -> None:
    """Items alone and together give the same scores; different audio gives different scores."""
    short, long = _item("s", _ramp(0.5)), _item("l", _ramp(3.0))
    together = _run([short, long])
    assert numpy.array_equal(_scores(together[0]).values, _scores(_run([short])[0]).values)  # type: ignore[arg-type]
    assert numpy.array_equal(_scores(together[1]).values, _scores(_run([long])[0]).values)  # type: ignore[arg-type]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"), [(_ramp(1.0, channels=2), "mono"), (_ramp(1.0, rate=8000), "16000 Hz")], ids=["stereo", "rate"]
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _ramp(1.0 + n / 10)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_scores(faulted[2]).values, _scores(clean[2]).values)  # type: ignore[arg-type]


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """The backend takes no params; one given is an error."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _ramp(1.0))], backend_params={"bogus": 1})


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": ym.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            ym.load(init)


@pytest.mark.logic
def test_class_names_are_the_display_names_of_the_class_map_in_order() -> None:
    """The map's `display_name` column is read with its quoting, in index order; a repeated name is refused."""
    text = 'index,mid,display_name\n0,/m/09x0r,Speech\n1,/m/05zppz,"Male speech, man speaking"\n2,/m/02zsn,Cough\n'
    assert ym.class_names(text) == ("Speech", "Male speech, man speaking", "Cough")
    with pytest.raises(ValueError, match="Cough"):
        ym.class_names(text + "3,/m/x,Cough\n")
    with pytest.raises(ValueError, match="display_name"):
        ym.class_names("index,mid\n0,/m/09x0r\n")


def _archive(path: Path, names: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in names.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.logic
def test_the_archive_unpacks_to_the_directory_holding_the_saved_model(tmp_path: Path) -> None:
    """The saved model is found wherever the archive roots it; a member outside the target is refused."""
    flat = _archive(tmp_path / "flat.tar", {"saved_model.pb": b"x", "assets/yamnet_class_map.csv": b"y"})
    assert ym.unpack(flat, tmp_path / "a") == tmp_path / "a"
    nested = _archive(tmp_path / "nested.tar", {"yamnet/saved_model.pb": b"x"})
    assert ym.unpack(nested, tmp_path / "b") == tmp_path / "b" / "yamnet"
    with pytest.raises(ValueError, match="saved_model.pb"):
        ym.unpack(_archive(tmp_path / "none.tar", {"readme": b"x"}), tmp_path / "c")
    with pytest.raises(tarfile.TarError):
        ym.unpack(_archive(tmp_path / "evil.tar", {"../escape": b"x", "saved_model.pb": b"x"}), tmp_path / "d")
    assert not (tmp_path / "escape").exists()


@pytest.mark.logic
def test_the_unpacked_files_must_be_the_pinned_ones(tmp_path: Path) -> None:
    """Each file is checked against its recorded sha256: a changed byte or a missing file refuses the load."""
    files = {"a.pb": b"graph", "variables/v.index": b"index"}
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    ym.verify_files(tmp_path, expected)
    (tmp_path / "variables" / "v.index").write_bytes(b"indeX")
    with pytest.raises(ValueError, match="variables/v.index"):
        ym.verify_files(tmp_path, expected)
    (tmp_path / "a.pb").unlink()
    with pytest.raises(ValueError, match="a.pb"):
        ym.verify_files(tmp_path, {"a.pb": expected["a.pb"]})


@pytest.mark.logic
def test_the_model_does_not_load_from_an_archive_that_is_not_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive whose files differ from the catalogue's is refused before TensorFlow reads it."""
    loaded: list[str] = []
    fake = SimpleNamespace(saved_model=SimpleNamespace(load=loaded.append), constant=None)
    monkeypatch.setitem(sys.modules, "tensorflow", fake)
    archive = _archive(tmp_path / "other.tar", {"saved_model.pb": b"not yamnet"})
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *args, **kwargs: str(archive))
    with pytest.raises(ValueError, match="saved_model.pb|missing"):
        ym.Yamnet({"id": ym.MODEL_ID, "identity": "a" * 40}, "float32")
    assert loaded == []


@pytest.mark.contract
def test_the_catalogue_records_the_sha256_of_each_file_of_the_archive_and_the_worker_checks_them() -> None:
    """The four member files of Google's archive are the catalogue's `files`, and the worker holds the same digests."""
    recorded = dict(CATALOGUE.entry(ym.MODEL_ID).files)
    assert sorted(recorded) == [
        "assets/yamnet_class_map.csv",
        "saved_model.pb",
        "variables/variables.data-00000-of-00001",
        "variables/variables.index",
    ]
    assert ym.FILES == recorded


@pytest.mark.contract
def test_backend_is_isolated_takes_no_window_and_its_model_is_the_catalogue_mirror() -> None:
    """An isolated `yamnet` env on CPU; window and hop only at their defaults; the model pinned by commit."""
    spec = next(b for b in REGISTRY.backends("audio.classify") if b.name == "yamnet")
    assert spec.env.kind == "isolated" and spec.env.name == "yamnet" and spec.worker in spec.worker_sources
    assert spec.models == (ym.MODEL_ID,) and spec.batch_invariant and spec.devices == ("cpu",)
    assert dict(spec.supports) == {"win_length_s": (None,), "hop_length_s": (None,)}
    assert spec.min_input_ns is None
    entry = CATALOGUE.entry(ym.MODEL_ID)
    assert entry.tasks == ("audio.classify",) and list(entry.backends) == ["yamnet"] and len(entry.revision) == 40
    assert entry.license.expression == "Apache-2.0" and entry.license.verified["how"] == "hf-card"
    assert str(entry.license.verified["date"]) == "2026-12-15"
    assert entry.license.source == f"{ym.MODEL_ID} README.md at {entry.revision}"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith("yamnet::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()
