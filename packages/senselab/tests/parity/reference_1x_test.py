"""The 1.x producer's calls into 1.x, run as a child process against a recording stand-in for the 1.x package."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from senselab_core.runtime.call import TaskCall
from senselab_core.testing.consolidation import load_inventory

ROOT = Path(__file__).resolve().parents[4]
PRODUCER = ROOT / "benchmarks" / "parity_reference_1x.py"
STAND_IN = {
    "__init__.py": "",
    "_log.py": (
        "import json, os\n"
        "def log(call, **fields):\n"
        "    with open(os.environ['FAKE_1X_LOG'], 'a') as f:\n"
        "        f.write(json.dumps({'call': call, **fields}) + '\\n')\n"
    ),
    "audio/__init__.py": "",
    "audio/data_structures/__init__.py": (
        "class _Wave(list):\n    def tolist(self):\n        return [list(row) for row in self]\n"
        "class Audio:\n"
        "    def __init__(self, filepath=None, waveform=None, sampling_rate=16000, metadata=None):\n"
        "        self.filepath = filepath\n"
        "        self.waveform = _Wave(waveform if waveform is not None else [[float(len(str(filepath)))]])\n"
        "        self.sampling_rate = sampling_rate\n"
    ),
    "audio/tasks/__init__.py": "",
    "audio/tasks/preprocessing/__init__.py": (
        "def downmix_audios_to_mono(audios):\n    return audios\n"
        "from senselab._log import log\n"
        "from senselab.audio.data_structures import Audio\n"
        "def resample_audios(audios, resample_rate, lowcut=None, order=4):\n"
        "    log('resample', paths=[a.filepath for a in audios], rate=resample_rate, lowcut=lowcut, order=order)\n"
        "    return [Audio(filepath=a.filepath, waveform=[[v * 2 for v in a.waveform[0]]], sampling_rate=resample_rate)"
        " for a in audios]\n"
    ),
    "audio/tasks/speaker_embeddings/__init__.py": (
        "from senselab._log import log\n"
        "class _Vector(list):\n"
        "    def flatten(self):\n        return self\n"
        "    def tolist(self):\n        return list(self)\n"
        "def extract_speaker_embeddings_from_audios(audios, model, device=None):\n"
        "    log('embed', audios=[a.filepath for a in audios])\n"
        "    return [_Vector([float(len(audios))]) for _ in audios]\n"
    ),
    "audio/tasks/speech_to_text/__init__.py": (
        "from senselab._log import log\n"
        "class _Line:\n    text, speaker, start, end, avg_logprob = 'a', None, None, None, -0.1\n"
        "def transcribe_audios(audios, model, language=None, device=None, **kwargs):\n"
        "    log('transcribe', n=len(audios), language=language, kwargs=kwargs)\n"
        "    return [_Line() for _ in audios]\n"
    ),
    "utils/__init__.py": "",
    "utils/data_structures/__init__.py": (
        "class DeviceType(str):\n    pass\n"
        "class HFModel:\n    def __init__(self, **kw):\n        self.kw = kw\n"
        "SpeechBrainModel = PyannoteAudioModel = HFModel\n"
        "def Language(language_code):\n    return 'Language:' + language_code\n"
    ),
}


def _produce(
    tmp_path: Path, document: dict[str, Any], call: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the producer on `document`; return (its 1.x calls named `call`, or all but `resample`; its records by id)."""
    fake = tmp_path / "fake1x"
    for name, body in STAND_IN.items():
        path = fake / "senselab" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, "utf-8")
    items, out, log = tmp_path / "items.json", tmp_path / "records", tmp_path / "calls.jsonl"
    items.write_text(json.dumps(document), "utf-8")
    done = subprocess.run(  # noqa: S603 - the repo's own script under this interpreter
        [sys.executable, str(PRODUCER), "--items", str(items), "--out", str(out)],
        env={**os.environ, "PYTHONPATH": str(fake), "FAKE_1X_LOG": str(log)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    every = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    calls = [c for c in every if (c["call"] == call if call else c["call"] != "resample")]
    records = {p.stem: json.loads(p.read_text("utf-8")) for p in out.glob("*.json")}
    return calls, records


MODEL = {"id": "org/model", "revision": "0" * 40}
ITEMS = {f"u{k}": {"audio": f"/data/u{k}.flac"} for k in range(3)}


@pytest.mark.logic
def test_speaker_embeddings_embed_each_item_alone(tmp_path: Path) -> None:
    """Every item is one 1.x call over that item alone, so no item is padded to another's length."""
    calls, records = _produce(
        tmp_path, {"task": "audio.embeddings", "params": {}, "backend_params": {}, "model": MODEL, "items": ITEMS}
    )
    assert sorted(c["audios"][0] for c in calls) == sorted(i["audio"] for i in ITEMS.values())
    assert all(len(c["audios"]) == 1 for c in calls)
    assert {i: r["vector"] for i, r in records.items()} == {i: [1.0] for i in ITEMS}


@pytest.mark.logic
def test_member_speaker_embeddings_parity(tmp_path: Path) -> None:
    """C-1's `speaker_embeddings` member at its `members.yaml` configuration is Phase 3's parity call to 1.x.

    Its params are `audio.embeddings`' defaults, so the 1.x reference receives the call Phase 3's recorded parity ran
    (each item alone, no keyword); any other `layers`, `pool` or window is refused rather than dropped.
    """
    inventory = load_inventory(ROOT / "packages" / "senselab" / "tests" / "consolidation" / "members.yaml")
    (member,) = [m for g in inventory.groups for m in g.members if m.name == "speaker_embeddings"]
    assert (member.task, member.backend) == ("audio.embeddings", "speechbrain")
    assert member.params == TaskCall.parse_params(member.task, {}).model_dump(mode="json")
    producer = importlib.util.spec_from_file_location("parity_reference_1x", PRODUCER)
    assert producer and producer.loader
    module = importlib.util.module_from_spec(producer)
    producer.loader.exec_module(module)
    assert module.FIXED[member.task] == member.params
    document = {"task": member.task, "params": member.params, "backend_params": {}, "model": MODEL, "items": ITEMS}
    calls, records = _produce(tmp_path, document)
    baseline, _ = _produce(tmp_path / "phase-3", {**document, "params": {}})
    assert calls == baseline and all(len(c["audios"]) == 1 for c in calls)
    assert {i: r["vector"] for i, r in records.items()} == {i: [1.0] for i in ITEMS}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"language": None, "timestamps": "none"}, {"language": None, "kwargs": {"return_timestamps": False}}),
        (
            {"language": "en", "timestamps": "segment"},
            {"language": "Language:en", "kwargs": {"return_timestamps": True}},
        ),
        ({"language": None, "timestamps": "word"}, {"language": None, "kwargs": {"return_timestamps": "word"}}),
    ],
)
def test_speech_to_text_decodes_under_the_benchmark_params(
    tmp_path: Path, params: dict[str, Any], expected: dict[str, Any]
) -> None:
    """The 1.x call is given the benchmark's language and timestamp mode, not 1.x's own defaults."""
    tuning = {"max_new_tokens": 64, "chunk_length_s": 30, "batch_size": 2}
    document = {
        "task": "audio.speech_to_text",
        "params": params,
        "backend_params": tuning,
        "model": MODEL,
        "items": ITEMS,
    }
    calls, records = _produce(tmp_path, document)
    expected["kwargs"] |= tuning
    assert [{k: c[k] for k in ("language", "kwargs")} for c in calls] == [expected]
    assert set(records) == set(ITEMS)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("task", "params", "backend_params", "dropped"),
    [
        ("audio.embeddings", {"pooling": "mean"}, {}, "['pooling']"),
        ("audio.embeddings", {"layers": "all"}, {}, "['layers']"),
        ("audio.speech_to_text", {"language": None, "timestamps": "none"}, {"engine": "ct2"}, "['engine']"),
    ],
)
def test_a_param_the_1x_call_is_not_given_is_refused(
    tmp_path: Path, task: str, params: dict[str, Any], backend_params: dict[str, Any], dropped: str
) -> None:
    """A task or backend param with no 1.x counterpart stops the run instead of being dropped."""
    document = {"task": task, "params": params, "backend_params": backend_params, "model": MODEL, "items": ITEMS}
    (tmp_path / "items.json").write_text(json.dumps(document), "utf-8")
    done = subprocess.run(  # noqa: S603 - the repo's own script under this interpreter
        [sys.executable, str(PRODUCER), "--items", str(tmp_path / "items.json"), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode != 0 and f"not given the params {dropped}" in done.stderr


def _producer_module() -> Any:  # noqa: ANN401
    spec = importlib.util.spec_from_file_location("parity_reference_1x", PRODUCER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RESAMPLE = {"task": "signal.resample", "params": {"target_rate": 8000}, "backend_params": {}, "model": None}


@pytest.mark.logic
def test_every_record_names_the_senselab_it_was_made_by(tmp_path: Path) -> None:
    """Each record carries the file `senselab` was imported from, for the converter to check against the checkout."""
    _, records = _produce(tmp_path, {**RESAMPLE, "items": ITEMS})
    assert {r["senselab_file"] for r in records.values()} == {str(tmp_path / "fake1x" / "senselab" / "__init__.py")}


@pytest.mark.logic
def test_resample_audios_runs_once_over_the_raw_audio_at_the_target_rate(tmp_path: Path) -> None:
    """One 1.x `resample_audios` call takes the files as they are (no downmix, no 16 kHz step) to the target rate."""
    calls, records = _produce(tmp_path, {**RESAMPLE, "items": ITEMS}, call="resample")
    assert len(calls) == 1 and calls[0]["rate"] == 8000  # noqa: PLR2004 - the document's target_rate
    assert sorted(calls[0]["paths"]) == sorted(i["audio"] for i in ITEMS.values())
    assert set(records) == set(ITEMS)
    for item, record in records.items():
        assert record["task"] == "signal.resample" and record["sampling_rate"] == 8000  # noqa: PLR2004
        assert record["samples"] == [[2.0 * len(ITEMS[item]["audio"])]]


@pytest.mark.logic
def test_resample_audios_called_at_former_defaults(tmp_path: Path) -> None:
    """The 1.x `resample_audios` is called with the `members.yaml` former defaults of C-20's member, passed as given."""
    inventory = load_inventory(ROOT / "packages" / "senselab" / "tests" / "consolidation" / "members.yaml")
    (member,) = [m for g in inventory.groups for m in g.members if m.name == "resample_audios"]
    assert member.task == "signal.resample"
    former = _producer_module().RESAMPLE_FORMER_DEFAULTS
    assert {k: str(v) for k, v in former.items()} == member.former_defaults
    (call,), _ = _produce(tmp_path, {**RESAMPLE, "items": ITEMS}, call="resample")
    assert {k: call[k] for k in former} == former


@pytest.mark.logic
def test_a_resample_param_other_than_the_target_rate_is_refused(tmp_path: Path) -> None:
    """A param of `signal.resample` the 1.x call is not given stops the run."""
    document = {**RESAMPLE, "params": {"target_rate": 8000, "lowcut": 3000}, "items": ITEMS}
    (tmp_path / "items.json").write_text(json.dumps(document), "utf-8")
    done = subprocess.run(  # noqa: S603 - the repo's own script under this interpreter
        [sys.executable, str(PRODUCER), "--items", str(tmp_path / "items.json"), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode != 0 and "not given the params ['lowcut']" in done.stderr
