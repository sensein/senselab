"""`audio.classify` and `labels.membership` against 1.x `classify_audios` and the label readers on LibriSpeech."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.classify import transformers as tf
from senselab.audio.tasks.classify import yamnet as ym
from senselab.labels.tasks.membership import top_labels
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.workers import RealWorkers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "classify_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances each parity run compares."""
NS = 1_000_000_000
RATE = 16_000
ONE_X_PYTHON = "CLASSIFY_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""


def _device_params() -> list[str]:
    torch = pytest.importorskip("torch")
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _bound() -> Threshold:
    return RunConfigFile.load().thresholds.by_name["probability"]


def _rows(got: Intervals) -> dict[tuple[int, int], int]:
    return {
        (int(s), int(e)): i for i, (s, e) in enumerate(zip(got.start_ns.tolist(), got.end_ns.tolist(), strict=True))
    }


def _span(window: Mapping[str, Any]) -> tuple[int, int]:
    return round(window["start"] * NS), round(window["end"] * NS)


def compare_scores(golden: Sequence[Mapping[str, Any]], got: Intervals, bound: Threshold) -> int:
    """Check `got` against the 1.x windows `golden` and return how many windows it matched.

    A 1.x window is matched by its span. A window 2.x does not have must be one of 1.x's partial windows at the end
    of the audio: shorter than the longest and ending where the last one does. Each matched window's scores equal 1.x's
    for every label 1.x named, within `bound`.

    Raises:
        AssertionError: on an unmatched whole window, a label 2.x lacks, or a score outside `bound`.
    """
    assert got.values is not None
    rows = _rows(got)
    columns = {name: j for j, name in enumerate(got.value_names)}
    longest = max(e - s for s, e in map(_span, golden))
    last_end = max(e for _, e in map(_span, golden))
    matched = 0
    for window in golden:
        span = _span(window)
        if span not in rows:
            assert span[1] == last_end and span[1] - span[0] < longest, f"1.x window {span} has no 2.x window"
            continue
        matched += 1
        for label, score in window["label_scores"]:
            assert label in columns, f"2.x has no label {label!r}"
            value = got.values[rows[span], columns[label]]
            assert numpy.isclose(value, score, rtol=bound.rtol, atol=bound.atol), (span, label, value, score)
    return matched


def compare_top_label(golden: Sequence[Mapping[str, Any]], got: Intervals, bound: Threshold) -> int:
    """Check `top_labels(got, 1)` against 1.x `top_label` of each window it shares and return how many.

    The score equals 1.x's within `bound`, and the label is one 1.x scores within `bound` of its own top, so a tie
    between labels does not fail.

    Raises:
        AssertionError: on a score or a label 1.x does not have within `bound`.
    """
    top = top_labels(got, 1)
    assert top.values is not None
    rows, shared = _rows(got), 0
    for window in golden:
        if _span(window) not in rows:
            continue
        shared += 1
        best_score = window["top_label"][1]
        scores = dict(window["label_scores"])
        row = rows[_span(window)]
        assert numpy.isclose(top.values[row, 0], best_score, rtol=bound.rtol, atol=bound.atol), window["top_label"]
        assert abs(scores[str(top.label[row])] - best_score) <= bound.atol + bound.rtol * abs(best_score)
    return shared


def compare_top_k_labels(golden: Sequence[Mapping[str, Any]], got: Intervals, bound: Threshold, top_k: int) -> int:
    """Check `top_labels(got, top_k)` against 1.x `top_k_labels` of each window it shares and return how many.

    The kept labels' 1.x scores equal the scores 2.x kept, in rank order, within `bound`.

    Raises:
        AssertionError: on a rank whose score 1.x does not have within `bound`.
    """
    top = top_labels(got, top_k)
    assert top.values is not None
    rows, shared = _rows(got), 0
    for window in golden:
        if _span(window) not in rows:
            continue
        shared += 1
        scores = dict(window["label_scores"])
        row = rows[_span(window)]
        kept = [scores[str(label)] for label in top.label[row * top_k : (row + 1) * top_k]]
        wanted = [scores[label] for label in window["top_k_labels"]]
        assert numpy.allclose(kept, wanted, rtol=bound.rtol, atol=bound.atol), window["top_k_labels"]
        assert numpy.allclose(top.values[row * top_k : (row + 1) * top_k, 0], wanted, rtol=bound.rtol, atol=bound.atol)
    return shared


def check_reference(python: str) -> str:
    """Return `python` once it imports 1.x's `senselab.audio.tasks.classification`.

    Raises:
        AssertionError: the interpreter belongs to a 2.x checkout, which has no such module.
    """
    probe = subprocess.run(  # noqa: S603 - the interpreter the run names
        [python, "-c", "import senselab.audio.tasks.classification"], capture_output=True, text=True, check=False
    )
    assert probe.returncode == 0, f"{python} is not a 1.x interpreter (alpha {REFERENCE_1X}): {probe.stderr[-200:]}"
    return python


def _golden(kind: str, model: str, revision: str, device: str, directory: Path) -> dict[str, Any]:
    python = os.environ.get(ONE_X_PYTHON)
    assert python, f"set {ONE_X_PYTHON} to the interpreter of a synced checkout of alpha {REFERENCE_1X}"
    check_reference(python)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    reference = directory / f"{kind}-{device}.json"
    subprocess.run(  # noqa: S603 - the 1.x interpreter and our generator, both named by the run
        [python, str(GENERATOR), str(reference), str(archive), str(UTTERANCES), kind, model, revision, device],
        check=True,
    )
    golden: dict[str, Any] = json.loads(reference.read_text())
    assert len(golden["items"]) == UTTERANCES
    return golden


def _samples(item: Mapping[str, Any]) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(item["samples"]), dtype="<f8").astype(numpy.float32)


def _wire(name: str, samples: numpy.ndarray) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _scores(result: Mapping[str, Any]) -> Intervals:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["scores"])
    assert isinstance(out, Intervals)
    return out


def _member(name: str) -> Any:  # noqa: ANN401 - an inventory member
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


def _run_host(model: str, golden: Mapping[str, Any], device: str, params: Mapping[str, Any]) -> list[Intervals]:
    entry = CATALOGUE.entry(model)
    state = tf.load({"model": {"source": "hf", "id": model, "identity": entry.revision}, "device": device})
    task: dict[str, Any] = {
        "win_length_s": params.get("win_length"),
        "hop_length_s": params.get("hop_length"),
        "backend_params": {},
    }
    return [_scores(tf.handle(state, [_wire(i["id"], _samples(i))], task)[0]) for i in golden["items"]]


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_classify_audios_parity(device: str, tmp_path: Path) -> None:
    """Every window of AST 1.x scores, 2.x scores within the probability threshold, on each device."""
    assert (_member("classify_audios").task, _member("classify_audios").backend) == ("audio.classify", "transformers")
    golden = _golden("ast", tf.AST_MODEL, CATALOGUE.entry(tf.AST_MODEL).revision, device, tmp_path)
    assert golden["dtype"] == "torch.float32"
    for item, got in zip(golden["items"], _run_host(tf.AST_MODEL, golden, device, golden), strict=True):
        assert compare_scores(item["windows"], got, _bound()) >= 1, item["id"]


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_member_classify_emotions_parity(device: str, tmp_path: Path) -> None:
    """The emotion model's scores over the whole audio equal 1.x `classify_emotions_from_speech` within the bound."""
    assert _member("classify_emotions").model == tf.EMOTION_MODEL
    golden = _golden("emotion", tf.EMOTION_MODEL, CATALOGUE.entry(tf.EMOTION_MODEL).revision, device, tmp_path)
    assert golden["dtype"] == "torch.float32"
    for item, got in zip(golden["items"], _run_host(tf.EMOTION_MODEL, golden, device, golden), strict=True):
        assert compare_scores(item["windows"], got, _bound()) == 1, item["id"]


@pytest.mark.usecase
@pytest.mark.model
def test_member_classify_audios_yamnet_parity(real_worker: RealWorkers, tmp_path: Path) -> None:
    """YAMNet's frames and scores in its env equal 1.x's, from the hub archive's pinned mirror, frame count included."""
    assert _member("classify_audios_yamnet").backend == "yamnet"
    golden = _golden("yamnet", ym.MODEL_ID, CATALOGUE.entry(ym.MODEL_ID).revision, "cpu", tmp_path)
    worker = real_worker("audio.classify", "yamnet")
    task: dict[str, Any] = {"win_length_s": None, "hop_length_s": None, "backend_params": {}}
    for item in golden["items"]:
        samples = _samples(item)
        got = _scores(worker.run([_wire(item["id"], samples)], task)[0])
        assert len(got.start_ns) == ym.frame_count(samples.size), item["id"]
        assert len(item["windows"]) == len(got.start_ns), item["id"]
        assert compare_scores(item["windows"], got, _bound()) == len(got.start_ns), item["id"]


@pytest.mark.usecase
@pytest.mark.model
def test_member_top_label_parity(tmp_path: Path) -> None:
    """`labels.membership` with `top_k` 1 over the AST scores gives 1.x `top_label` of each window."""
    assert _member("top_label").task == "labels.membership" and _member("top_label").params["top_k"] == 1
    golden = _golden("ast", tf.AST_MODEL, CATALOGUE.entry(tf.AST_MODEL).revision, "cpu", tmp_path)
    for item, got in zip(golden["items"], _run_host(tf.AST_MODEL, golden, "cpu", golden), strict=True):
        assert compare_top_label(item["windows"], got, _bound()) >= 1, item["id"]


@pytest.mark.usecase
@pytest.mark.model
def test_member_level_probe_top_k_labels_parity(tmp_path: Path) -> None:
    """`labels.membership` with `top_k` 3 over the AST scores gives 1.x `top_k_labels` of each window."""
    assert _member("level_probe_top_k_labels").task == "labels.membership"
    golden = _golden("ast", tf.AST_MODEL, CATALOGUE.entry(tf.AST_MODEL).revision, "cpu", tmp_path)
    for item, got in zip(golden["items"], _run_host(tf.AST_MODEL, golden, "cpu", golden), strict=True):
        assert compare_top_k_labels(item["windows"], got, _bound(), golden["top_k"]) >= 1, item["id"]


def _intervals(spans: list[tuple[int, int]], names: tuple[str, ...], values: list[list[float]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([s for s, _ in spans], dtype=numpy.int64),
        end_ns=numpy.array([e for _, e in spans], dtype=numpy.int64),
        label=numpy.arange(len(spans), dtype=numpy.int64),
        clock_id="c",
        time_step_ns=1,
        value_names=names,
        value_units=("1",) * len(names),
        values=numpy.array(values, dtype=numpy.float64),
    )


def _window(span: tuple[int, int], scores: dict[str, float], k: int = 2) -> dict[str, Any]:
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return {
        "start": span[0] / NS,
        "end": span[1] / NS,
        "label_scores": [list(kv) for kv in ranked],
        "top_label": list(ranked[0]),
        "top_k_labels": [label for label, _ in ranked[:k]],
    }


BOUND = Threshold(rtol=0.0, atol=0.01)
FULL, HALF, TAIL = (0, 2 * NS), (NS, 3 * NS), (2 * NS, 3 * NS)


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no `senselab.audio.tasks.classification`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable)


@pytest.mark.logic
def test_scores_match_by_span_and_a_missing_window_is_only_a_shorter_tail() -> None:
    """1.x windows are matched by span; one 2.x lacks passes only as a tail shorter than the longest window."""
    got = _intervals([FULL, HALF], ("a", "b"), [[0.7, 0.3], [0.2, 0.8]])
    golden = [
        _window(FULL, {"a": 0.7, "b": 0.3}),
        _window(HALF, {"a": 0.2, "b": 0.8}),
        _window(TAIL, {"a": 1.0, "b": 0.0}),
    ]
    assert compare_scores(golden, got, BOUND) == 2
    assert compare_scores(golden[:2], got, BOUND) == 2
    with pytest.raises(AssertionError, match="no 2.x window"):
        compare_scores([_window((5 * NS, 7 * NS), {"a": 1.0}), *golden[:2]], got, BOUND)
    with pytest.raises(AssertionError, match="b"):
        compare_scores([_window(FULL, {"a": 0.7, "b": 0.5})], got, BOUND)
    with pytest.raises(AssertionError, match="zzz"):
        compare_scores([_window(FULL, {"a": 0.7, "zzz": 0.3})], got, BOUND)


@pytest.mark.logic
def test_top_label_tolerates_a_tie_within_the_bound_and_refuses_a_real_difference() -> None:
    """A label 1.x scores within the bound of its top passes; another label, or another score, fails."""
    got = _intervals([FULL], ("a", "b", "c"), [[0.600, 0.605, 0.1]])
    tied = _window(FULL, {"a": 0.605, "b": 0.600, "c": 0.1})
    assert compare_top_label([tied], got, BOUND) == 1
    wrong = _window(FULL, {"a": 0.9, "b": 0.605, "c": 0.1})
    with pytest.raises(AssertionError):
        compare_top_label([wrong], got, BOUND)
    low = _window(FULL, {"a": 0.6, "b": 0.6, "c": 0.1}) | {"top_label": ["b", 0.7]}
    with pytest.raises(AssertionError):
        compare_top_label([low], got, BOUND)


@pytest.mark.logic
def test_top_k_labels_compare_by_rank_score() -> None:
    """The kept labels' scores equal 1.x's in rank order; a swapped rank beyond the bound fails."""
    got = _intervals([FULL, HALF], ("a", "b", "c"), [[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    golden = [_window(FULL, {"a": 0.5, "b": 0.3, "c": 0.2}), _window(HALF, {"a": 0.1, "b": 0.2, "c": 0.7})]
    assert compare_top_k_labels(golden, got, BOUND, 2) == 2
    golden[1]["top_k_labels"] = ["c", "a"]
    with pytest.raises(AssertionError):
        compare_top_k_labels(golden, got, BOUND, 2)
