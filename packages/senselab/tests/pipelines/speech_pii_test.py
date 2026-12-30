"""`pipelines.speech_pii`: a video's soundtrack, transcribed, aligned, searched for PII and redacted."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import canned_cut_off_fixture
import canned_late_fixture
import canned_silent_fixture
import canned_unheard_fixture
import numpy
import pytest
from senselab._api import doubtful_times
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.forced_alignment import qwen_aligner as aligner_worker
from senselab.audio.tasks.forced_alignment.common import State
from senselab.audio.tasks.redact import mask as redact_worker
from senselab.audio.tasks.speech_to_text import huggingface as asr_worker
from senselab.pipelines import speech_pii
from senselab.signal.tasks import channels as channels_worker
from senselab.signal.tasks import resample as resample_worker
from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans import transformers as pii_worker
from senselab.text.tasks.pii_spans.profile import packaged_profile
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import REGISTRY, TaskSpec
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.pipeline import Pipeline, PipelineError
from senselab_core.kernel.results import Intervals, Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import pcm
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.execution.ancestry import EntryNode
from senselab_core.runtime.execution.job import as_declared
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.layers import LoadedProfile, load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import scratch_directory, synth_video
from senselab_worker.units import NS_PER_S
from silent_run_fixture import silent_recording
from silent_video_fixture import demuxed_silent, reached

import senselab as sl
from senselab import doubtful

GIVEN = {"pad_s": 0.0, "expand_to_neighbors": False}
GPU_HOST = HardwareInfo(
    cpu_count=8,
    memory_bytes=2**36,
    gpus=(GpuInfo(name="planning GPU", memory_bytes=2**37, driver="1"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
"""A host with one GPU, so the cuda backends place; planning starts no worker."""
RATE, SECONDS = 48_000, 12
NOISE = 0.005
"""The amplitude of the background, under the stub aligner's voicing level of 0.01."""
BURST_AT, BURST_S = 1, 1
"""Seconds into each third at which a burst of speech starts, and how long it lasts; the thirds are 4 s apart."""
MODEL_STEPS = {
    "audio.speech_to_text": "transformers",
    "audio.align": "qwen-aligner",
    "audio.diarize": "sortformer",
    "text.pii_spans": "transformers",
}
"""The backend whose own worker code and stub model do each step that runs a model."""
PROTOCOL_PORTS = {"Text", "RegularSeries", "Sequenced", "Timed"}
"""The port types that are protocols: a concrete type satisfies one without being it."""


def _spec(name: str) -> TaskSpec:
    return next(t for t in REGISTRY.tasks() if t.name == name)


def _config(**settings: Any) -> LoadedProfile:  # noqa: ANN401
    return load_profile("run", "default", overrides={"pipelines": {speech_pii.NAME: {**GIVEN, **settings}}})


def _nodes(config: LoadedProfile | None = None) -> dict[str, TaskNode]:
    return {n.id: n for n in speech_pii.build(config or _config()).graph().nodes if isinstance(n, TaskNode)}


def _resolved_types(nodes: dict[str, TaskNode], edges: set[tuple[str, str]]) -> dict[str, str]:
    """Return the type each output port holds in the graph: the declared one, or for a `like` port the type wired in."""
    specs: dict[str, TaskSpec] = {n.id: _spec(n.task) for n in nodes.values()}
    held = {f"input.{name}": kind for name, kind in {"video": "Video"}.items()}
    for node_id, spec in specs.items():
        held |= {f"{node_id}.{port}": kind for port, kind in spec.outputs.items()}
    for node_id, spec in specs.items():
        for output, port in spec.like.items():
            source = next(s for s, t in edges if t == f"{node_id}.{port}")
            held[f"{node_id}.{output}"] = held[source]
    return held


@pytest.mark.logic
def test_the_soundtrack_is_demuxed_mixed_down_resampled_transcribed_aligned_searched_and_redacted() -> None:
    """One video in; the demuxed audio is redacted by the spans found in the aligned transcript of its mono copy."""
    graph = speech_pii.build(_config()).graph()
    assert [(n.id, n.task) for n in graph.nodes if isinstance(n, TaskNode)] == [
        ("demux", "multimodal.demux"),
        ("mono", "signal.channels"),
        ("rate", "signal.resample"),
        ("asr", "audio.speech_to_text"),
        ("align", "audio.align"),
        ("pii", "text.pii_spans"),
        ("redact", "audio.redact"),
        ("turns", "audio.diarize"),
        ("unwritten", "audio.unwritten_speech"),
        ("mask", "audio.mask_spans"),
    ]
    assert {(e.source, e.target, e.kind) for e in graph.edges} == {
        ("input.video", "demux.video", "plain"),
        ("demux.audio", "mono.series", "plain"),
        ("mono.channels", "rate.series", "plain"),
        ("rate.series", "asr.audio", "plain"),
        ("rate.series", "align.audio", "plain"),
        ("asr.transcript", "align.transcript", "plain"),
        ("align.transcript", "pii.text", "plain"),
        ("demux.audio", "redact.audio", "plain"),
        ("pii.spans", "redact.spans", "plain"),
        ("align.transcript", "redact.transcript", "plain"),
        ("rate.series", "turns.audio", "plain"),
        ("turns.turns", "unwritten.turns", "plain"),
        ("align.transcript", "unwritten.transcript", "plain"),
        ("demux.audio", "mask.audio", "plain"),
        ("redact.masked", "mask.spans", "collect"),
        ("unwritten.gaps", "mask.spans", "collect"),
        ("unwritten.overlaps", "mask.spans", "collect"),
    }
    assert dict(graph.inputs) == {"video": "Video"}
    assert set(graph.outputs) == {"audio", "gaps", "masked", "overlaps", "spans", "transcript"}


@pytest.mark.logic
def test_speech_pii_has_no_conversion_nodes() -> None:
    """Every edge joins a type to itself, or to the protocol port it satisfies; no node only converts."""
    pipeline = speech_pii.build(_config())
    assert sl.validate(pipeline) == []
    nodes = _nodes()
    edges = {(e.source, e.target) for e in pipeline.graph().edges}
    held = _resolved_types(nodes, edges)
    declared = {f"{n.id}.{p}": k for n in nodes.values() for p, k in _spec(n.task).inputs.items()}
    joins = {(held[s], declared[t]) for s, t in edges}
    assert joins == {
        ("Video", "Video"),
        ("Audio", "RegularSeries"),
        ("Audio", "Audio"),
        ("Transcript", "Transcript"),
        ("Transcript", "Text"),
        ("TextSpans", "TextSpans"),
        ("Intervals", "Intervals"),
        ("Intervals", "list[Intervals]"),
    }
    assert {(a, b) for a, b in joins if a != b and b not in PROTOCOL_PORTS | {f"list[{a}]"}} == set()
    assert {held[f"{n}.{p}"] for n, p in (("mono", "channels"), ("rate", "series"))} == {"Audio"}
    for node in nodes.values():
        spec = _spec(node.task)
        assert set(spec.inputs.values()) != {"Transcript"} or set(spec.outputs.values()) != {"Text"}


@pytest.mark.logic
def test_the_audio_is_mixed_to_mono_and_resampled_to_the_asr_models_rate() -> None:
    """The rate is the ASR model's `audio_rate` from the catalogue, and the aligner takes the same rate."""
    nodes = _nodes()
    default = CATALOGUE.default("audio.speech_to_text")
    rate = CATALOGUE.input_targets(default.id)["audio_rate"]
    assert (nodes["mono"].task, nodes["mono"].params["op"]) == ("signal.channels", "mean")
    assert (nodes["rate"].task, nodes["rate"].params["target_rate"]) == ("signal.resample", rate)
    aligner = CATALOGUE.entry(speech_pii.packaged_settings()["align_model"])
    assert aligner.max_input is not None and aligner.max_input.sampling_rate == rate
    assert nodes["asr"].model is None


@pytest.mark.logic
def test_words_are_placed_by_alignment_of_the_asr_segments_before_redaction() -> None:
    """The ASR gives segments with the model's spans, the pinned aligner places their words, redaction reads those."""
    nodes = _nodes()
    assert nodes["asr"].params["timestamps"] == "segment"
    aligner = speech_pii.packaged_settings()["align_model"]
    assert str(nodes["align"].model) == f"{aligner}@{CATALOGUE.entry(aligner).revision}"
    redact = nodes["redact"]
    assert redact.params == {
        "pad_s": 0.0,
        "fill": "silence",
        "bleep_hz": None,
        "expand_to_neighbors": False,
        "mask_doubtful_times": True,
    }


@pytest.mark.logic
@pytest.mark.parametrize(
    "config",
    [
        None,
        load_profile("run", "default"),
        load_profile("run", "default", overrides={"pipelines": {speech_pii.NAME: {}}}),
    ],
    ids=["no-config", "no-section", "empty-section"],
)
def test_with_no_settings_a_mask_is_wide_and_each_setting_can_be_changed(config: LoadedProfile | None) -> None:
    """The packaged settings are the defaults: 0.3 s of silence beyond the words beside the masked one."""
    wide = {
        "pad_s": 0.3,
        "fill": "silence",
        "bleep_hz": None,
        "expand_to_neighbors": True,
        "mask_doubtful_times": True,
    }
    nodes = {n.id: n for n in speech_pii.build(config).graph().nodes if isinstance(n, TaskNode)}
    assert nodes["redact"].params == wide
    assert str(nodes["align"].model).startswith("Qwen/Qwen3-ForcedAligner-0.6B@")
    for changed in (
        {"pad_s": 0.1},
        {"expand_to_neighbors": False},
        {"mask_doubtful_times": False},
        {"fill": "bleep", "bleep_hz": 500.0},
    ):
        section = {"pipelines": {speech_pii.NAME: changed}}
        given = _nodes(load_profile("run", "default", overrides=section))
        assert given["redact"].params == {**wide, **changed}


@pytest.mark.logic
@pytest.mark.parametrize(
    ("which", "masks"),
    [("gaps", {"gaps"}), ("overlaps", {"overlaps"}), ("both", {"gaps", "overlaps"})],
)
def test_speech_that_was_not_written_is_listed_whole_and_masked_as_set(which: str, masks: set[str]) -> None:
    """The setting picks the lists that reach the mask, and the pipeline gives both."""
    graph = speech_pii.build(_config(mask_unwritten=which, unwritten_margin_s=0.5)).graph()
    nodes = {n.id: n for n in graph.nodes if isinstance(n, TaskNode)}
    assert (
        all(graph.outputs[port] == f"unwritten.{port}" for port in ("gaps", "overlaps"))
        and nodes["unwritten"].params["margin_s"] == 0.5
    )
    assert (graph.outputs["audio"], graph.outputs["masked"]) == ("mask.audio", "mask.masked")
    read = {e.source for e in graph.edges if e.target == "mask.spans"}
    assert read == {"redact.masked", *(f"unwritten.{port}" for port in masks)}
    assert (nodes["mask"].params["pad_s"], nodes["mask"].params["fill"]) == (0.0, "silence")


@pytest.mark.logic
def test_another_diarizer_is_named_by_a_setting() -> None:
    """The turns come from the model of `diarize_model` at its pinned revision, by default one without a sign-up.

    pyannote is told to keep the speech of several people at once, which Sortformer gives without a setting.
    """
    packaged = speech_pii.packaged_settings()["diarize_model"]
    other = "pyannote/speaker-diarization-community-1"

    def turns(**changed: Any) -> Any:  # noqa: ANN401 - settings of the pipeline, its node
        graph = speech_pii.build(_config(**changed)).graph()
        return next(n for n in graph.nodes if isinstance(n, TaskNode) and n.id == "turns")

    assert str(turns().model) == f"{packaged}@{CATALOGUE.entry(packaged).revision}"
    assert not CATALOGUE.entry(packaged).license.gated
    assert str(turns(diarize_model=other).model) == f"{other}@{CATALOGUE.entry(other).revision}"
    assert turns(diarize_model=other).backend_params == {"pyannote": {"exclusive": False}}


@pytest.mark.logic
def test_diarizer_with_no_model_uses_the_default_not_pyannote() -> None:
    """`None` now means the catalogue default, Sortformer: no pyannote-only `exclusive` setting is set for it."""
    assert speech_pii._diarizer(None).model is None
    assert dict(speech_pii._diarizer(None).backend_params) == {}
    pyannote = "pyannote/speaker-diarization-community-1"
    diarizer = speech_pii._diarizer(f"{pyannote}@{CATALOGUE.entry(pyannote).revision}")
    assert dict(diarizer.backend_params) == {"pyannote": {"exclusive": False}}


@pytest.mark.logic
def test_speech_that_nobody_looked_for_is_not_an_empty_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With `none` no diarizer is in the pipeline, the sound is that of `redact`, and neither list was requested."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    built, ports = speech_pii.build(_config(mask_unwritten="none")), ("audio", "gaps", "overlaps")
    graph = built.graph()
    assert (graph.outputs["audio"], graph.outputs["masked"]) == ("redact.audio", "redact.masked")
    assert "audio.diarize" not in {n.task for n in graph.nodes if isinstance(n, TaskNode)}
    canned = {k: v for k, v in _canned().items() if k != "audio.diarize"}
    with silent_recording(built, ports, tmp_path, canned_silent_fixture.__name__, canned) as (pipeline, records):
        results = sl.run(pipeline, records)
        assert not results.failures, results.failures
        said = [_output(results, port) for port in ports[1:]]
    assert [s.cause for s in said if isinstance(s, Absent)] == ["not-requested"] * 2


@pytest.mark.logic
def test_by_default_both_kinds_of_speech_that_was_not_written_are_masked() -> None:
    """The packaged settings mask gaps from 0.3 s beyond the words, and speech of several people at once."""
    given = speech_pii.packaged_settings()
    assert (given["mask_unwritten"], given["unwritten_margin_s"]) == ("both", 0.3)


@pytest.mark.logic
def test_a_run_config_names_the_models_the_language_the_family_and_the_mask() -> None:
    """The slice's models, language and PII family reach their nodes; a bleep carries its frequency."""
    default = CATALOGUE.default("audio.speech_to_text")
    other = "openai/whisper-large-v3"
    assert other in {e.id for e in CATALOGUE.entries}
    nodes = _nodes(
        _config(language="en", family="story-recall", fill="bleep", bleep_hz=1000.0, pad_s=0.25, asr_model=default.id)
    )
    assert nodes["asr"].params["language"] == "en" and nodes["align"].params["language"] == "en"
    assert nodes["pii"].params["family"] == "story-recall"
    assert nodes["redact"].params == {
        "pad_s": 0.25,
        "fill": "bleep",
        "bleep_hz": 1000.0,
        "expand_to_neighbors": False,
        "mask_doubtful_times": True,
    }
    assert str(nodes["asr"].model) == f"{default.id}@{default.revision}"


@pytest.mark.logic
@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"pad_s": -1.0}, "pad_s"),
        ({"expand_to_neighbors": "wide"}, "expand_to_neighbors"),
        ({"mask_unwritten": "all"}, "mask_unwritten"),
        ({"unwritten_margin_s": -1.0}, "margin_s"),
        ({**GIVEN, "window": 3}, "window"),
        ({**GIVEN, "fill": "bleep"}, "bleep_hz"),
        ({**GIVEN, "bleep_hz": 100.0}, "bleep_hz"),
        ({**GIVEN, "asr_model": "nobody/nothing"}, "nobody/nothing"),
        ({**GIVEN, "align_model": 5}, "align_model"),
        ({"diarize_model": 5}, "diarize_model"),
        ({"diarize_model": "nobody/nothing"}, "nobody/nothing"),
        ("pad_s", "mapping"),
    ],
    ids=[
        "negative-margin",
        "no-switch",
        "unknown-kind",
        "negative-unwritten-margin",
        "unknown-key",
        "bleep-without-hz",
        "hz-without-bleep",
        "unknown-model",
        "not-text",
        "diarizer-not-text",
        "unknown-diarizer",
        "mapping",
    ],
)
def test_a_malformed_section_is_refused(section: Any, match: str) -> None:  # noqa: ANN401
    """The section is a mapping of the keys `build` reads, with values the steps take and models the catalogue pins."""
    config = load_profile("run", "default", overrides={"pipelines": {speech_pii.NAME: section}})
    with pytest.raises(PipelineError, match=match):
        speech_pii.build(config)


@pytest.mark.logic
def test_an_aligner_that_writes_other_words_than_the_recognizers_is_refused_before_the_run() -> None:
    """A name would not be found in the phones; the message names the aligner and what to choose instead."""
    with pytest.raises(PipelineError) as refused:
        speech_pii.build(_config(align_model="drivendata/pasketti-phonetic"))
    message = str(refused.value)
    assert "drivendata/pasketti-phonetic writes the words it hears" in message
    assert speech_pii.packaged_settings()["align_model"] in message and "facebook/mms-1b-all" in message


@pytest.mark.logic
def test_another_profile_kind_is_refused_and_the_listing_has_the_defaults() -> None:
    """Only a run config gives settings; `packaged_pipelines` lists the pipeline as it is with none."""
    with pytest.raises(PipelineError, match="run config"):
        speech_pii.build(load_profile("execution", "laptop"))
    found = {f["name"]: f for f in sl.packaged_pipelines()}
    assert found[speech_pii.NAME]["inputs"] == {"video": "Video"}
    assert set(found[speech_pii.NAME]["outputs"]) == {"audio", "gaps", "masked", "overlaps", "spans", "transcript"}
    assert found[speech_pii.NAME]["listing"] == speech_pii.build().listing()


@pytest.mark.logic
@pytest.mark.parametrize("visible", [None, "0", ""])
def test_the_pipeline_plans_on_a_gpu_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: str | None) -> None:
    """Over a record of a video, each node places on a backend; the models run on cuda, under any planner env."""
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    from senselab_core.testing.synth_video import scratch_directory, synth_video  # noqa: PLC0415 - this test alone

    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    video = synth_video(scratch_directory() / "plan.avi", frames=50)
    outer = sl.Pipeline("redacted_records")
    found = outer.add(speech_pii.build(_config()), video=outer.map(outer.input("video", "list[Video]")))
    outer.output(audio=found.out.audio)
    dataset = sl.Dataset.from_records([{"id": "r0", "inputs": {"video": str(video.source)}}])
    execution = ExecutionProfile.load("laptop", {"devices": ["cuda", "cpu"]})
    placed = sl.plan(outer, dataset, execution=execution, hardware=GPU_HOST)
    stacks = {n.rsplit("/", 1)[-1]: p for n, p in placed.placement.nodes.items()}
    assert {"demux", "mono", "rate", "asr", "align", "pii", "redact"} <= set(stacks)
    assert stacks["asr"].device == "cuda" and stacks["align"].device == "cuda" and stacks["pii"].device == "cuda"


def _soundtrack() -> Audio:
    """Return stereo noise below the stub aligner's voicing level with a tone burst in the middle of each third."""
    rng = numpy.random.default_rng(0)
    x = rng.uniform(-NOISE, NOISE, (2, SECONDS * RATE)).astype(numpy.float32)
    for k in range(3):
        start = (k * SECONDS // 3 + BURST_AT) * RATE
        t = numpy.arange(BURST_S * RATE) / RATE
        x[:, start : start + BURST_S * RATE] += (0.3 * numpy.sin(2 * numpy.pi * 440.0 * t)).astype(numpy.float32)
    return Audio.from_array(x, float(RATE))


def _handle(worker: Any, state: Any, inputs: dict[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    [result] = worker.handle(state, [{"id": "a", "inputs": inputs}], {**params, "backend_params": {}})
    assert "outputs" in result, result.get("error")
    outputs: dict[str, Any] = result["outputs"]
    return outputs


@pytest.mark.logic
def test_a_stereo_48_khz_soundtrack_is_masked_at_the_words_that_hold_a_digit() -> None:
    """Stub models in the pipeline's order: only the words the PII spans touch are silenced, in the full-rate stereo.

    The stub ASR gives three one-word segments (`w` and four hex digits), the stub aligner places each word, the stub
    PII model spans the digit runs. A word with no digit keeps its samples apart from the transcript's time step.
    """
    nodes = _nodes()
    stereo = _soundtrack()
    wire = wire_form(stereo, READER)
    mixed = _handle(channels_worker, None, {"series": wire}, nodes["mono"].params)
    rated = _handle(resample_worker, None, {"series": mixed["channels"]}, nodes["rate"].params)
    heard = _handle(
        asr_worker, asr_worker.load({"stub": True, "device": "cpu"}), {"audio": rated["series"]}, nodes["asr"].params
    )
    placed = _handle(
        aligner_worker,
        aligner_worker.load({"stub": True, "device": "cpu"}),
        {"audio": rated["series"], "transcript": heard["transcript"]},
        nodes["align"].params,
    )
    transcript = from_wire_form(placed["transcript"])
    assert isinstance(transcript, Transcript)
    text = as_declared(_spec("text.pii_spans"), {"text": transcript})["text"]
    found = _handle(
        pii_worker,
        pii_worker.load({"stub": True, "device": "cpu"}),
        {"text": wire_form(cast(Frozen, text))},
        {"profile": packaged_profile().model_dump(mode="json"), "family": None},
    )
    done = _handle(
        redact_worker,
        None,
        {"audio": wire, "spans": found["spans"], "transcript": placed["transcript"]},
        nodes["redact"].params,
    )
    masked = from_wire_form(done["masked"])
    assert isinstance(masked, Intervals)
    words = [w for s in transcript.segments for w in s.children if any(c.isdigit() for c in w.text)]
    assert words and len(masked.start_ns) >= 1
    assert all(b - a < 2 * NS_PER_S for a, b in zip(masked.start_ns, masked.end_ns, strict=True))
    step = transcript.time_step_ns or 0
    for word in words:
        assert word.span is not None
        assert any(
            a <= word.span.start_ns and word.span.end_ns <= b + 1
            for a, b in zip(masked.start_ns, masked.end_ns, strict=True)
        ), (word.text, word.span, list(zip(masked.start_ns, masked.end_ns, strict=True)))
    for a, b in zip(masked.start_ns, masked.end_ns, strict=True):
        assert any(w.span is not None and w.span.start_ns - step <= a and b <= w.span.end_ns + step for w in words)
    out = from_wire_form(done["audio"])
    before, after = numpy.asarray(series.samples_of(stereo)), numpy.asarray(series.samples_of(out))
    assert after.shape == before.shape == (2, SECONDS * RATE)
    keep = numpy.ones(before.shape, dtype=bool)
    for a, b in zip(masked.start_ns, masked.end_ns, strict=True):
        first, stop = a * RATE // NS_PER_S, -(-b * RATE // NS_PER_S)
        assert not after[:, first:stop].any() and before[:, first:stop].any()
        keep[:, first:stop] = False
    assert numpy.array_equal(after[keep], before[keep])


class _Placing(aligner_worker.StubModel):
    """The stub aligner, keeping the languages it was asked to align in."""

    def __init__(self) -> None:
        self.languages: list[str] = []

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:
        """Place `text` as the stub does."""
        self.languages.append(language)
        return super().align(samples, text, language)


@pytest.mark.logic
def test_the_language_the_asr_detects_is_the_one_the_words_are_aligned_in() -> None:
    """No `language` in the run config: French speech is aligned as French, and only a mixed recording is refused."""
    nodes = _nodes()
    assert nodes["asr"].params["language"] is None and nodes["align"].params["language"] is None
    audio = Audio.from_array(numpy.asarray(series.samples_of(_soundtrack()))[:1, ::3], 16000.0)
    items = []
    for name, code in (("a", "fr"), ("b", None), ("c", "de")):
        pipe = asr_worker.StubPipeline()
        pipe.detects = code or "fr"
        state = asr_worker.State(pipe, 16000, 20_000_000)
        transcript = _handle(asr_worker, state, {"audio": wire_form(audio, READER)}, nodes["asr"].params)["transcript"]
        assert transcript["language"] == pipe.detects
        held = transcript if code else {**transcript, "language": "und"}
        items.append({"id": name, "inputs": {"audio": wire_form(audio, READER), "transcript": held}})
    placing = _Placing()
    results = aligner_worker.handle(State(placing), items, {**nodes["align"].params, "backend_params": {}})
    assert set(placing.languages) == {"French", "German"}
    assert [r["outputs"]["transcript"]["language"] if "outputs" in r else None for r in results] == ["fr", None, "de"]
    assert "this recording's could not be told" in str(results[1]["error"])


@pytest.mark.logic
def test_a_pii_word_the_aligner_cannot_place_inside_its_segment_is_masked_over_the_asr_segment() -> None:
    """The ASR's first segment ends mid-word, so the aligner leaves its one word without a span; the mask covers it.

    The word of `w` and four digits is spoken from 1 s to 2 s of the first third; the segment the ASR gave ends at
    1.5 s, so the word crosses its edge and has no span. Redaction places it by the segment's span, which the aligner
    keeps.
    """
    nodes = _nodes()
    wire = wire_form(_soundtrack(), READER)
    mixed = _handle(channels_worker, None, {"series": wire}, nodes["mono"].params)
    rated = _handle(resample_worker, None, {"series": mixed["channels"]}, nodes["rate"].params)
    heard = _handle(
        asr_worker, asr_worker.load({"stub": True, "device": "cpu"}), {"audio": rated["series"]}, nodes["asr"].params
    )
    cut = int(1.5 * NS_PER_S)
    heard["transcript"]["segments"][0]["span"]["end_ns"] = cut
    placed = _handle(
        aligner_worker,
        aligner_worker.load({"stub": True, "device": "cpu"}),
        {"audio": rated["series"], "transcript": heard["transcript"]},
        nodes["align"].params,
    )
    transcript = from_wire_form(placed["transcript"])
    assert isinstance(transcript, Transcript)
    first = transcript.segments[0]
    assert [w.span for w in first.children] == [None]
    assert first.span is not None and (first.span.start_ns, first.span.end_ns) == (0, cut)
    text = as_declared(_spec("text.pii_spans"), {"text": transcript})["text"]
    found = _handle(
        pii_worker,
        pii_worker.load({"stub": True, "device": "cpu"}),
        {"text": wire_form(cast(Frozen, text))},
        {"profile": packaged_profile().model_dump(mode="json"), "family": None},
    )
    done = _handle(
        redact_worker,
        None,
        {"audio": wire, "spans": found["spans"], "transcript": placed["transcript"]},
        nodes["redact"].params,
    )
    masked = from_wire_form(done["masked"])
    assert isinstance(masked, Intervals)
    step = transcript.time_step_ns or 0
    covers = [(a, b) for a, b in zip(masked.start_ns, masked.end_ns, strict=True) if a <= step and b >= cut]
    assert covers, (cut, list(zip(masked.start_ns, masked.end_ns, strict=True)))


class _Collapses:
    """An aligner that places `call` and collapses the words after it, as a real one does on a word it cannot hear."""

    step_ns = 20_000_000

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:  # noqa: ARG002
        return [("call", 0.1, 0.4, True), ("me", 1.2, 1.2, True), ("1234", 1.2, 1.2, True)]


@pytest.mark.logic
def test_a_pii_word_the_aligner_collapses_in_an_untimed_segment_is_masked_over_all_the_audio() -> None:
    """With no span from the ASR the segment spans the audio it was placed in, so a collapsed word is not left audible.

    The transcript's one segment has no span; the aligner places `call` at 0.1 s to 0.4 s and collapses `me 1234`. The
    mask of the PII word, which has no span, covers the whole recording and not the 300 ms of `call`.
    """
    nodes = _nodes()
    wire = wire_form(_soundtrack(), READER)
    mixed = _handle(channels_worker, None, {"series": wire}, nodes["mono"].params)
    rated = _handle(resample_worker, None, {"series": mixed["channels"]}, nodes["rate"].params)
    heard = _handle(
        asr_worker, asr_worker.load({"stub": True, "device": "cpu"}), {"audio": rated["series"]}, nodes["asr"].params
    )
    untimed: dict[str, Any] = {"text": "call me 1234", "span": None, "confidence": None, "children": []}
    heard["transcript"]["segments"] = [untimed]
    placed = _handle(
        aligner_worker,
        State(_Collapses()),
        {"audio": rated["series"], "transcript": heard["transcript"]},
        nodes["align"].params,
    )
    transcript = from_wire_form(placed["transcript"])
    assert isinstance(transcript, Transcript)
    assert [w.span is None for w in transcript.segments[0].children] == [False, True, True]
    text = as_declared(_spec("text.pii_spans"), {"text": transcript})["text"]
    found = _handle(
        pii_worker,
        pii_worker.load({"stub": True, "device": "cpu"}),
        {"text": wire_form(cast(Frozen, text))},
        {"profile": packaged_profile().model_dump(mode="json"), "family": None},
    )
    done = _handle(
        redact_worker,
        None,
        {"audio": wire, "spans": found["spans"], "transcript": placed["transcript"]},
        nodes["redact"].params,
    )
    masked = from_wire_form(done["masked"])
    assert isinstance(masked, Intervals)
    step = transcript.time_step_ns or 0
    whole = SECONDS * NS_PER_S
    assert any(a <= step and b >= whole - step for a, b in zip(masked.start_ns, masked.end_ns, strict=True)), list(
        zip(masked.start_ns, masked.end_ns, strict=True)
    )


@pytest.mark.logic
def test_a_name_in_speech_the_asr_gave_no_duration_is_masked_over_the_gap_it_lies_in() -> None:
    """Whisper timed two segments `(10, 10)`; their speech lies between the segments around them, and is masked there.

    The mask lies in that gap, widened by the transcript's time step. The sound after the last segment is masked too.
    """
    nodes = _nodes()
    seconds = 30
    audio = Audio.from_array(
        numpy.random.default_rng(0).uniform(-0.3, 0.3, (1, seconds * 16_000)).astype(numpy.float32), 16_000.0
    )
    wire = wire_form(audio, READER)
    clock = audio.anchor.clock_id
    chunks: list[dict[str, Any]] = [
        {"text": "hello there", "timestamp": (0.0, 2.0)},
        {"text": "my number is 4721", "timestamp": (10.0, 10.0)},
        {"text": "and again", "timestamp": (10.0, 10.0)},
        {"text": "goodbye now", "timestamp": (20.0, 22.0)},
    ]
    output = {"text": " ".join(c["text"] for c in chunks), "chunks": chunks}
    heard = asr_worker.transcript(output, "segment", clock, seconds * NS_PER_S, time_step_ns=20_000_000)
    placed = _handle(
        aligner_worker,
        aligner_worker.load({"stub": True, "device": "cpu"}),
        {"audio": wire, "transcript": wire_form(heard)},
        nodes["align"].params,
    )
    transcript = from_wire_form(placed["transcript"])
    assert isinstance(transcript, Transcript)
    text = as_declared(_spec("text.pii_spans"), {"text": transcript})["text"]
    found = _handle(
        pii_worker,
        pii_worker.load({"stub": True, "device": "cpu"}),
        {"text": wire_form(cast(Frozen, text))},
        {"profile": packaged_profile().model_dump(mode="json"), "family": None},
    )
    done = _handle(
        redact_worker,
        None,
        {"audio": wire, "spans": found["spans"], "transcript": placed["transcript"]},
        nodes["redact"].params,
    )
    masked = from_wire_form(done["masked"])
    assert isinstance(masked, Intervals)
    step = transcript.time_step_ns or 0
    rows = list(zip(masked.start_ns, masked.end_ns, masked.label, strict=True))
    last = rows[-1]
    assert 22 * NS_PER_S - step <= last[0] and last[1:] == (seconds * NS_PER_S, "UNRECOGNIZED_SPEECH")
    assert len(rows) > 1 and all(2 * NS_PER_S - step <= a and b <= 20 * NS_PER_S + step for a, b, _ in rows[:-1])


class _NameFirst:
    """An aligner whose words are placed in the window it is given: `4721` first, 0.5 s to 2.5 s into it."""

    step_ns = 20_000_000

    def align(self, samples: numpy.ndarray, text: str, language: str) -> list[tuple[str, float, float, bool]]:  # noqa: ARG002
        words = text.split()
        if words[0] == "4721":
            return [
                ("4721", 0.5, 2.5, True),
                *[(w, 2.5 + 0.2 * i, 2.7 + 0.2 * i, True) for i, w in enumerate(words[1:])],
            ]
        return [(w, 0.5 + 0.5 * i, 1.0 + 0.5 * i, True) for i, w in enumerate(words)]


@pytest.mark.logic
def test_a_name_timed_inside_the_chunk_before_it_is_masked_where_it_was_timed() -> None:
    """The name's chunk is stamped `(1, 3)` after `(0, 10)`: backwards. It is masked at 1 to 3 s."""
    nodes = _nodes()
    seconds = 30
    audio = Audio.from_array(
        numpy.random.default_rng(1).uniform(-0.3, 0.3, (1, seconds * 16_000)).astype(numpy.float32), 16_000.0
    )
    wire = wire_form(audio, READER)
    chunks: list[dict[str, Any]] = [
        {"text": "hello there", "timestamp": (0.0, 10.0)},
        {"text": "4721 is my number", "timestamp": (1.0, 3.0)},
        {"text": "goodbye now", "timestamp": (20.0, 22.0)},
    ]
    output = {"text": " ".join(c["text"] for c in chunks), "chunks": chunks}
    heard = asr_worker.transcript(output, "segment", audio.anchor.clock_id, seconds * NS_PER_S, time_step_ns=20_000_000)
    placed = _handle(
        aligner_worker,
        State(_NameFirst()),
        {"audio": wire, "transcript": wire_form(heard)},
        nodes["align"].params,
    )
    transcript = from_wire_form(placed["transcript"])
    assert isinstance(transcript, Transcript)
    text = as_declared(_spec("text.pii_spans"), {"text": transcript})["text"]
    found = _handle(
        pii_worker,
        pii_worker.load({"stub": True, "device": "cpu"}),
        {"text": wire_form(cast(Frozen, text))},
        {"profile": packaged_profile().model_dump(mode="json"), "family": None},
    )
    done = _handle(
        redact_worker,
        None,
        {"audio": wire, "spans": found["spans"], "transcript": placed["transcript"]},
        nodes["redact"].params,
    )
    masked = from_wire_form(done["masked"])
    assert isinstance(masked, Intervals)
    assert any(a <= 1 * NS_PER_S and 3 * NS_PER_S <= b for a, b in zip(masked.start_ns, masked.end_ns, strict=True)), (
        list(zip(masked.start_ns, masked.end_ns, strict=True))
    )


@pytest.mark.logic
def test_a_video_with_no_audio_stream_gives_absent_outputs() -> None:
    """Demux gives `Absent` (`no-audio`); every node its audio reaches passes it on, so each output is that absence.

    No node of the pipeline accepts an absent audio, so nothing is transcribed, searched or redacted, and no silence
    is made up for it.
    """
    config = _config()
    graph = speech_pii.build(config).graph()
    video = synth_video(scratch_directory() / "silent-pii-30.avi", frames=30)
    audio = demuxed_silent(video, _nodes(config)["demux"].params)["audio"]
    assert audio["format"].startswith("absent@") and audio["cause"] == "no-audio"
    modes = reached(graph)
    assert modes and set(modes.values()) == {"propagate"}
    fed = {source.partition(".")[0] for source in graph.outputs.values()}
    assert fed <= {target.partition(".")[0] for target in modes}


def _canned() -> dict[str, dict[str, Any]]:
    """Return what the canned worker declares per task: each model step as its real backend does."""
    canned: dict[str, dict[str, Any]] = {n.task: {} for n in _nodes().values()}
    for task, name in MODEL_STEPS.items():
        [real] = [b for b in REGISTRY.backends(task) if b.name == name]
        kept = {k: getattr(real, k) for k in ("name", "stack", "models", "recorded_precision", "params")}
        canned[task] = {**kept, "precision": {"cpu": "bfloat16"}}
    return canned


@pytest.mark.logic
@pytest.mark.parametrize("changed", [{}, {"pad_s": 1.0, "expand_to_neighbors": False}], ids=["defaults", "changed"])
def test_a_recording_without_speech_gives_an_empty_transcript_no_spans_and_the_sound_as_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, changed: dict[str, Any]
) -> None:
    """The recognizer and the diarizer hear nothing: nothing is found or masked; an event and the result say so.

    The lineage has the settings, the session's among them.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    with sl.use(config=sl.RunConfig(settings={"pipelines": {speech_pii.NAME: changed}})):
        built, ports = speech_pii.build(), ("audio", "masked", "spans", "transcript")
    with silent_recording(built, ports, tmp_path, canned_silent_fixture.__name__, _canned()) as (pipeline, records):
        results = sl.run(pipeline, records)
        assert results.run is not None and not results.failures, results.failures
        [note] = [e.unplaced for e in results.run.events() if e.kind == "unplaced"]
        made = results.lineage("audio", "a").nodes[0]
    assert isinstance(made, EntryNode) and made.call.task == "audio.mask_spans"
    [masked_by] = [
        n for n in results.lineage("audio", "a").nodes if isinstance(n, EntryNode) and n.call.task == "audio.redact"
    ]
    given = {name: masked_by.call.params[name] for name in ("pad_s", "expand_to_neighbors", "fill")}
    assert given == {"pad_s": 0.3, "expand_to_neighbors": True, "fill": "silence", **changed}
    assert note is not None and note.message == "no word to place: the transcript has no words"
    assert repr(results).splitlines()[1].startswith("silenced: 0.0 s in 0 of 1 recording. ")
    [left] = [r.getMessage() for r in caplog.records if "nothing was silenced" in r.getMessage()]
    assert "in 1 recording: a." in left and "comes back as it was" in left
    found: dict[str, Any] = {port: _output(results, port) for port in ports}
    assert found["transcript"].segments == () and not len(found["spans"].start) and not len(found["masked"].start_ns)
    size = (tmp_path / "recording.avi").stat().st_size
    held = pcm.held(canned_cut_off_fixture.tone(size)[None])
    assert numpy.array_equal(numpy.asarray(series.samples_of(found["audio"])), held.samples)


@pytest.mark.logic
def test_a_transcript_that_was_cut_off_is_not_masked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of two videos, the one whose transcript lost its end fails at the recognizer and gives no audio."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    videos = {name: synth_video(tmp_path / f"{name}.avi", frames=n) for name, n in (("whole", 50), ("cut", 100))}
    records = sl.Dataset.from_records([{"id": k, "inputs": {"video": str(v.source)}} for k, v in videos.items()])
    built = speech_pii.build(_config())
    with silent_recording(built, ("audio",), tmp_path, canned_cut_off_fixture.__name__, _canned()) as (pipeline, _):
        results = sl.run(pipeline, records)
        assert results.run is not None
        ended = {(e.node, e.kind) for e in results.run.events() if e.kind in ("failed", "blocked")}
    [(record, fault)] = results.failures
    assert isinstance(record, Record) and record.id == "cut" and fault.fault == "content"
    assert fault.message.startswith("the transcript was cut off at 444 tokens, the most the model allows")
    steps = {f"speech_pii/{step}" for step in ("align", "pii", "redact", "unwritten", "mask")}
    assert ended == {("speech_pii/asr", "failed"), *((step, "blocked") for step in steps)}
    audio = results.outputs("audio")
    assert isinstance(audio["whole"], Audio) and audio["cut"] == fault


@pytest.mark.logic
def test_words_where_nobody_was_heard_to_speak_are_warned_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Both lists are empty, and the run says that speech without words was not looked for."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    built, ports = speech_pii.build(_config()), ("gaps", "overlaps")
    with silent_recording(built, ports, tmp_path, canned_unheard_fixture.__name__, _canned()) as (made, records):
        results = sl.run(made, records)
    assert not results.failures, results.failures
    found = [_output(results, port) for port in ports]
    assert [len(rows.start_ns) for rows in found if isinstance(rows, Intervals)] == [0, 0]
    [said] = [r.getMessage() for r in caplog.records if "heard nobody speak" in r.getMessage()]
    assert "in 1 recording: a." in said and len(repr(results).splitlines()) == 1


@pytest.mark.logic
@pytest.mark.parametrize("nested", [False, True], ids=["alone", "in-another"])
def test_who_may_not_have_the_diarizer_is_told_how_to_run_without_it(tmp_path: Path, nested: bool) -> None:
    """The plan holds what a refused run says: the setting, and what is then not masked; with `none`, nothing."""
    video = synth_video(tmp_path / "a.avi", frames=25)
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])

    def said(**changed: Any) -> dict[str, str]:  # noqa: ANN401 - settings of the pipeline
        built = speech_pii.build(_config(**changed))
        if nested:
            outer = Pipeline("outer")
            outer.output(audio=outer.add(built, video=outer.input("video", "Video")).out.audio)
            built = outer
        return dict(sl.plan(built, records, store=tmp_path / "store", hardware=GPU_HOST).without)

    [(node, text)] = said().items()
    assert node == ("speech_pii/turns" if nested else "turns")
    assert '"mask_unwritten": "none"' in text and "not masked" in text
    assert "`diarize_model`" in text and speech_pii.packaged_settings()["diarize_model"] in text
    assert said(mask_unwritten="none") == {}


def _output(results: ResultSet, port: str) -> Any:  # noqa: ANN401 - the value of the port
    """Return output `port` of record `a`."""
    return results.outputs(port)["a"]


def _covered(rows: Intervals) -> int:
    """Return how many ns are in a row, each counted once."""
    points = numpy.unique(numpy.concatenate((rows.start_ns, rows.end_ns)))
    inside = [((rows.start_ns <= a) & (rows.end_ns > a)).any() for a in points[:-1]]
    return int(numpy.diff(points)[inside].sum())


@pytest.mark.logic
def test_speech_whose_times_cannot_be_right_is_masked_whole_and_warned_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """All the text stands in the last 0.1 s: the speech before it was in no segment, so nothing of it stays."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
    video = synth_video(tmp_path / "late.avi", frames=150)
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])
    built = speech_pii.build(_config())
    with silent_recording(built, ("audio", "masked"), tmp_path, canned_late_fixture.__name__, _canned()) as (made, _):
        results = sl.run(made, records)
    [said] = [r.getMessage() for r in caplog.records if "cannot be right" in r.getMessage()]
    assert "in 1 recording: a." in said and "doubtful_times(results)" in said
    assert "mask_doubtful_times" not in said
    crowded, unheard = doubtful.doubtful_times(results)
    assert (crowded.record, crowded.kind, unheard.kind) == ("a", "crowded_segments", "speech_outside_segments")
    assert crowded.step == unheard.step == "speech_pii/asr" and unheard.start_ns == 0
    assert unheard.end_ns == crowded.start_ns and crowded.end_ns > crowded.start_ns
    masked = _output(results, "masked")
    assert isinstance(masked, Intervals)
    assert masked.start_ns[0] == 0 and "UNRECOGNIZED_SPEECH" in str(masked.label[0])
    seconds = _covered(masked) / NS_PER_S
    assert repr(results).splitlines()[1] == (
        f"silenced: {seconds:.1f} s in 1 of 1 recording. Part of the speech that was not written, and words that were "
        "missed, can still be audible: listen before sharing."
    )
    assert not [r for r in caplog.records if "nothing was silenced" in r.getMessage()]
    silent = numpy.asarray(series.samples_of(_output(results, "audio")))
    first = round(masked.end_ns[0] * canned_cut_off_fixture.RATE / NS_PER_S)
    assert first > 5 * canned_cut_off_fixture.RATE and not silent[:, :first].any()

    assert results.run is not None
    [heard] = [e.entry for e in results.run.events() if e.node == "speech_pii/asr" and e.entry is not None]
    caplog.clear()
    called = SimpleNamespace(store=Path(results.run.store().path), entry=heard)
    doubtful_times.warn_of_call("audio.align", cast(Any, called))
    assert not caplog.records
    doubtful_times.warn_of_call("audio.speech_to_text", cast(Any, called))
    [alone] = [r.getMessage() for r in caplog.records]
    assert "in this recording" in alone and "set `mask_doubtful_times` of audio.redact" in alone
    where = doubtful.doubtful_times(cast(Any, called))
    assert [(d.record, d.kind, d.start_ns) for d in where] == [(None, d.kind, d.start_ns) for d in (crowded, unheard)]


@pytest.mark.logic
def test_the_recordings_with_doubtful_times_are_named_the_first_few_and_how_many_more() -> None:
    """A record with two places is named once."""
    found = [doubtful.DoubtfulTime("asr", f"r{n // 2}", "crowded_segments", 0, 1) for n in range(14)]
    assert doubtful_times.recordings(found) == "7 recordings: r0, r1, r2, r3, r4, and 2 more"
    assert doubtful_times.recordings(found[:4]) == "2 recordings: r0, r1"


@pytest.mark.logic
@pytest.mark.parametrize("given", [{"accept_cut_off": True}, {"backend_params": {"transformers": {}}}])
def test_no_setting_lets_a_cut_off_transcript_through(given: dict[str, Any]) -> None:
    """The settings refuse it, and the recognizer runs with the defaults of its backend, which refuse the transcript."""
    with pytest.raises(PipelineError, match=next(iter(given))):
        speech_pii.build(_config(**given))
    assert not _nodes()["asr"].backend_params
    backends = {b.name: b.params() for b in REGISTRY.backends("audio.speech_to_text")}
    accepting = {name: p.accept_cut_off for name, p in backends.items() if hasattr(p, "accept_cut_off")}
    assert accepting == {"transformers": False, "crisperwhisper": False}
