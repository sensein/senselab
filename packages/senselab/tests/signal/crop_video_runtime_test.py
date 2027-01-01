"""`signal.crop` and `signal.windows` through the runtime: the placed backend decides what an input may be."""

import importlib
import json
from collections.abc import Mapping

import numpy
import pytest
from api_test import fake_stack  # noqa: F401 - the fixture of the fake stack
from senselab._api.call import ApiError
from senselab.multimodal.frames import StubFrames
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import clips, video_io
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import probe_request
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.files import clip_wire

import senselab as sl

NS = 1_000_000_000
STEP = NS // AVI_FPS


FRAME_BACKENDS = [
    ("video.sample_frames", "pyav"),
    ("video.frame_metrics", "pyav"),
    ("video.describe_scene", "transformers"),
    ("video.describe_scene", "vllm"),
    ("video.tiles", "opencv"),
    ("video.track_people", "transformers"),
]
"""The backends that read a clip as they read a whole video, each run on its stub model."""
AVI_LEVEL_STEP = 7
"""How much brighter each frame of `synth_video` is than the one before, as its `seed` adds to every frame."""


def _stamped(clip: Mapping[str, object]) -> dict[str, object]:
    """Return the wire form of `clip` stamped as its file is now."""
    video = from_wire_form(clip)
    assert isinstance(video, Video)
    return wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))


def _profile(*stacks: str) -> ExecutionProfile:
    preferences = {"signal.crop": list(stacks), "signal.windows": list(stacks)} if stacks else {}
    return ExecutionProfile.load("laptop", {"devices": ["cpu"], "stack_preferences": preferences})


def _spans(clock: str) -> Intervals:
    return Intervals(
        start_ns=numpy.array([0], dtype=numpy.int64),
        end_ns=numpy.array([3 * STEP], dtype=numpy.int64),
        label=numpy.arange(1),
        clock_id=clock,
        time_step_ns=STEP,
    )


def _video() -> Video:
    return synth_video(scratch_directory() / "runtime.avi", frames=10)


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_video_on_the_numpy_backend_is_an_unsupported_input_naming_pyav() -> None:
    """The series backend refuses a video with the typed refusal that names the backend to list, not a param error."""
    video = _video()
    with sl.use(execution=_profile()), pytest.raises(ApiError) as refused:
        sl.signal.crop(video, _spans(video.anchor.clock_id))
    assert "UnsupportedInput" in str(refused.value) and "pyav" in str(refused.value)
    assert "unknown param" not in str(refused.value)


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
@pytest.mark.parametrize("task", ["crop", "windows"])
def test_audio_on_the_pyav_backend_is_an_unsupported_input(task: str) -> None:
    """The video backend refuses audio with `UnsupportedInput` before reading anything, not a raw `KeyError`."""
    audio = Audio.from_array(numpy.zeros((1, 800), dtype=numpy.float32), 8000.0)
    with sl.use(execution=_profile("pyav")), pytest.raises(ApiError) as refused:
        if task == "crop":
            sl.signal.crop(audio, _spans(audio.anchor.clock_id))
        else:
            sl.signal.windows(audio, length_s=0.05)
    assert "UnsupportedInput" in str(refused.value) and "KeyError" not in str(refused.value)


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_clip_whose_root_is_not_recorded_for_its_span_is_refused_before_a_key_is_formed() -> None:
    """A recorded clip's root on other bytes, or another root on its span, is an input fault through the runtime."""
    video, other = _video(), synth_video(scratch_directory() / "runtime-other.avi", frames=12)
    span = (0, 3 * STEP)
    clips.record(video.stamp.content, span, "ab" * 32)
    clip = Video.model_validate(
        video.model_dump()
        | {"span": {"start_ns": span[0], "end_ns": span[1]}, "frames_root": "ab" * 32, "identity": None}
    )
    forged = (
        clip.model_copy(update={"source": other.source, "stamp": other.stamp}),
        Video.model_validate(clip.model_dump() | {"frames_root": "cd" * 32, "identity": None}),
    )
    with sl.use(execution=_profile("pyav")):
        for lying in forged:
            with pytest.raises(ApiError) as refused:
                sl.signal.windows(lying, length_s=0.05)
            assert "not recorded" in str(refused.value)


def _recorded_clip(video: Video) -> Video:
    span = (0, 3 * STEP)
    clips.record(video.stamp.content, span, "ef" * 32)
    return Video.model_validate(
        video.model_dump()
        | {"span": {"start_ns": span[0], "end_ns": span[1]}, "frames_root": "ef" * 32, "identity": None}
    )


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_clip_on_a_backend_that_does_not_read_clips_is_refused_before_any_worker() -> None:
    """`video.standardize` reads whole files: the plan refuses a clip, naming the composition."""
    clip = _recorded_clip(_video())
    preferences = {"video.standardize": ["ffmpeg"]}
    profile = ExecutionProfile.load("laptop", {"devices": ["cpu"], "stack_preferences": preferences})
    with sl.use(execution=profile), pytest.raises(UnsupportedInput) as refused:
        sl.video.standardize(clip, profile="archival")
    message = str(refused.value)
    assert "does not read clips" in message and "signal.crop" in message


@pytest.mark.contract
def test_only_the_backends_that_honour_a_span_declare_that_they_read_clips() -> None:
    """Only the backends listed read clips; others read whole files."""
    import senselab.multimodal.tasks.demux.pyav_backend  # noqa: F401, PLC0415 - declares the backend
    import senselab.video.tasks.active_speaker.lr_asd_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.body_pose.mediapipe_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.body_pose.movenet_backend
    import senselab.video.tasks.body_pose.rtmw_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.embeddings.transformers_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_boxes.mediapipe_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_boxes.metrika_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_boxes.retinaface_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_boxes.yunet_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_embeddings.sface_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.face_landmarks.mediapipe_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.facial_affect.emotieff_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.facial_affect.pyfeat_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.localize_events.glimmer_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.localize_events.vllm_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.standardize.ffmpeg_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.tiles.opencv_backend  # noqa: F401, PLC0415 - as above
    import senselab.video.tasks.track_people.transformers_backend  # noqa: F401, PLC0415 - as above

    declared = {(b.task, b.name): b.reads_clips for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)}
    assert {k for k, v in declared.items() if v} == {
        ("signal.windows", "pyav"),
        ("signal.crop", "pyav"),
        ("multimodal.demux", "pyav"),
        ("video.embeddings", "transformers"),
        ("video.localize_events", "vllm"),
        ("video.localize_events", "glimmer"),
        ("video.body_pose", "mediapipe"),
        ("video.body_pose", "movenet"),
        ("video.body_pose", "rtmw"),
        ("video.face_boxes", "mediapipe"),
        ("video.face_boxes", "metrika"),
        ("video.face_boxes", "retinaface"),
        ("video.face_boxes", "yunet"),
        ("video.face_embeddings", "sface"),
        ("video.face_landmarks", "mediapipe"),
        ("video.facial_affect", "emotieff"),
        ("video.facial_affect", "pyfeat"),
        ("video.active_speaker", "lr-asd"),
        *FRAME_BACKENDS,
    }


@pytest.mark.logic
@pytest.mark.parametrize(("task", "name"), FRAME_BACKENDS)
def test_a_backend_that_reads_clips_gives_a_clip_what_it_gives_its_frames_alone(task: str, name: str) -> None:
    """Frames 4 to 16 of a video, as a clip, and the same frames as a whole video have one output, times from its zero.

    A clip that carries the root of another span is refused.
    """
    [backend] = [b for b in REGISTRY.backends(task) if b.name == name]
    spec, worker = REGISTRY.spec(task), importlib.import_module(backend.worker)
    source = synth_video(scratch_directory() / "clipped.avi", frames=20)
    alone = synth_video(scratch_directory() / "clipped-alone.avi", frames=12, seed=4 * AVI_LEVEL_STEP)
    span = (4 * STEP, 16 * STEP)
    [(_, root), (_, other)] = StubFrames().roots(wire_form(source), [span, (0, 12 * STEP)])
    given = [wire_form(alone), *(_stamped(clip_wire(wire_form(source), span, str(r), None)) for r in (root, other))]
    [whole, clip, forged] = worker.handle(
        worker.load({"stub": True, "device": "cpu"}),
        [{"id": str(i), "inputs": {**dict.fromkeys(spec.inputs), "video": video}} for i, video in enumerate(given)],
        probe_request(spec, backend),
    )
    ports = [{port: from_wire_form(v) for port, v in found["outputs"].items()} for found in (whole, clip)]
    for port, expected in ports[0].items():
        found = ports[1][port]
        if not isinstance(expected, Intervals):
            assert found == expected
            continue
        assert isinstance(found, Intervals) and found.start_ns.tolist() == expected.start_ns.tolist()
        assert found.end_ns.tolist() == expected.end_ns.tolist() and found.label.tolist() == expected.label.tolist()
        assert found.values is not None and expected.values is not None
        numpy.testing.assert_array_equal(found.values, expected.values)
    assert isinstance(forged["error"], ContentFault) and "frames root" in str(forged["error"])


@pytest.mark.contract
@pytest.mark.usefixtures("fake_stack")
def test_a_clip_on_a_graph_edge_to_a_backend_that_does_not_read_clips_is_the_nodes_typed_fault() -> None:
    """A clip reaching `video.standardize` inside a graph fails that node with `UnsupportedInput`, before its worker."""
    clip = _recorded_clip(_video())
    pipeline = sl.Pipeline("standardized_clip")
    pipeline.add(sl.video.Standardize(profile="archival"), video=pipeline.map(pipeline.input("videos", "list[Video]")))
    records = sl.Dataset.from_records([{"id": "c", "inputs": {"videos": json.loads(json.dumps(wire_form(clip)))}}])
    profile = ExecutionProfile.load(
        "laptop", {"devices": ["cpu"], "stack_preferences": {"video.standardize": ["ffmpeg"]}}
    )
    with sl.use(execution=profile):
        results = sl.run(pipeline, records)
    [failure] = results.failures
    assert "UnsupportedInput" in str(failure) and "does not read clips" in str(failure)
