"""`video.embeddings` and its backend `transformers`: the declaration, the stub worker, the catalogue and contracts."""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.multimodal import frame_notes, frames
from senselab.video.tasks.embeddings import transformers as worker
from senselab.video.tasks.embeddings import transformers_backend  # noqa: F401 - declares the backend
from senselab.video.tasks.embeddings.api import EmbeddingsParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases, probe_request
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.files import clip_wire

logic = pytest.mark.logic

LOCK_RECORDS = packaged_lock_records("senselab")
TASK = "video.embeddings"
MEMBERS = Path(__file__).parents[1] / "consolidation" / "members.yaml"
DATA = Path(__file__).parent / "data"
MARK_1X = "5807154f8cb21f676d2a61e23038b3128a61e492"
NS = 1_000_000_000
STEP = NS // AVI_FPS
MS = 1_000_000
CLIP = worker.StubModel.frames_per_clip


def _video(name: str = "a", count: int = CLIP, seed: int = 0) -> Video:
    return synth_video(scratch_directory() / f"{name}-{count}-{seed}.avi", frames=count, seed=seed)


def _item(name: str, video: Video) -> dict[str, Any]:
    return {"id": name, "inputs": {"video": wire_form(video)}}


def _run(items: list[dict[str, Any]], fault: dict[str, Any] | None = None, **params: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    state = worker.load({"stub": True, "device": "cpu"})
    request = {**probe_request(REGISTRY.spec(TASK)), "fps": None, "frames_per_clip": None}
    faults = {FAULT_KEY: fault} if fault else {}
    return worker.handle(state, items, {**request, **params, **faults})


def _vector(result: dict[str, Any]) -> numpy.ndarray:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding)
    return out.vector


def _rgb(video: Video) -> numpy.ndarray:
    """The AVI's frames in RGB, read here and not by the worker: the stub reader's, channels reversed."""
    return numpy.stack(frames.StubFrames.read(Path(video.source).read_bytes())[1])[..., ::-1]


def _expected(pixels: numpy.ndarray) -> numpy.ndarray:
    return worker.StubModel().embed(numpy.ascontiguousarray(pixels))


def _clip(video: Video, first: int, stop: int) -> Video:
    """The clip of frames `[first, stop)` of `video`, bound as the host binds it: stamped over its source."""
    span = (first * STEP, stop * STEP)
    [(_, root)] = frames.StubFrames().roots(wire_form(video), [span])
    bound = from_wire_form(clip_wire(wire_form(video), span, str(root), None))
    assert isinstance(bound, Video)
    return bound.model_copy(update={"stamp": video_io.stamp(bound.source)})


@logic
def test_the_task_is_a_video_to_embedding_transform_with_the_declared_params() -> None:
    """`video.embeddings` takes a `Video`, gives an `Embedding`, and its geometry defaults are the model's."""
    spec = REGISTRY.spec(TASK)
    assert (spec.version, spec.kind, dict(spec.inputs), dict(spec.outputs)) == (
        "2",
        "transform",
        {"video": "Video"},
        {"embedding": "Embedding"},
    )
    params = EmbeddingsParams()
    assert (params.fps, params.frames_per_clip, params.layers, params.pool) == (None, None, "output", "mean")
    for bad in ({"frames_per_clip": 0}, {"layers": "all"}, {"pool": "max"}):
        with pytest.raises(ValueError, match="Input should|greater than"):
            EmbeddingsParams.model_validate(bad)


@logic
@pytest.mark.parametrize(
    ("given", "reduced"),
    [("20000/2002", "10000/1001"), ("10000/1001", "10000/1001"), (5, "5"), (5.0, "5"), ("5", "5"), ("10/2", "5"),
     (12.5, "25/2"), ("25/2", "25/2"), (" 30000/1001 ", "30000/1001"), (Fraction(60000, 2002), "30000/1001")],
)  # fmt: skip
def test_a_rate_is_the_reduced_fraction_it_names_so_its_spellings_are_one_key(given: object, reduced: str) -> None:
    """`"20000/2002"` and `"10000/1001"`, `5`, `5.0` and `"10/2"` are one param value, hence one key."""
    assert EmbeddingsParams.model_validate({"fps": given}).fps == reduced


@logic
@pytest.mark.parametrize("bad", [0, -1.0, "0", "-5", "abc", "1/0", float("nan"), float("inf"), True, "", [5]])
def test_a_rate_that_names_no_positive_ratio_is_refused(bad: object) -> None:
    """Zero, a negative, a non-number, a zero denominator, nan, infinity and a boolean are no rate."""
    with pytest.raises(ValueError, match="fps"):
        EmbeddingsParams.model_validate({"fps": bad})


@logic
def test_the_transformers_backend_is_declared_for_the_default_model_in_its_own_env() -> None:
    """The backend runs the catalogue's V-JEPA 2 models in the isolated `video-transformers` env on cuda or cpu."""
    spec = next(b for b in REGISTRY.backends(TASK) if b.name == "transformers")
    assert (spec.env.kind, spec.env.name, spec.devices, spec.batch_invariant) == (
        "isolated",
        "video-transformers",
        ("cuda", "cpu"),
        True,
    )
    assert dict(spec.supports) == {"layers": ("output",), "pool": ("mean",)}
    assert spec.models == (worker.VJEPA2_VITL, worker.VJEPA2_VITG)
    assert CATALOGUE.default(TASK).id == worker.VJEPA2_VITL == "facebook/vjepa2-vitl-fpc64-256"
    assert spec.reads_clips


@logic
def test_the_default_model_is_pinned_by_commit_and_licensed() -> None:
    """Each V-JEPA 2 entry is a 40-hex commit with a license record read from its card."""
    for model, expression in ((worker.VJEPA2_VITL, "MIT"), (worker.VJEPA2_VITG, "Apache-2.0")):
        entry = CATALOGUE.entry(model)
        assert len(entry.revision) == 40 and set(entry.revision) <= set("0123456789abcdef")
        assert entry.tasks == (TASK,) and entry.backends == ("transformers",)
        assert (
            entry.license.expression == expression and entry.license.commercial_use == "yes" and not entry.license.gated
        )
    assert CATALOGUE.entry(worker.VJEPA2_VITL).default_for == (TASK,)


@logic
def test_the_processor_config_carries_no_clip_geometry_so_the_catalogue_holds_none() -> None:
    """A model's frame count and rate are in no processor config, so no `input` target is carried for them."""
    config = json.loads((DATA / "vjepa2_vitg_fpc64_256_video_preprocessor_config.json").read_text())
    assert not {"fps", "frames_per_clip", "num_frames"} & set(config)
    for model in (worker.VJEPA2_VITL, worker.VJEPA2_VITG):
        assert CATALOGUE.entry(model).input is None


@logic
def test_one_vector_per_item() -> None:
    """Each item is one clip and gives one finite 1-D vector, of its own frames: equal frames, equal vectors."""
    items = [_item("a", _video("a", seed=0)), _item("b", _video("b", seed=3)), _item("c", _video("c2", seed=0))]
    vectors = [_vector(r) for r in _run(items)]
    assert all(v.ndim == 1 and v.dtype == numpy.float32 and numpy.isfinite(v).all() for v in vectors)
    assert not numpy.array_equal(vectors[0], vectors[1]) and numpy.array_equal(vectors[0], vectors[2])


@logic
def test_the_space_is_the_resolved_model_identity() -> None:
    """The stub names its space; a pinned model's space is `id@commit` (see the model tests)."""
    [result] = _run([_item("a", _video())])
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding) and out.space == "stub:transformers"


@logic
def test_an_item_with_fewer_frames_than_a_clip_is_absent_too_short() -> None:
    """Fewer frames than the clip, counted after resampling, is an `Absent` that is a result of the content."""
    short = {"format": "absent@1.0", "cause_class": "content", "cause": "too-short", "source": None}
    [few, exact] = _run([_item("a", _video("few", count=CLIP - 1)), _item("b", _video("exact", count=CLIP))])
    assert few["outputs"]["embedding"] == short and _vector(exact).ndim == 1
    [fewer] = _run([_item("a", _video("long", count=2 * CLIP - 2))], fps=AVI_FPS / 2)
    assert fewer["outputs"]["embedding"] == short
    absent = from_wire_form(fewer["outputs"]["embedding"])
    assert isinstance(absent, Absent) and absent.cause == "too-short"


@logic
def test_an_item_within_one_frame_of_a_clip_is_embedded_from_its_first_clip() -> None:
    """One frame more than the clip is within a frame step of it: the clip is the item's first frames."""
    video = _video("over", count=CLIP + 1)
    [result] = _run([_item("a", video)])
    assert numpy.array_equal(_vector(result), _expected(_rgb(video)[:CLIP]))


@logic
def test_an_item_longer_than_a_clip_is_refused_naming_the_composition() -> None:
    """Two frames more than the clip is not one clip: it is refused, not truncated, and the message says what to do."""
    [result] = _run([_item("a", _video("long", count=CLIP + 2))])
    error = result["error"]
    assert isinstance(error, UnsupportedInput)
    assert all(word in str(error) for word in ("signal.windows", "signal.crop", "video.embeddings"))
    [again] = _run([_item("a", _video("long2", count=3 * CLIP))])
    assert isinstance(again["error"], UnsupportedInput)


@logic
def test_the_one_frame_allowance_is_at_the_sampling_rate() -> None:
    """After resampling to `fps`, one sampled frame more than the clip is allowed and two are not."""
    [fits] = _run([_item("a", _video("rs", count=2 * CLIP + 2))], fps=AVI_FPS / 2)
    assert _vector(fits).ndim == 1
    [over] = _run([_item("a", _video("rs2", count=2 * CLIP + 4))], fps=AVI_FPS / 2)
    assert isinstance(over["error"], UnsupportedInput)


@logic
def test_a_rate_that_does_not_divide_the_source_rate_takes_the_first_frame_at_or_after_each_instant() -> None:
    """7.5 fps of 25 is frames 0, 4, 7 and 10: at 0, 160, 280 and 400 ms for 0, 133, 267 and 400 ms."""
    video = _video("nd", count=15)
    [result] = _run([_item("a", video)], fps=7.5)
    assert numpy.array_equal(_vector(result), _expected(_rgb(video)[[0, 4, 7, 10]]))


@logic
def test_a_rate_that_divides_the_source_rate_takes_the_frames_it_lands_on() -> None:
    """25 fps resampled to 5 fps lands on every fifth frame: the clip is those frames."""
    video = _video("div", count=5 * CLIP)
    [result] = _run([_item("a", video)], fps=5.0)
    assert numpy.array_equal(_vector(result), _expected(_rgb(video)[::5][:CLIP]))


@logic
def test_frames_per_clip_is_the_call_s_else_the_models() -> None:
    """`frames_per_clip` names the clip's length; left out it is the model's own."""
    video = _video("five", count=CLIP + 1)
    [by_model] = _run([_item("a", video)])
    [by_call] = _run([_item("a", video)], frames_per_clip=CLIP + 1)
    assert numpy.array_equal(_vector(by_model), _expected(_rgb(video)[:CLIP]))
    assert numpy.array_equal(_vector(by_call), _expected(_rgb(video)[: CLIP + 1]))


@logic
def test_an_uneven_clip_is_embedded_by_its_frames_times_and_one_with_too_few_is_absent() -> None:
    """A clip's frames are those at its instants; a gap leaves instants without a frame, and no frame stands in."""
    engine = _GridClips(Fraction(25), 0, 1)
    engine.line = frames.timeline_of([t * 1_000_000 for t in (0, 40, 130, 220, 380, 430, 610, 800)], None)
    [note] = _on_clip(engine, 5, 4)["notes"]
    assert engine.asked == [0, 3, 5, 6] and note["counts"] == _counts(0, 810 * MS)
    assert note["spans_ns"] == {frame_notes.COVERED_NS: [[0, 810 * MS]]}
    engine.line = frames.timeline_of([t * 1_000_000 for t in (0, 40, 130, 220, 640, 800)], None)
    short = _on_clip(engine, 5, 4)
    assert short["outputs"]["embedding"]["cause"] == "too-short"
    assert short["notes"][0]["counts"][frame_notes.HELD_FRAMES] == 1
    assert short["notes"][0]["spans_ns"][frame_notes.HELD_FRAMES] == [[400 * MS, 600 * MS]]


@logic
def test_a_rate_above_the_frames_own_covers_more_time_than_asked_for() -> None:
    """64 frames of 25 a second at 50 are every frame, over 2.56 s and not 1.28 s: each second instant has none."""
    [note] = _on_clip(_GridClips(Fraction(25), 0, 64), 50, 64)["notes"]
    assert note["counts"] == _counts(64, 2560 * MS)


@logic
def test_without_a_rate_the_time_of_the_frames_embedded_is_recorded() -> None:
    """Every frame is taken, so no instant is without one; the frame after the clip is not in its time."""
    [note] = _run([_item("a", _video("own", CLIP + 1))], fps=None)[0]["notes"]
    assert note["counts"] == _counts(0, CLIP * NS // AVI_FPS)


@logic
def test_a_clip_is_embedded_from_its_span_as_its_frames_read_directly() -> None:
    """A clip of a longer video gives the vector of the same frames of the source, read directly."""
    source = _video("long", count=20)
    clip = _clip(source, 7, 7 + CLIP)
    [result] = _run([_item("a", clip)])
    assert numpy.array_equal(_vector(result), _expected(_rgb(source)[7 : 7 + CLIP]))
    [first] = _run([_item("a", _clip(source, 0, CLIP))])
    assert not numpy.array_equal(_vector(result), _vector(first))


@logic
def test_a_clip_whose_frames_are_not_the_root_it_carries_is_refused() -> None:
    """A clip that states the root of other frames than its span holds is a content fault, never an embedding."""
    source = _video("long", count=20)
    clip = _clip(source, 7, 7 + CLIP)
    other = _clip(source, 8, 8 + CLIP)
    forged = wire_form(other) | {"span": wire_form(clip)["span"]}
    [result] = _run([{"id": "a", "inputs": {"video": forged}}])
    assert isinstance(result["error"], ContentFault) and "frames root" in str(result["error"])


@logic
def test_a_fault_in_one_item_leaves_the_others_as_they_were() -> None:
    """An injected content fault for one item is that item's typed fault; the others are the same as without it."""
    items = [_item(i, _video(i, seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, fault={"fail_items": ["b"]})
    assert isinstance(faulted[1]["error"], ContentFault)
    for kept in (0, 2):
        assert numpy.array_equal(_vector(faulted[kept]), _vector(clean[kept]))


@logic
def test_items_are_embedded_alone_so_a_batch_equals_each_item_by_itself() -> None:
    """Each item of a request is embedded as it would be alone, whatever its batch-mates are."""
    items = [_item(i, _video(i, count=CLIP + n % 2, seed=n)) for n, i in enumerate("abcd")]
    batched = [_vector(r) for r in _run(items)]
    alone = [_vector(_run([item])[0]) for item in items]
    assert all(numpy.array_equal(a, b) for a, b in zip(batched, alone, strict=True))


@logic
def test_a_backend_param_is_refused() -> None:
    """The backend takes no param of its own."""
    with pytest.raises(ValueError, match="backend params"):
        _run([_item("a", _video())], backend_params={"x": 1})


@logic
def test_defaults_declared_per_member() -> None:
    """The 1.x member is this task at the mean pool; its one default, the device, is the stack's choice here."""
    [member] = [
        m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == "extract_ssl_embeddings_from_video"
    ]
    assert (member.task, member.backend, member.status, member.owner) == (TASK, "transformers", "ported", "29f")
    assert member.mark == MARK_1X and member.replaces.endswith(":extract_ssl_embeddings_from_video")
    assert EmbeddingsParams.model_validate(member.params).pool == "mean" and member.former_defaults == {
        "device": "None"
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith("video.embeddings")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()


class _GridClips:
    """An engine whose clip is a span of a constant-rate source, timed on the 1 ms grid like `clip_timeline`.

    It records the positions asked of `pixels`.
    """

    def __init__(
        self, rate: Fraction, first: int, count: int, *, declared: bool = True, stated: Fraction | None = None
    ) -> None:
        source = [round(i * NS / rate) for i in range(first, first + count)]
        self.span = (source[0], source[-1] + round(NS / rate))
        self.line = frames.clip_timeline(source, self.span, rate=(stated or rate) if declared else None)
        self.asked: list[int] = []

    def timeline(self, video: Any) -> frames.Timeline:  # noqa: ANN401, ARG002 - the engine's interface
        return self.line

    def pixels(self, video: Any, indices: numpy.ndarray) -> numpy.ndarray:  # noqa: ANN401, ARG002
        self.asked = indices.tolist()
        return numpy.zeros((len(indices), 2, 2, 3), dtype=numpy.uint8)


def _counts(held: int, covered_ns: int) -> dict[str, int]:
    return {
        frame_notes.HELD_FRAMES: held,
        frame_notes.LATE_FRAMES: 0,
        frame_notes.PASSED_OVER: 0,
        frame_notes.COVERED_NS: covered_ns,
    }


def _on_clip(engine: _GridClips, fps: Fraction | float | str, per_clip: int) -> dict[str, Any]:
    state = worker.State(worker.StubModel(), engine, "stub")  # type: ignore[arg-type]
    request = {**probe_request(REGISTRY.spec(TASK)), "fps": fps, "frames_per_clip": per_clip}
    [result] = worker.handle(state, [{"id": "a", "inputs": {"video": {}}}], request)
    return result


def _one_x_indices(n_frames: int, source_fps: float, fps: float) -> list[int]:
    """The frames 1.x takes to resample a video from `source_fps` to `fps`, as `_resample_indices` of #646."""
    n_out = int(n_frames / source_fps * fps)
    indices: list[int] = (
        numpy.minimum(numpy.floor(numpy.arange(n_out) * source_fps / fps), n_frames - 1).astype(int).tolist()
    )
    return indices


NTSC, FILM = Fraction(30000, 1001), Fraction(24000, 1001)


@logic
@pytest.mark.parametrize("rate", [Fraction(24), Fraction(30), NTSC, Fraction(60)])
@pytest.mark.parametrize("first", [0, 7, 100, 1003])
def test_a_clip_of_a_rounded_rate_is_embedded_at_its_own_rate(rate: Fraction, first: int) -> None:
    """Frames and length rounded to the grid neither push instants off them nor make a whole clip `too-short`."""
    engine = _GridClips(rate, first, CLIP)
    result = _on_clip(engine, rate, CLIP)
    assert "outputs" in result, result.get("error")
    assert result["outputs"]["embedding"]["format"] == "embedding@1.0" and engine.asked == list(range(CLIP))


def _at_or_after(rate: Fraction, fps: Fraction, count: int) -> list[int]:
    """The first frame of `rate`, up to 0.1 ms early, for each of `count` instants of `fps`."""
    return [math.ceil((k / fps - Fraction(1, 10_000)) * rate) if k else 0 for k in range(count)]


@logic
@pytest.mark.parametrize("per_clip", [4, 8, 16, 64])
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize(("rate", "fps"), [(NTSC, 10.0), (NTSC, 15.0), (NTSC, 9.99), (FILM, 8.0), (FILM, 12.0)])
def test_a_rate_that_nearly_divides_a_fractional_rate_takes_the_frames_at_its_own_instants(
    rate: Fraction, fps: float, per_clip: int, declared: bool
) -> None:
    """10 fps on 30000/1001 is 10 fps, not 10000/1001, whether the stream states its rate or not."""
    engine = _GridClips(rate, 0, math.ceil(per_clip * rate / Fraction(fps)), declared=declared)
    assert "outputs" in _on_clip(engine, fps, per_clip)
    assert engine.asked == _at_or_after(rate, Fraction(fps), per_clip)


@logic
def test_an_undeclared_rate_takes_every_third_frame_at_its_exact_third() -> None:
    """The frame times give 10000/1001 of 30000/1001 whether they are enough to tell the rate from 30 fps or not."""
    for per_clip in (64, 4):
        engine = _GridClips(NTSC, 0, per_clip * 3, declared=False)
        assert "outputs" in _on_clip(engine, "10000/1001", per_clip), per_clip
        assert engine.asked == [3 * k for k in range(per_clip)]


@logic
@pytest.mark.parametrize("count", [7, 37])
def test_an_exact_third_of_ntsc_takes_the_frames_1x_takes_on_a_declared_stream(count: int) -> None:
    """`"10000/1001"` on a declared 30000/1001 stream is every third frame, 1.x's, at short lengths too."""
    per_clip = count // 3
    engine = _GridClips(NTSC, 0, count)
    assert "outputs" in _on_clip(engine, "10000/1001", per_clip)
    assert (
        engine.asked == _one_x_indices(count, float(NTSC), 10000 / 1001)[:per_clip] == [3 * k for k in range(per_clip)]
    )


@logic
@pytest.mark.parametrize("first", [0, 120, 1002])
def test_the_exact_divisor_takes_every_third_frame_as_1x_does(first: int) -> None:
    """10000/1001 on 30000/1001 is every third frame; a clip from frame 120 or 1002 takes 1.x's frames."""
    per_clip, whole = 8, 1002 + 3 * 8 + 3
    fps = Fraction(10000, 1001)
    engine = _GridClips(NTSC, first, per_clip * 3)
    assert "outputs" in _on_clip(engine, fps, per_clip)
    theirs = _one_x_indices(whole, float(NTSC), float(fps))
    assert [first + i for i in engine.asked] == theirs[first // 3 : first // 3 + per_clip]
    assert engine.asked == [3 * k for k in range(per_clip)]


NTSC_60 = Fraction(60000, 1001)


@logic
@pytest.mark.parametrize("count", [7, 37, 120])
@pytest.mark.parametrize(("fps", "step"), [("20000/1001", 3), ("10000/1001", 6), ("15000/1001", 4), ("60000/1001", 1)])
def test_a_stated_rate_that_is_no_standard_rate_gives_way_to_the_one_standard_rate_the_times_confirm(
    count: int, fps: str, step: int
) -> None:
    """A container that states 19001/317 for 60000/1001 frames is read as 60000/1001, and the divisors take frames."""
    per_clip = count // step
    engine = _GridClips(NTSC_60, 0, count, stated=Fraction(19001, 317))
    assert "outputs" in _on_clip(engine, fps, per_clip), fps
    assert engine.asked == [step * k for k in range(per_clip)]


@logic
def test_a_stated_rate_no_standard_rate_confirms_is_kept() -> None:
    """A stated 2000/67 on frames at 2000/67 is no standard rate, and no standard rate reproduces the times."""
    engine = _GridClips(Fraction(2000, 67), 0, 240, stated=Fraction(2000, 67))
    assert "outputs" in _on_clip(engine, "1000/67", 120) and engine.asked == [2 * k for k in range(120)]


@logic
@pytest.mark.parametrize("bad", ["1e999999999", "9" * 40, "1/" + "9" * 40, "0x10", "1_0", "5 5", "5" + " " * 80, "١٠"])
def test_a_rate_string_is_bounded_before_it_is_parsed(bad: str) -> None:
    """An exponent, a long digit run or a non-decimal spelling is refused, not parsed into a huge number."""
    with pytest.raises(ValueError, match="fps"):
        EmbeddingsParams.model_validate({"fps": bad})


@logic
def test_a_numpy_scalar_is_a_rate_as_a_python_one_is() -> None:
    """`np.int64(5)`, `np.float64(12.5)` and `np.float32(0.5)` are the rates `5`, `25/2` and `1/2`."""
    numpy = pytest.importorskip("numpy")
    got = [
        EmbeddingsParams.model_validate({"fps": v}).fps
        for v in (numpy.int64(5), numpy.float64(12.5), numpy.float32(0.5))
    ]
    assert got == ["5", "25/2", "1/2"]
    with pytest.raises(ValueError, match="fps"):
        EmbeddingsParams.model_validate({"fps": numpy.bool_(True)})
