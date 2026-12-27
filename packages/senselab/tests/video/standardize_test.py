"""`video.standardize` and its backends `libx264` and `nvenc`: the declaration, the stub worker and the contracts."""

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError
from senselab.video.tasks.standardize import ffmpeg as worker
from senselab.video.tasks.standardize import ffmpeg_backend  # noqa: F401 - declares the backends
from senselab.video.tasks.standardize.api import StandardizeParams
from senselab.video.tasks.standardize.settings import StandardizeSettings, packaged_settings
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.schemas import json_schema
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.licenses import LicensePolicy, LicenseRefused, packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases, probe_request
from senselab_core.testing.synth_video import contract_outputs, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault
from senselab_worker.files import OUTPUT_DIR_KEY, video_wire

logic = pytest.mark.logic

LOCK_RECORDS = packaged_lock_records("senselab")
TASK = "video.standardize"
MEMBERS = Path(__file__).parents[1] / "consolidation" / "members.yaml"


def _backend(name: str) -> Any:  # noqa: ANN401 - a BackendSpec
    return next(b for b in REGISTRY.backends(TASK) if b.name == name)


def _video(name: str = "a", frames: int = 5) -> Video:
    return synth_video(scratch_directory() / f"{name}-{frames}.avi", frames=frames)


def _run(
    items: list[dict[str, Any]],
    device: str = "cpu",
    fault: dict[str, Any] | None = None,
    **params: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = worker.load({"stub": True, "device": device})
    request = {**probe_request(REGISTRY.spec(TASK)), "backend_params": {"settings": packaged_settings().model_dump()}}
    faults = {FAULT_KEY: fault} if fault else {}
    results: list[dict[str, Any]] = worker.handle(state, items, {**request, **params, **faults})
    return results


def _item(name: str, video: Video) -> dict[str, Any]:
    return {"id": name, "inputs": {"video": wire_form(video)}}


@logic
def test_the_task_is_a_video_to_video_transform_on_the_inputs_clock() -> None:
    """`video.standardize` takes a `Video` and gives one `like` its input, the fields the brief names."""
    spec = REGISTRY.spec(TASK)
    assert (spec.version, spec.kind, dict(spec.inputs), dict(spec.outputs), dict(spec.like)) == (
        "2",
        "transform",
        {"video": "Video"},
        {"video": "Video"},
        {"video": "video"},
    )
    assert list(StandardizeParams.model_fields) == [
        "profile",
        "resolution",
        "resolution_mode",
        "resolution_multiple",
        "fps",
        "audio_rate",
        "audio_channels",
    ]
    assert StandardizeParams(profile="archival").resolution_mode == "fit"


@logic
def test_the_two_backends_are_the_cpu_reference_and_the_gpu_encoder() -> None:
    """`libx264` runs on the CPU and `nvenc` on CUDA, both in the isolated `ffmpeg` env."""
    libx264, nvenc = _backend("libx264"), _backend("nvenc")
    assert (libx264.devices, nvenc.devices) == (("cpu",), ("cuda",))
    assert libx264.env.name == nvenc.env.name == "ffmpeg" and libx264.env.kind == "isolated"


@logic
def test_nvenc_refuses_archival_at_plan_time() -> None:
    """NVENC's `-cq` is not x264's CRF: the `archival` profile is refused by `supports`, `transient` is taken."""
    nvenc = _backend("nvenc")
    assert nvenc.unsupported(StandardizeParams(profile="transient")) == []
    [refused] = nvenc.unsupported(StandardizeParams(profile="archival"))
    assert "profile='archival'" in refused and "supports 'transient'" in refused
    assert _backend("libx264").unsupported(StandardizeParams(profile="archival")) == []


@logic
def test_the_ffmpeg_env_records_the_gpl_of_its_build_and_a_policy_refuses_it_before_it_runs() -> None:
    """The run-time record of the env is the conda-forge build's GPL, so a policy without it refuses both backends."""
    import senselab as sl  # noqa: PLC0415 - one use

    video = _video("p")
    refusing = RunConfig(licenses=LicensePolicy(refuse=frozenset({"GPL-2.0-or-later", "GPL-2.0-only", "GPL-3.0-only"})))
    ffmpeg = LOCK_RECORDS(_backend("libx264"))["ffmpeg"]
    assert ffmpeg is not None and ffmpeg.expression == "GPL-2.0-or-later"
    dataset = sl.Dataset.from_records([{"id": "v", "inputs": {"video": Path(video.source)}}])
    assert sl.plan(sl.video.Standardize(profile="transient"), dataset, config=RunConfig()) is not None
    with pytest.warns(UserWarning, match="GPL"):
        planned = sl.plan(sl.video.Standardize(profile="transient"), dataset, config=refusing)
    with pytest.raises(LicenseRefused, match="GPL"):
        planned.refuse_unlicensed()


@logic
def test_one_setting_is_changed_by_naming_it_alone() -> None:
    """The other settings are the packaged ones; an unknown profile is refused with the declared ones."""
    model = _backend("libx264").params
    changed = model.model_validate({"settings": {"profiles": {"transient": {"crf": 20}}}})
    packaged = packaged_settings().model_dump()
    packaged["profiles"]["transient"]["crf"] = 20
    assert changed.model_dump()["settings"] == packaged
    published = json_schema(REGISTRY.spec(TASK), REGISTRY)["backend_params"]["libx264"]
    jsonschema.validate({"settings": {"threads": 2}}, published)
    with pytest.raises(ValidationError, match="'transiant'; did you mean 'transient'.*known: \\['archival'"):
        model.model_validate({"settings": {"profiles": {"transiant": {"crf": 20}}}})


@pytest.mark.logic
def test_the_packaged_settings_are_the_declared_ones() -> None:
    """The settings are the packaged file's, typed, with both profiles and the NVENC preset on `transient` only."""
    settings = packaged_settings()
    assert isinstance(settings, StandardizeSettings)
    assert (settings.profiles["archival"].preset, settings.profiles["transient"].preset) == ("slow", "veryfast")
    assert settings.profiles["archival"].nvenc_preset is None and settings.profiles["transient"].nvenc_preset == "p4"
    assert (settings.gop.max_keyint, settings.gop.unknown_rate_keyint, settings.threads) == (300, 30, 4)
    assert _backend("libx264").params().model_dump()["settings"] == settings.model_dump()


@logic
def test_the_stub_writes_a_video_into_the_request_directory_on_the_inputs_clock() -> None:
    """The output is a file under the request's directory, a new content, on the input's clock."""
    video = _video()
    [result] = _run([_item("a", video)])
    out = from_wire_form(result["outputs"]["video"])
    assert isinstance(out, Video) and out.anchor == video.anchor and out.identity != video.identity
    assert Path(out.source).parent == contract_outputs()


@logic
def test_the_stub_output_follows_the_request_and_the_input() -> None:
    """Another profile or another input is another output; the same request and input are the same one."""
    one, other = _video("a"), _video("b", frames=3)
    first = from_wire_form(_run([_item("a", one)])[0]["outputs"]["video"])
    again = from_wire_form(_run([_item("a", one)])[0]["outputs"]["video"])
    archival = from_wire_form(_run([_item("a", one)], profile="archival")[0]["outputs"]["video"])
    elsewhere = from_wire_form(_run([_item("a", other)])[0]["outputs"]["video"])
    assert isinstance(first, Video) and isinstance(archival, Video) and isinstance(elsewhere, Video)
    assert first.identity == again.identity != archival.identity and first.identity != elsewhere.identity  # type: ignore[attr-defined]


@logic
def test_the_wire_form_of_a_file_is_the_same_for_the_same_bytes(tmp_path: Path) -> None:
    """The worker's form names no stat field: two files of one content differ in their path only."""
    one, two = tmp_path / "one.mp4", tmp_path / "two.mp4"
    one.write_bytes(b"bytes")
    anchor = {"clock_id": "c", "absolute_start_ns": None}
    first = video_wire(one, anchor)
    two.write_bytes(b"bytes")
    second = video_wire(two, anchor)
    assert {**first, "source": ""} == {**second, "source": ""}
    assert (first["stamp"]["mtime_ns"], first["stamp"]["inode"], first["stamp"]["device"]) == (0, 0, 0)


@logic
def test_a_profile_without_an_nvenc_preset_is_a_content_fault_for_nvenc_only() -> None:
    """The NVENC encoder refuses `archival`, whose preset is absent from the settings, before any command is built."""
    info = {"width": 16, "height": 16, "rotation": 0, "codec": "mpeg4", "pix_fmt": "yuv420p", "audio": None}
    frames = [(0.0, "I", True), (0.04, "P", False)]
    settings = packaged_settings().model_dump()
    request = {**StandardizeParams(profile="archival").model_dump(mode="json")}
    with pytest.raises(ContentFault, match="nvenc preset"):
        worker.plan_encode(info, frames, request, settings, "h264_nvenc")
    assert worker.plan_encode(info, frames, request, settings, "libx264")["preset"] == "slow"
    request["profile"] = "transient"
    assert worker.plan_encode(info, frames, request, settings, "h264_nvenc")["nvenc_preset"] == "p4"


@logic
def test_the_encoder_is_the_devices() -> None:
    """The CUDA device runs `h264_nvenc` and the CPU `libx264`; no other device has an encoder."""
    assert worker.load({"stub": True, "device": "cuda"})._encoder == "h264_nvenc"  # noqa: SLF001
    assert worker.load({"stub": True})._encoder == "libx264"  # noqa: SLF001
    with pytest.raises(ValueError, match="device"):
        worker.load({"stub": True, "device": "mps"})
    with pytest.raises(ValueError, match="init takes only"):
        worker.load({"stub": True, "lanes": 2})


@logic
def test_a_request_with_no_output_directory_is_refused_per_item() -> None:
    """A worker without a directory to write into fails each item, never writes beside the input."""
    state = worker.load({"stub": True, "device": "cpu"})
    request = {**probe_request(REGISTRY.spec(TASK)), "backend_params": {"settings": packaged_settings().model_dump()}}
    del request["_output_dir"]
    [result] = worker.handle(state, [_item("a", _video())], request)
    assert isinstance(result["error"], ValueError) and "output directory" in str(result["error"])


def _probed(tmp_path: Path, script: str, probe_s: float = 60.0, video: Video | None = None) -> dict[str, Any]:
    """Return the result of a video whose `ffprobe` is the shell `script`."""
    tool = tmp_path / "ffprobe"
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)
    settings = packaged_settings().model_dump()
    settings["timeouts"]["probe_s"] = probe_s
    request = {**probe_request(REGISTRY.spec(TASK)), "backend_params": {"settings": settings}}
    engine = worker.FfmpegEngine(worker.Tools(str(tmp_path / "ffmpeg"), str(tool)), "libx264")
    [result] = worker.handle(engine, [_item("a", video or _video())], {**request, OUTPUT_DIR_KEY: str(tmp_path)})
    return result


@logic
@pytest.mark.parametrize(
    ("code", "cause"), [(-1094995529, "unreadable"), (-5, None)], ids=["invalid data", "input/output error"]
)
def test_only_invalid_data_makes_a_file_unreadable(tmp_path: Path, code: int, cause: str | None) -> None:
    """Ffprobe names what failed; a read that failed may succeed the next time."""
    result = _probed(tmp_path, f"""echo '{{"error": {{"code": {code}, "string": "what failed"}}}}'; exit 1""")
    if cause is None:
        assert "what failed" in str(result["error"])
    else:
        assert result["outputs"]["video"]["cause"] == cause


@logic
def test_a_probe_that_does_not_end_in_time_is_a_failure(tmp_path: Path) -> None:
    """It says nothing of the file."""
    assert isinstance(_probed(tmp_path, "exec sleep 60", probe_s=0.01)["error"], ResourceFault)


@logic
def test_a_file_that_changed_while_it_was_probed_is_a_failure(tmp_path: Path) -> None:
    """The bytes that ffprobe read are not the stamped ones."""
    video = synth_video(tmp_path / "v.avi", frames=2)
    script = f"""echo x >> '{video.source}'; echo '{{"error": {{"code": -1094995529}}}}'; exit 1"""
    assert "changed" in str(_probed(tmp_path, script, video=video)["error"])


@logic
def test_an_injected_fault_fails_only_its_item() -> None:
    """A content fault injected for one item leaves its batch-mates' outputs as they were."""
    items = [_item(i, _video(i, frames=2 + n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, fault={"fail_items": ["b"]})
    assert isinstance(faulted[1]["error"], ContentFault)
    assert json.dumps(faulted[0], default=str) == json.dumps(clean[0], default=str)
    assert json.dumps(faulted[2], default=str) == json.dumps(clean[2], default=str)


@logic
def test_defaults_declared_per_member() -> None:
    """The 1.x member is this task at `archival`, and its defaults are the declared ones where 2.x has them."""
    [member] = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == "standardize_video_encoding"]
    assert (member.task, member.backend, member.status, member.owner) == (TASK, "libx264", "ported", "29d")
    former = {k: v for k, v in member.former_defaults.items()}
    given = StandardizeParams.model_validate(member.params)
    settings = packaged_settings()
    assert given.profile == "archival" and former["profile"] == "'archival'"
    assert [former[k] for k in ("resolution_mode", "fps", "audio_rate", "audio_channels")] == [
        repr(given.resolution_mode),
        "None",
        "None",
        "None",
    ]
    assert (given.fps, given.audio_rate, given.audio_channels, given.resolution) == (None,) * 4
    assert int(former["resolution_multiple"]) == settings.geometry.min_multiple
    assert (int(former["crf"]), int(former["threads"])) == (settings.profiles["archival"].crf, settings.threads)
    assert settings.profiles["archival"].preset == "slow" and settings.profiles["transient"].preset == "veryfast"
    assert StandardizeParams.model_fields["profile"].is_required()


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("libx264::", "nvenc::", "video.standardize::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and each backend satisfy the generated contract."""
    case()
