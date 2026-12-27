"""`video.standardize` on real `ffmpeg`: the contract of the output on short synthetic clips.

The tools are the `ffmpeg` and `ffprobe` in `SENSELAB_FFMPEG_BIN` (the `ffmpeg` env's directory on the cluster), else on
`PATH`, built with libx264. The clips are moving `testsrc2` with B-frames and a 250-frame GOP, like a camera file.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import clips_fixture as clips
import pytest
from senselab.video.tasks.standardize import ffmpeg as worker
from senselab.video.tasks.standardize.api import StandardizeParams
from senselab.video.tasks.standardize.settings import packaged_settings
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_worker.faults import ContentFault
from senselab_worker.files import OUTPUT_DIR_KEY

BIN = os.environ.get("SENSELAB_FFMPEG_BIN")
FFMPEG, FFPROBE = (shutil.which(n, path=BIN) for n in ("ffmpeg", "ffprobe"))


def _has_x264() -> bool:
    if not FFMPEG:
        return False
    return b"libx264" in subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, check=False).stdout


pytestmark = [
    pytest.mark.env,
    pytest.mark.skipif(not (FFMPEG and FFPROBE and _has_x264()), reason="ffmpeg and ffprobe built with libx264 needed"),
]
TOOLS = worker.Tools(str(FFMPEG), str(FFPROBE))
SETTINGS = packaged_settings().model_dump()
PTS_TOLERANCE_MS = SETTINGS["check"]["pts_tolerance_ms"]


def _make(path: Path, **clip: Any) -> Path:  # noqa: ANN401 - the keywords of `clips.make`
    return clips.make(str(FFMPEG), path, **clip)


def _streams(path: str | Path) -> list[dict[str, Any]]:
    out = subprocess.run(
        [str(FFPROBE), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        check=True,
    )
    streams: list[dict[str, Any]] = json.loads(out.stdout)["streams"]
    return streams


def _frames(path: str | Path) -> list[tuple[float | None, str, bool]]:
    frames: list[tuple[float | None, str, bool]] = worker.frame_list(TOOLS, str(path), 600.0)
    return frames


def _pts(path: str | Path) -> list[float]:
    """Return the presentation time of every frame of the clip at `path`."""
    return [t for t, _, _ in _frames(path) if t is not None]


def _standardize(
    tmp_path: Path,
    src: Path,
    *,
    encoder: str = "libx264",
    name: str = "o",
    settings: dict[str, Any] = SETTINGS,  # noqa: B006 - read only
    **params: Any,  # noqa: ANN401
) -> tuple[dict[str, Any], Video]:
    """Return the output's wire form and the input's `Video`; the output file is under `tmp_path / 'out'`."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    video = video_io.open_video(src)
    request = StandardizeParams(**{"profile": "archival", **params}).model_dump(mode="json")
    request |= {"backend_params": {"settings": settings}, OUTPUT_DIR_KEY: str(out)}
    form, _ = worker.FfmpegEngine(TOOLS, encoder).standardize(wire_form(video), name, request)
    return form, video


def _output(tmp_path: Path, src: Path, **params: Any) -> tuple[Path, Video]:  # noqa: ANN401
    form, video = _standardize(tmp_path, src, **params)
    out = from_wire_form(form)
    assert isinstance(out, Video), form
    return Path(out.source), video


@pytest.mark.parametrize(
    ("rate", "keyint"), [("25", 25), ("30", 30), ("60", 60), ("30000/1001", 30), ("24000/1001", 24)]
)
def test_keyframes_every_round_fps_frames(tmp_path: Path, rate: str, keyint: int) -> None:
    """Keyframes sit at frame indices 0, K, 2K ... with K = round(fps), over the source's frames and timestamps."""
    src = _make(tmp_path / "src.mp4", rate=rate)
    out, _ = _output(tmp_path, src)
    frames = _frames(out)
    assert [i for i, f in enumerate(frames) if f[2]] == list(range(0, len(frames), keyint))
    source = _frames(src)
    assert len(frames) == len(source)
    ours, theirs = _pts(out), _pts(src)
    assert len(ours) == len(theirs)
    drift = max(abs((a - ours[0]) - (b - theirs[0])) for a, b in zip(ours, theirs, strict=True))
    assert drift * 1000 <= PTS_TOLERANCE_MS


def test_no_b_frames(tmp_path: Path) -> None:
    """A source with B-frames gives an output with none."""
    src = _make(tmp_path / "src.mp4")
    assert any(f[1] == "B" for f in _frames(src))
    out, _ = _output(tmp_path, src)
    assert all(f[1] != "B" for f in _frames(out))


def test_vfr_timestamps_preserved(tmp_path: Path) -> None:
    """Dropped frames keep the source's irregular timestamps; the GOP is round(average fps) frames."""
    src = _make(tmp_path / "vfr.mp4", vf="select='not(eq(mod(n,7),3))'")
    out, _ = _output(tmp_path, src)
    source, frames = _frames(src), _frames(out)
    assert worker.is_variable_frame_rate([f[0] for f in source if f[0] is not None], SETTINGS["check"])
    assert len(frames) == len(source)
    pts = _pts(out)
    assert len({round((b - a) * 1000) for a, b in zip(pts, pts[1:], strict=False)}) > 1


def test_audio_copied_or_encoded(tmp_path: Path) -> None:
    """AAC is copied, PCM becomes AAC at its rate and channels, and a clip with no audio stays without."""
    aac, _ = _output(tmp_path, _make(tmp_path / "a.mp4"), name="aac")
    pcm, _ = _output(tmp_path, _make(tmp_path / "p.mov", audio="pcm"), name="pcm")
    silent, _ = _output(tmp_path, _make(tmp_path / "s.mp4", audio=None), name="silent")
    [audio] = [s for s in _streams(aac) if s["codec_type"] == "audio"]
    assert audio["codec_name"] == "aac" and int(audio["sample_rate"]) == 44100
    [encoded] = [s for s in _streams(pcm) if s["codec_type"] == "audio"]
    assert (encoded["codec_name"], int(encoded["sample_rate"]), encoded["channels"]) == ("aac", 44100, 2)
    assert not [s for s in _streams(silent) if s["codec_type"] == "audio"]
    resampled, _ = _output(tmp_path, _make(tmp_path / "r.mp4"), name="r", audio_rate=16000, audio_channels=1)
    [again] = [s for s in _streams(resampled) if s["codec_type"] == "audio"]
    assert (int(again["sample_rate"]), again["channels"]) == (16000, 1)


def test_rotation_applied(tmp_path: Path) -> None:
    """A display-matrix rotation becomes upright pixels with no rotation left in the output."""
    raw = _make(tmp_path / "raw.mp4")
    rotated = tmp_path / "rot.mp4"
    subprocess.run(
        [
            str(FFMPEG),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-display_rotation",
            "90",
            "-i",
            str(raw),
            "-c",
            "copy",
            str(rotated),
        ],
        capture_output=True,
        check=True,
    )
    out, _ = _output(tmp_path, rotated)
    [video] = [s for s in _streams(out) if s["codec_type"] == "video"]
    assert (video["width"], video["height"]) == (240, 320)
    assert worker.probe_streams(TOOLS, str(out), 60.0)["rotation"] == 0


@pytest.mark.parametrize(
    "stated", [["-display_hflip"], ["-display_rotation", "90", "-display_hflip"], ["-display_rotation", "30"]]
)
def test_a_stated_mirroring_or_angle_is_applied(tmp_path: Path, stated: list[str]) -> None:
    """No display matrix is left, so the frame reader takes the output of a file that it refuses."""
    stating = tmp_path / "stating.mp4"
    source = ["-i", str(_make(tmp_path / "raw.mp4"))]
    command = [str(FFMPEG), "-nostdin", "-v", "error", "-y", *stated, *source, "-c", "copy", str(stating)]
    subprocess.run(command, capture_output=True, check=True)

    def matrices(path: Path) -> list[str]:
        [video] = [s for s in _streams(path) if s["codec_type"] == "video"]
        return [side["side_data_type"] for side in video.get("side_data_list", [])]

    assert "Display Matrix" in matrices(stating)
    out, _ = _output(tmp_path, stating)
    assert "Display Matrix" not in matrices(out)


def test_odd_size_cropped_to_even(tmp_path: Path) -> None:
    """Odd dimensions are cropped to even ones."""
    src = _make(tmp_path / "odd.mp4", size="321x241", pix="yuv444p")
    out, _ = _output(tmp_path, src)
    [video] = [s for s in _streams(out) if s["codec_type"] == "video"]
    assert (video["width"], video["height"], video["pix_fmt"]) == (320, 240, "yuv420p")


def test_metadata_stripped(tmp_path: Path) -> None:
    """The title and chapters of the source are not in the output, nor are its stream tags."""
    src = _make(tmp_path / "m.mp4", extra=("-metadata", "title=secret", "-metadata:s:v:0", "handler_name=cam"))
    out, _ = _output(tmp_path, src)
    text = subprocess.run(
        [str(FFPROBE), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(out)],
        capture_output=True,
        check=True,
    ).stdout.decode()
    assert "secret" not in text and "cam" not in text.replace("camera", "")


def test_conforming_source_is_remuxed(tmp_path: Path) -> None:
    """An output of this task standardizes to the same video packets: the second pass copies the video stream."""
    first, _ = _output(tmp_path, _make(tmp_path / "src.mp4"), name="first")
    plan = worker.plan_encode(
        worker.probe_streams(TOOLS, str(first), 60.0),
        _frames(first),
        StandardizeParams(profile="archival").model_dump(mode="json"),
        SETTINGS,
        "libx264",
    )
    assert plan["mode"] == "remux" and plan["video_copy"] is True
    second, _ = _output(tmp_path, first, name="second")

    def packets(path: Path) -> list[str]:
        return (
            subprocess.run(
                [
                    str(FFPROBE),
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts,dts,size,flags",
                    "-of",
                    "csv",
                    str(path),
                ],
                capture_output=True,
                check=True,
            )
            .stdout.decode()
            .splitlines()
        )

    assert packets(first) == packets(second)
    pcm = _make(tmp_path / "pcm.mov", audio="pcm")
    audio_only = worker.plan_encode(
        worker.probe_streams(TOOLS, str(first), 60.0), _frames(first),
        StandardizeParams(profile="archival", audio_rate=16000).model_dump(mode="json"), SETTINGS, "libx264",
    )  # fmt: skip
    assert audio_only["mode"] == "audio-only" and pcm.exists()


@pytest.mark.parametrize(
    ("resolution", "mode", "expect"),
    [
        (160, "fit", (160, 120)),
        ((200, 200), "fit", (200, 150)),
        ((200, 200), "pad", (200, 200)),
        ((200, 200), "crop", (200, 200)),
        ((200, 100), "stretch", (200, 100)),
        (None, "fit", (320, 240)),
    ],
)
def test_resolution_modes(tmp_path: Path, resolution: Any, mode: str, expect: tuple[int, int]) -> None:  # noqa: ANN401
    """A longest side or a (width, height) in each mode gives its geometry; nothing is upscaled."""
    out, _ = _output(tmp_path, _make(tmp_path / "src.mp4"), resolution=resolution, resolution_mode=mode)
    [video] = [s for s in _streams(out) if s["codec_type"] == "video"]
    assert (video["width"], video["height"]) == expect


def test_resolution_multiple_floors_the_sides(tmp_path: Path) -> None:
    """A patch-grid multiple floors each side to it."""
    out, _ = _output(tmp_path, _make(tmp_path / "src.mp4"), resolution=300, resolution_multiple=28)
    [video] = [s for s in _streams(out) if s["codec_type"] == "video"]
    assert (video["width"] % 28, video["height"] % 28) == (0, 0)


def test_fps_resampling_sets_gop(tmp_path: Path) -> None:
    """A resampled output is constant-rate at the target, with a keyframe every round(target) frames."""
    out, _ = _output(tmp_path, _make(tmp_path / "src.mp4", rate="30", seconds=6), fps=10.0)
    frames = _frames(out)
    assert abs(len(frames) - 60) <= SETTINGS["check"]["resampled_count_tolerance"]
    assert [i for i, f in enumerate(frames) if f[2]] == list(range(0, len(frames), 10))


def test_failed_check_leaves_no_output(tmp_path: Path) -> None:
    """An output that fails the contract is a content fault and no file stays in the output directory.

    The count tolerance of a resampled output is below zero, so no count meets it: the check fails on a real encode.
    """
    src = _make(tmp_path / "src.mp4")
    strict = {**SETTINGS, "check": {**SETTINGS["check"], "resampled_count_tolerance": -1}}
    with pytest.raises(worker.CheckFailed, match="frames_equal"):
        _standardize(tmp_path, src, settings=strict, fps=10.0)
    assert not list((tmp_path / "out").iterdir())


def test_a_file_that_is_no_video_is_absent(tmp_path: Path) -> None:
    """A file with no video stream, other data, no data, and a clip cut before its index each give an absent output."""
    audio_only = tmp_path / "a.wav"
    subprocess.run(
        [str(FFMPEG), "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", str(audio_only)],
        capture_output=True,
        check=True,
    )
    garbage = tmp_path / "g.mp4"
    garbage.write_bytes(b"not a container " * 8)
    empty = tmp_path / "e.mp4"
    empty.write_bytes(b"")
    cut = tmp_path / "c.mp4"
    whole = _make(tmp_path / "src.mp4").read_bytes()
    assert whole.index(b"moov") > len(whole) // 2
    cut.write_bytes(whole[: len(whole) // 2])
    causes = {p.name: _standardize(tmp_path, p, name=p.name)[0]["cause"] for p in (audio_only, garbage, empty, cut)}
    assert causes == {"a.wav": "no-video", "g.mp4": "unreadable", "e.mp4": "unreadable", "c.mp4": "unreadable"}


def test_a_codec_this_build_cannot_decode_is_a_fault_of_the_file(tmp_path: Path) -> None:
    """The frames are there, so the file is neither unreadable nor without frames."""
    src = _make(tmp_path / "src.mp4")
    src.write_bytes(src.read_bytes().replace(b"avc1", b"zzz1"))
    with pytest.raises(ContentFault, match="no decoder for the video of .*, codec tag zzz1$"):
        _standardize(tmp_path, src)
    assert worker.decodes(TOOLS, "h264", 60.0) and not worker.decodes(TOOLS, None, 60.0)


def test_a_first_sound_track_without_a_decoder_is_named(tmp_path: Path) -> None:
    """Apple's spatial sound, relabeled from AAC, is refused by name and leaves no file; the video is whole."""
    src = _make(tmp_path / "src.mp4")
    before, sound, after = src.read_bytes().partition(b"mp4a")
    assert sound
    src.write_bytes(before + b"apac" + after.replace(b"esds", b"dapa", 1))
    with pytest.raises(ContentFault, match="first sound track of .*, codec .*, and ffmpeg exited [0-9]+: .*[a-z]"):
        _standardize(tmp_path, src)
    assert not list((tmp_path / "out").iterdir())


def test_a_scene_cut_does_not_move_a_keyframe(tmp_path: Path) -> None:
    """A hard cut at frame 45 of a 30 fps clip puts no keyframe there: keyframes stay at multiples of the GOP."""
    cut = tmp_path / "cut.mp4"
    subprocess.run(
        [
            str(FFMPEG), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30:d=1.5", "-f", "lavfi", "-i", "mandelbrot=s=320x240:r=30",
            "-filter_complex", "[1:v]trim=duration=1.5,setpts=PTS-STARTPTS[b];[0:v][b]concat=n=2:v=1[v]", "-map", "[v]",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", "-pix_fmt", "yuv420p", "-threads", "1", str(cut),
        ],
        capture_output=True,
        check=True,
    )  # fmt: skip
    out, _ = _output(tmp_path, cut)
    assert [i for i, f in enumerate(_frames(out)) if f[2]] == [0, 30, 60]


def test_the_output_is_on_the_inputs_clock(tmp_path: Path) -> None:
    """The output video carries the input's anchor, whatever clock the input is on."""
    src = _make(tmp_path / "src.mp4")
    out = from_wire_form(_standardize(tmp_path, src)[0])
    assert isinstance(out, Video) and out.anchor == video_io.open_video(src).anchor


def test_a_rewritten_input_is_a_content_fault(tmp_path: Path) -> None:
    """A file that differs from its stamp is refused before it is read by ffmpeg."""
    src = _make(tmp_path / "src.mp4")
    video = video_io.open_video(src)
    _make(src, rate="25")
    request = StandardizeParams(profile="archival").model_dump(mode="json") | {
        "backend_params": {"settings": SETTINGS},
        OUTPUT_DIR_KEY: str(tmp_path),
    }
    unprobed = worker.Tools(TOOLS.ffmpeg, "/nonexistent/ffprobe")
    with pytest.raises(ContentFault, match="changed"):
        worker.FfmpegEngine(unprobed, "libx264").standardize(wire_form(video), "a", request)


def test_the_same_request_gives_the_same_bytes(tmp_path: Path) -> None:
    """The reference encoder is byte-reproducible for one ffmpeg build and thread count."""
    src = _make(tmp_path / "src.mp4")
    digests: Callable[[str], str] = lambda name: video_io.stamp(_output(tmp_path, src, name=name)[0]).content  # noqa: E731
    assert len({digests("a"), digests("b"), digests("c")}) == 1


def _mode(tmp_path: Path, src: Path, **params: Any) -> str:  # noqa: ANN401
    """Return the mode the worker reports in its note for one standardization of `src`."""
    out = tmp_path / "modes"
    out.mkdir(exist_ok=True)
    request = StandardizeParams(**{"profile": "archival", **params}).model_dump(mode="json")
    request |= {"backend_params": {"settings": SETTINGS}, OUTPUT_DIR_KEY: str(out)}
    item = {"id": "m", "inputs": {"video": wire_form(video_io.open_video(src))}}
    [result] = worker.handle(worker.FfmpegEngine(TOOLS, "libx264"), [item], request)
    [note] = result["notes"]
    assert note["encoder"] == "libx264"
    mode: str = note["mode"]
    return mode


def test_the_mode_a_result_reports_tells_a_remux_from_an_encode(tmp_path: Path) -> None:
    """A camera-like source is encoded; the output of that is remuxed; a changed audio rate is an audio-only pass."""
    first, _ = _output(tmp_path, _make(tmp_path / "src.mp4"), name="first")
    assert _mode(tmp_path, tmp_path / "src.mp4") == "encode"
    assert _mode(tmp_path, first) == "remux"
    assert _mode(tmp_path, first, audio_rate=16000) == "audio-only"
    changed, _ = _output(tmp_path, first, name="changed", audio_rate=16000)
    [audio] = [s for s in _streams(changed) if s["codec_type"] == "audio"]
    assert int(audio["sample_rate"]) == 16000


def test_a_conforming_source_that_is_not_high_profile_is_encoded_to_high(tmp_path: Path) -> None:
    """A Constrained Baseline source with the right GOP and size is not remuxed: its output is High."""
    baseline = _make(
        tmp_path / "base.mp4", extra=("-profile:v", "baseline", "-g", "30", "-keyint_min", "30", "-sc_threshold", "0")
    )
    [source] = [s for s in _streams(baseline) if s["codec_type"] == "video"]
    assert source["profile"] == "Constrained Baseline"
    assert _mode(tmp_path, baseline) == "encode"
    out, _ = _output(tmp_path, baseline)
    [video] = [s for s in _streams(out) if s["codec_type"] == "video"]
    assert video["profile"] == "High"
