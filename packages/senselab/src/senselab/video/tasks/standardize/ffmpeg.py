"""Worker of the backends `libx264` and `nvenc` of `video.standardize`: a `video@3.0` wire form per item, or its fault.

`load` takes `{"stub": True, "device": ...}` for the stub engine or `{"device": "cpu" | "cuda"}` for `ffmpeg` and
`ffprobe` beside the interpreter. Imports are stdlib, numpy, `senselab_worker` and `senselab.item_faults`.
"""

import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault, InfrastructureFault, ResourceFault, UnsupportedInput
from senselab_worker.files import OUTPUT_DIR_KEY, TOUCH_KEY, keep_fresh, output_dir, verify_file, video_wire

from senselab.item_faults import absent, per_item

WORKER_MODULE = "senselab.video.tasks.standardize.ffmpeg"
INIT_KEYS = frozenset({"stub", "device", "array_dir", "model", "encoder"})
ENCODERS = {"cpu": "libx264", "cuda": "h264_nvenc"}
"""The encoder each device's backend runs."""
RESOLUTION_MODES = ("fit", "pad", "crop", "stretch")
REQUIRED_PROFILE = (
    "High"  # invariant: the H.264 profile of the output, and the only one a source may have to be remuxed
)
STEREO = 2  # invariant: the channel count the stereo bitrate covers, and the one assumed for an unlabelled stream
CLIP = "a clip is not standardized: give `video.standardize` the whole video, then cut the result with `signal.crop`"
MIN_FPS_POINTS = 2  # invariant: two timestamps make one interval
MIN_VFR_FRAMES = 3  # invariant: three frames make the two intervals a spacing is compared over
INVALID_DATA = -1094995529  # invariant: FFmpeg's `AVERROR_INVALIDDATA`, the negative of the tag `INDA`
_Frame = tuple[float | None, str, bool]


class EncodeFailed(ContentFault):
    """ffmpeg exited non-zero, timed out, or wrote no file."""


class CheckFailed(ContentFault):
    """The output did not meet the contract; no output is kept."""


@dataclass(frozen=True)
class Tools:
    """The `ffmpeg` and `ffprobe` executables of the env."""

    ffmpeg: str
    ffprobe: str

    @classmethod
    def beside(cls, python: str) -> "Tools":
        """Return the tools that sit in the directory of the interpreter `python`."""
        here = Path(python).parent
        return cls(str(here / "ffmpeg"), str(here / "ffprobe"))


class ProbeFailed(ContentFault):
    """ffprobe exited non-zero on the file, for another cause than invalid data."""


def _ffprobe(tools: Tools, args: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[bytes]:
    """Return what `ffprobe` gives on `args`.

    Raises:
        ResourceFault: it did not end in `timeout_s`.
        InfrastructureFault: it did not start.
    """
    try:
        return subprocess.run(
            [tools.ffprobe, "-v", "error", *args], capture_output=True, check=False, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        raise ResourceFault(f"ffprobe {args[-1]} timed out after {exc.timeout} s") from exc
    except OSError as exc:
        raise InfrastructureFault(f"ffprobe did not start: {exc}") from exc


def _probe_json(tools: Tools, path: str, timeout_s: float) -> dict[str, Any] | None:
    """Return the streams and format of the file at `path`, or None when ffprobe finds invalid data in it.

    Raises:
        ProbeFailed: ffprobe failed for another cause.
    """
    done = _ffprobe(tools, ["-show_error", "-show_streams", "-show_format", "-of", "json", path], timeout_s)
    found: dict[str, Any] = json.loads(done.stdout or b"{}")
    if done.returncode == 0:
        return found
    if found.get("error", {}).get("code") == INVALID_DATA:
        return None
    raise ProbeFailed(f"ffprobe exited {done.returncode} on {path}: {found.get('error', {}).get('string')}")


def decodes(tools: Tools, codec: str | None, timeout_s: float) -> bool:
    """Return whether this build of FFmpeg has a decoder for `codec`, as its own list of codecs says."""
    done = _ffprobe(tools, ["-codecs"], timeout_s)
    listed = (line.split() for line in done.stdout.decode("utf-8", "replace").splitlines())
    return any(fields[0].startswith("D") and fields[1] == codec for fields in listed if len(fields) > 1)


def _float(*values: object) -> float | None:
    for value in values:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
    return None


def _rotation(stream: Mapping[str, Any]) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return round(float(side["rotation"])) % 360
            except (TypeError, ValueError):
                pass
    try:
        return int((stream.get("tags") or {}).get("rotate", 0)) % 360
    except ValueError:
        return 0


def probe_streams(tools: Tools, path: str, timeout_s: float) -> dict[str, Any]:
    """Return header-level facts about the first video and first audio stream (no decoding).

    `error` is None, `unreadable` or `no-video`; when readable, `width`, `height`, `codec`, `tag`, `pix_fmt`,
    `avg_frame_rate`, `r_frame_rate`, `time_base`, `rotation`, `duration`, `n_audio` and `audio` (`codec`, `tag`,
    `sample_rate`, `channels`, `duration`, or None).

    Raises:
        ProbeFailed, ResourceFault, InfrastructureFault: ffprobe did not read the file, which says nothing of its data.
    """
    data = _probe_json(tools, path, timeout_s)
    if data is None:
        return {"error": "unreadable"}
    streams = data.get("streams") or []
    video = [
        s for s in streams if s.get("codec_type") == "video" and (s.get("disposition") or {}).get("attached_pic") != 1
    ]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not video:
        return {"error": "no-video"}
    v, a = video[0], (audio[0] if audio else None)
    whole = (data.get("format") or {}).get("duration")
    return {
        "error": None,
        "width": v.get("width"),
        "height": v.get("height"),
        "codec": v.get("codec_name"),
        "tag": v.get("codec_tag_string"),
        "profile": v.get("profile"),
        "pix_fmt": v.get("pix_fmt"),
        "avg_frame_rate": v.get("avg_frame_rate"),
        "r_frame_rate": v.get("r_frame_rate"),
        "time_base": v.get("time_base") or "",
        "rotation": _rotation(v),
        "duration": _float(v.get("duration"), whole),
        "n_audio": len(audio),
        "audio": None
        if a is None
        else {
            "codec": a.get("codec_name"),
            "tag": a.get("codec_tag_string"),
            "sample_rate": int(a["sample_rate"]) if a.get("sample_rate") else None,
            "channels": a.get("channels"),
            "duration": _float(a.get("duration"), whole),
        },
    }


def _named(stream: Mapping[str, Any]) -> str:
    """Return the codec of a stream of `probe_streams`, or the tag its file gives it when ffprobe knows no name."""
    return f"codec {stream['codec']}" if stream["codec"] else f"codec tag {stream['tag']}"


def frame_list(tools: Tools, path: str, timeout_s: float) -> list[_Frame]:
    """Return every decoded frame of the first video stream in presentation order: `(pts_s, pict_type, is_key)`.

    Raises:
        ContentFault: ffprobe reads no frame and exits non-zero.
        ResourceFault, InfrastructureFault: it did not end in time, or did not start.
    """
    entries = "frame=pts_time,best_effort_timestamp_time,pict_type,key_frame"
    args = ["-select_streams", "v:0", "-show_entries", entries, "-of", "compact=p=0", path]
    done = _ffprobe(tools, args, timeout_s)
    frames: list[_Frame] = []
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        fields = dict(p.split("=", 1) for p in line.split("|") if "=" in p)
        raw = fields.get("pts_time", "N/A")
        if raw == "N/A":
            raw = fields.get("best_effort_timestamp_time", "N/A")
        frames.append(
            (None if raw == "N/A" else float(raw), fields.get("pict_type", "?"), fields.get("key_frame") == "1")
        )
    if done.returncode != 0 and not frames:
        raise ContentFault(f"{path} frames cannot be listed")
    return frames


def native_fps(info: Mapping[str, Any], pts: Sequence[float]) -> float | None:
    """Return the source's average frame rate: `avg_frame_rate`, else frames over the timestamp span."""
    try:
        rate = Fraction(info.get("avg_frame_rate") or "")
        if rate > 0:
            return float(rate)
    except (ValueError, ZeroDivisionError):
        pass
    if len(pts) >= MIN_FPS_POINTS and pts[-1] > pts[0]:
        return (len(pts) - 1) / (pts[-1] - pts[0])
    return None


def gop_length(fps: float | None, gop: Mapping[str, Any]) -> int:
    """Return `round(fps)` frames, clamped to `[1, max_keyint]`; `unknown_rate_keyint` for an unknown rate."""
    if fps is None or fps <= 0:
        return int(gop["unknown_rate_keyint"])
    return max(1, min(int(gop["max_keyint"]), round(fps)))


def is_variable_frame_rate(pts: Sequence[float], check: Mapping[str, Any]) -> bool:
    """Return whether spacings differ from the median by more than `vfr_relative_gap` of it and `vfr_min_gap_s`."""
    if len(pts) < MIN_VFR_FRAMES:
        return False
    gaps = sorted(b - a for a, b in zip(pts, pts[1:], strict=False))
    median = gaps[len(gaps) // 2]
    tol = max(float(check["vfr_min_gap_s"]), float(check["vfr_relative_gap"]) * median)
    return gaps[-1] - median > tol or median - gaps[0] > tol


def _floor_to(value: float, multiple: int) -> int:
    return max(multiple, int(value // multiple) * multiple)


def target_dims(  # noqa: PLR0912, PLR0913 - one branch per resolution form and mode, and the 1.x signature
    width: int, height: int, rotation: int, resolution: int | tuple[int, int] | None, mode: str, multiple: int
) -> dict[str, Any]:
    """Return the output geometry for a source, rotation applied first.

    `resolution` is None (keep), an int (the longest side at most that many pixels, never upscaled) or `(W, H)` per
    `mode`: `fit` (scale to fit inside, never upscaled, aspect kept), `pad` (fit, then pad with black to `(W, H)`),
    `crop` (scale to cover, centre-crop to `(W, H)`), `stretch` (scale to `(W, H)`). Sizes are floored to `multiple`.

    Returns:
        `out` (final size), `src` (rotated source size), `fit`, `scale`, `pad`, `crop`, `trim` (crop an unscaled source
        to a multiple) and `identity` (no filter needed).

    Raises:
        ValueError: `mode` is unknown, or a `(W, H)` is not a multiple of `multiple`.
    """
    dw, dh = (height, width) if rotation in (90, 270) else (width, height)
    if mode not in RESOLUTION_MODES:
        raise ValueError(f"resolution mode must be one of {RESOLUTION_MODES}")
    src = (dw, dh)
    scale: tuple[int, int] | None = None
    pad = crop = False
    if resolution is None:
        fit = out = (_floor_to(dw, multiple), _floor_to(dh, multiple))
    elif isinstance(resolution, int):
        s = min(1.0, resolution / max(dw, dh))
        fit = out = (_floor_to(dw * s, multiple), _floor_to(dh * s, multiple))
        scale = fit if s < 1.0 else None
    else:
        tw, th = resolution
        if tw % multiple or th % multiple:
            raise ValueError(f"resolution {tw}x{th} is not a multiple of {multiple}")
        if mode == "stretch":
            fit = out = scale = (tw, th)
        elif mode == "crop":
            s = max(tw / dw, th / dh)
            cover = (max(tw, math.ceil(dw * s)), max(th, math.ceil(dh * s)))
            scale = cover if cover != src else None
            crop = cover != (tw, th)
            fit = out = (tw, th)
        else:
            s = min(1.0, tw / dw, th / dh)
            fit = (_floor_to(dw * s, multiple), _floor_to(dh * s, multiple))
            scale = fit if s < 1.0 else None
            out = (tw, th) if mode == "pad" else fit
            pad = mode == "pad" and fit != out
    trim = scale is None and not crop and fit != src
    return {
        "out": out, "src": src, "fit": fit, "scale": scale, "pad": pad, "crop": crop, "trim": trim,
        "identity": scale is None and not pad and not crop and not trim and out == src,
    }  # fmt: skip


def video_filter(dims: Mapping[str, Any]) -> str | None:
    """Return the `-vf` chain for `target_dims` output, or None when no filter is needed."""
    chain: list[str] = []
    if dims["scale"]:
        chain.append(f"scale={dims['scale'][0]}:{dims['scale'][1]}:flags=lanczos")
    ow, oh = dims["out"]
    if dims["crop"]:
        chain.append(f"crop={ow}:{oh}")
    if dims["trim"]:
        chain.append(f"crop={dims['fit'][0]}:{dims['fit'][1]}")
    if dims["pad"]:
        chain.append(f"pad={ow}:{oh}:(ow-iw)/2:(oh-ih)/2:color=black")
    return ",".join(chain) or None


def _audio_args(audio: Mapping[str, Any], plan: Mapping[str, Any], settings: Mapping[str, Any]) -> list[str]:
    if plan["audio_copy"]:
        return ["-c:a", "copy"]
    channels = plan["audio_channels"] or audio["channels"] or STEREO
    stereo = int(settings["audio"]["stereo_kbps"])
    kbps = stereo if channels <= STEREO else int(settings["audio"]["kbps_per_channel"]) * channels
    argv = ["-c:a", "aac", "-b:a", f"{kbps}k"]
    if plan["audio_rate"]:
        argv += ["-ar", str(plan["audio_rate"])]
    if plan["audio_channels"]:
        argv += ["-ac", str(plan["audio_channels"])]
    return argv


def build_command(  # noqa: PLR0913 - the tools, the files, the probe, the GOP, the plan and the settings
    tools: Tools,
    src: str,
    dst: str,
    info: Mapping[str, Any],
    keyint: int,
    plan: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> list[str]:
    """Return the ffmpeg argv for a resolved `plan`: stream copy where it says, else the encoder's settings."""
    encoder = plan["encoder"]
    copy_video = plan["video_copy"]
    argv = [tools.ffmpeg, "-nostdin", "-v", "error", "-y"]
    if encoder == "h264_nvenc" and not copy_video:
        argv += ["-hwaccel", "cuda"]
    argv += ["-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1"]
    if copy_video:
        argv += ["-c:v", "copy"]
    else:
        vf = ",".join(x for x in (plan["vf"], f"fps={plan['fps']}" if plan["fps"] else "") if x)
        if vf:
            argv += ["-vf", vf]
        if encoder == "h264_nvenc":
            argv += [
                "-c:v", "h264_nvenc", "-preset", plan["nvenc_preset"], "-rc", "vbr", "-cq", str(plan["crf"]),
                "-b:v", "0", "-profile:v", "high", "-bf", "0", "-g", str(keyint), "-forced-idr", "1",
                "-no-scenecut", "1", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            ]  # fmt: skip
        else:
            x264 = f"keyint={keyint}:min-keyint={keyint}:scenecut=0:bframes=0:threads={settings['threads']}"
            argv += [
                "-c:v", "libx264", "-preset", plan["preset"], "-crf", str(plan["crf"]), "-profile:v", "high",
                "-pix_fmt", "yuv420p", "-x264-params", x264, "-fps_mode", "passthrough",
            ]  # fmt: skip
    base = info.get("time_base") or ""
    if not plan["fps"] and base.startswith("1/") and base[2:].isdigit() and 1 <= int(base[2:]) < 2**31:
        argv += ["-video_track_timescale", base[2:]]
    if info.get("audio"):
        argv += _audio_args(info["audio"], plan, settings)
    argv += ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-movflags", "+faststart", dst]
    return argv


def verify_output(  # noqa: PLR0913 - the tools, source facts, expectations and the tolerances
    tools: Tools,
    dst: str,
    src_pts: Sequence[float],
    keyint: int,
    src_audio: Mapping[str, Any] | None,
    expect: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """Decode the output and test the contract; the result's `ok` is whether every check held.

    `expect` holds `dims` (w, h), `fps` (the resampled target or None), `src_fps`, `audio_rate` and `audio_channels`.
    """
    check = settings["check"]
    probe_s = float(settings["timeouts"]["probe_s"])
    frames = frame_list(tools, dst, probe_s)
    out_pts = [f[0] for f in frames]
    info = probe_streams(tools, dst, probe_s)
    res: dict[str, Any] = {"frames": len(frames)}
    if expect["fps"]:
        span = (src_pts[-1] - src_pts[0]) + 1.0 / (expect["src_fps"] or expect["fps"]) if src_pts else 0.0
        res["frames_equal"] = abs(len(frames) - round(span * expect["fps"])) <= int(check["resampled_count_tolerance"])
        res["pts_ok"] = None not in out_pts and all(
            abs((b - a) - 1.0 / expect["fps"]) < float(check["pts_tolerance_ms"]) / 1000
            for a, b in zip(out_pts, out_pts[1:], strict=False)
            if a is not None and b is not None
        )
    else:
        res["frames_equal"] = len(frames) == len(src_pts)
        err = None
        if res["frames_equal"] and src_pts and None not in out_pts:
            first = out_pts[0] or 0.0
            err = max(
                abs((a - first) - (b - src_pts[0])) for a, b in zip(out_pts, src_pts, strict=True) if a is not None
            )
        res["pts_max_err_ms"] = None if err is None else round(err * 1000, 4)
        res["pts_ok"] = err is not None and err * 1000 <= float(check["pts_tolerance_ms"])
    res["keyint_ok"] = all(key == (i % keyint == 0) for i, (_, _, key) in enumerate(frames))
    res["no_bframes"] = all(kind != "B" for _, kind, _ in frames)
    res["profile_ok"] = info.get("profile") == REQUIRED_PROFILE
    res["dims_ok"] = (info.get("width"), info.get("height")) == tuple(expect["dims"])
    audio = info.get("audio")
    if src_audio and audio:
        gap = abs((audio["duration"] or 0) - (src_audio["duration"] or 0))
        res["audio_ok"] = (
            gap <= float(check["audio_tolerance_s"])
            and audio["sample_rate"] == (expect["audio_rate"] or src_audio["sample_rate"])
            and audio["channels"] == (expect["audio_channels"] or src_audio["channels"])
        )
    else:
        res["audio_ok"] = (src_audio is None) == (audio is None)
    res["ok"] = all(
        res[k] for k in ("frames_equal", "pts_ok", "keyint_ok", "no_bframes", "profile_ok", "dims_ok", "audio_ok")
    )
    return res


def plan_encode(  # noqa: PLR0913 - the probe, frames, params, settings and the encoder
    info: Mapping[str, Any],
    frames: Sequence[_Frame],
    params: Mapping[str, Any],
    settings: Mapping[str, Any],
    encoder: str,
) -> dict[str, Any]:
    """Return what to run: `mode` (`remux`, `audio-only` or `encode`), the geometry, the GOP and the encoder settings.

    Raises:
        ContentFault: the profile has no settings for the encoder, or a frame has no timestamp.
    """
    if any(f[0] is None for f in frames):
        raise ContentFault("a frame has no presentation timestamp")
    pts = [float(f[0]) for f in frames if f[0] is not None]
    fps, src_fps = params["fps"], native_fps(info, pts)
    keyint = gop_length(fps if fps else src_fps, settings["gop"])
    resolution = params["resolution"]
    resolution = tuple(resolution) if isinstance(resolution, list) else resolution
    floor = settings["geometry"]["min_multiple"]
    multiple = params["resolution_multiple"] or floor
    if multiple % floor:
        raise ContentFault(f"resolution_multiple {multiple} is not a multiple of {floor}, which yuv420p needs")
    dims = target_dims(info["width"], info["height"], info["rotation"], resolution, params["resolution_mode"], multiple)
    audio = info["audio"]
    retarget = bool(audio) and (
        (params["audio_rate"] and params["audio_rate"] != audio["sample_rate"])
        or (params["audio_channels"] and params["audio_channels"] != audio["channels"])
    )
    audio_copy = bool(audio) and audio["codec"] == "aac" and not retarget
    conforming = (
        not fps and dims["identity"] and info["codec"] == "h264" and info["profile"] == REQUIRED_PROFILE
        and info["pix_fmt"] == "yuv420p"
        and info["rotation"] == 0 and all(kind != "B" for _, kind, _ in frames)
        and all(key == (i % keyint == 0) for i, (_, _, key) in enumerate(frames))
    )  # fmt: skip
    profile = settings["profiles"][params["profile"]]
    if encoder == "h264_nvenc" and profile.get("nvenc_preset") is None:
        raise ContentFault(f"profile {params['profile']!r} has no nvenc preset")
    return {
        "mode": ("remux" if audio_copy or not audio else "audio-only") if conforming else "encode",
        "video_copy": conforming,
        "encoder": encoder,
        "crf": profile["crf"],
        "preset": profile["preset"],
        "nvenc_preset": profile.get("nvenc_preset"),
        "vf": video_filter(dims),
        "fps": fps,
        "audio_copy": audio_copy,
        "audio_rate": params["audio_rate"],
        "audio_channels": params["audio_channels"],
        "keyint": keyint,
        "dims": dims["out"],
        "src_fps": src_fps,
        "pts": pts,
    }


class FfmpegEngine:
    """`ffmpeg` and `ffprobe` over a file verified against its stamp; the output is checked before it is kept."""

    def __init__(self, tools: Tools, encoder: str) -> None:
        """Run `tools`, encoding with `encoder`."""
        self._tools, self._encoder = tools, encoder

    def standardize(
        self, video: Mapping[str, Any], item_id: str, params: Mapping[str, Any]
    ) -> tuple[dict[str, Any], str | None]:
        """Return the wire form of the standardized `video` and its mode (`remux`, `audio-only`, `encode`).

        An absent form, when the file has no such value, has no mode.

        Raises:
            ContentFault: the file differs from its stamp, FFmpeg has no decoder for its video or sound, or the encode
                or its check failed.
            ResourceFault, InfrastructureFault: ffprobe did not end in time, or did not start.
        """
        settings = params["backend_params"]["settings"]
        timeouts = settings["timeouts"]
        src, stamp = video["source"], video["stamp"]
        probe_s = float(timeouts["probe_s"])
        verify_file(src, stamp)
        info = probe_streams(self._tools, src, probe_s)
        frames = [] if info["error"] else frame_list(self._tools, src, probe_s)
        if not frames:
            if not info["error"] and not decodes(self._tools, info["codec"], probe_s):
                raise ContentFault(f"this build of FFmpeg has no decoder for the video of {src}, {_named(info)}")
            verify_file(src, stamp)
            return absent(info["error"] or "no-frames"), None
        plan = plan_encode(info, frames, params, settings, self._encoder)
        out = output_dir(params) / (hashlib.sha256(item_id.encode()).hexdigest()[:16] + ".mp4")
        out.unlink(missing_ok=True)
        argv = build_command(self._tools, src, str(out), info, plan["keyint"], plan, settings)
        try:
            done = subprocess.run(argv, capture_output=True, check=False, timeout=float(timeouts["encode_s"]))
        except subprocess.TimeoutExpired as exc:
            raise EncodeFailed(f"the encode of {src} timed out after {exc.timeout} s") from exc
        if done.returncode != 0 or not out.exists() or out.stat().st_size == 0:
            out.unlink(missing_ok=True)
            tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
            sound = info["audio"]
            if sound and not decodes(self._tools, sound["codec"], probe_s):
                raise ContentFault(
                    f"this build of FFmpeg has no decoder for the first sound track of {src}, {_named(sound)}, and"
                    f" ffmpeg exited {done.returncode}: {tail[0]}"
                )
            raise EncodeFailed(f"ffmpeg exited {done.returncode} on {src}: {tail[0]}")
        expect = {
            "dims": plan["dims"], "fps": plan["fps"], "src_fps": plan["src_fps"],
            "audio_rate": plan["audio_rate"], "audio_channels": plan["audio_channels"],
        }  # fmt: skip
        found = verify_output(self._tools, str(out), plan["pts"], plan["keyint"], info["audio"], expect, settings)
        if not found["ok"]:
            out.unlink(missing_ok=True)
            failed = sorted(
                k
                for k in ("frames_equal", "pts_ok", "keyint_ok", "no_bframes", "profile_ok", "dims_ok", "audio_ok")
                if not found[k]
            )
            raise CheckFailed(f"the standardized {src} failed {failed}")
        verify_file(src, stamp)
        return video_wire(out, video["anchor"]), plan["mode"]


class StubEngine:
    """The fake stack's engine: a file of bytes set by the input's content and the request, deterministic."""

    def __init__(self, encoder: str) -> None:
        """Stand in for `encoder`."""
        self._encoder = encoder

    def standardize(
        self, video: Mapping[str, Any], item_id: str, params: Mapping[str, Any]
    ) -> tuple[dict[str, Any], str | None]:
        """Write a file of `stub`, the encoder, the params and the input's content root, in mode `encode`."""
        shaping = {k: v for k, v in params.items() if k not in (OUTPUT_DIR_KEY, TOUCH_KEY) and not k.startswith("_")}
        body = json.dumps([self._encoder, shaping, video["stamp"]["content"]], sort_keys=True).encode()
        out = output_dir(params) / (hashlib.sha256(item_id.encode()).hexdigest()[:16] + ".mp4")
        out.write_bytes(b"stub" + body)
        return video_wire(out, video["anchor"]), "encode"


def load(init: Mapping[str, Any]) -> StubEngine | FfmpegEngine:
    """Return the worker's state, its engine, from `init`: the stub engine under `"stub": True`, else ffmpeg.

    The encoder is the device's (`ENCODERS`); the stub takes an `encoder` of its own, so one stub serves both backends
    on a host without a GPU.

    Raises:
        ValueError: on an unknown key, a `model`, an `encoder` without `stub`, or a device or encoder with no backend.
    """
    unknown = sorted(init.keys() - INIT_KEYS)
    if unknown:
        raise ValueError(f"ffmpeg init takes only {sorted(INIT_KEYS)}, got {unknown}")
    if init.get("model") is not None:
        raise ValueError(f"ffmpeg loads no model, got {init['model']!r}")
    if "encoder" in init and not init.get("stub"):
        raise ValueError("ffmpeg init takes an encoder only with stub; a device selects it")
    device = init.get("device", "cpu")
    if device not in ENCODERS:
        raise ValueError(f"no encoder for device {device!r}; known: {sorted(ENCODERS)}")
    encoder = init.get("encoder", ENCODERS[device])
    if encoder not in ENCODERS.values():
        raise ValueError(f"no encoder {encoder!r}; known: {sorted(ENCODERS.values())}")
    return StubEngine(encoder) if init.get("stub") else FfmpegEngine(Tools.beside(sys.executable), encoder)


def handle(
    state: StubEngine | FfmpegEngine, items: list[dict[str, Any]], params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"video": ...}, "notes": [<EncodeMode>]}` per item, or its typed fault.

    The video is a `video@3.0` wire form, or an absent one; a result with a mode carries it as a note. A clip (a video
    with a span) is refused.
    """
    modes: dict[str, str] = {}

    def standardized(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        if video.get("span") is not None:
            raise UnsupportedInput(CLIP)
        with keep_fresh(params):
            wire, mode = state.standardize(video, str(item["id"]), params)
        if mode is not None:
            modes[str(item["id"])] = mode
        return {"video": wire}

    results = per_item(items, injected(params), standardized)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result and str(item["id"]) in modes:
            result["notes"] = [{"mode": modes[str(item["id"])], "encoder": state._encoder}]  # noqa: SLF001 - its own engine
    return results
