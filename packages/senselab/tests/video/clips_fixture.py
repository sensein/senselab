"""Synthetic clips of the `video.standardize` tests: moving `testsrc2` with B-frames and a 250-frame GOP."""

import subprocess
from pathlib import Path

AUDIO = {"aac": ["-c:a", "aac", "-b:a", "96k"], "pcm": ["-c:a", "pcm_s16le", "-ac", "2"], None: []}

CLIPS: dict[str, dict[str, object]] = {
    "cfr25": {"rate": "25"},
    "cfr30": {"rate": "30"},
    "cfr60": {"rate": "60"},
    "ntsc30": {"rate": "30000/1001"},
    "film24": {"rate": "24000/1001"},
    "vfr": {"vf": "select='not(eq(mod(n,7),3))'"},
    "pcm": {"audio": "pcm"},
    "silent": {"audio": None},
    "odd": {"size": "321x241", "pix": "yuv444p"},
}
"""The clips whose outputs are compared across hosts, by name, as `make` takes them."""


def make(  # noqa: PLR0913 - one clip: its tool, name, rate, length, audio, size, pixel format and filter
    ffmpeg: str,
    path: Path,
    rate: str = "30",
    seconds: int = 4,
    audio: str | None = "aac",
    size: str = "320x240",
    pix: str = "yuv420p",
    vf: str = "",
    extra: tuple[str, ...] = (),
) -> Path:
    """Write a clip of `seconds` at `rate` with `audio` (`aac`, `pcm` or None) to `path` with `ffmpeg`."""
    argv = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={seconds}"]
    if audio:
        argv += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
    argv += ["-vf", vf] if vf else []
    argv += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        pix,
        "-g",
        "250",
        "-bf",
        "2",
        "-fps_mode",
        "passthrough",
    ]
    argv += ["-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact"]
    subprocess.run([*argv, *AUDIO[audio], *extra, str(path)], capture_output=True, check=True)
    return path
