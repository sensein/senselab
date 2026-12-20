"""`video.standardize` in its locked `ffmpeg` env: the build, byte equality, NVENC, batch invariance and 1.x parity.

`SENSELAB_STANDARDIZE_DIGESTS` names a JSON file each run appends the sha256 of every clip's output to, with the CPU
model; a comparison of two such files is the evidence that `libx264` is byte-equal across CPU models at one env lock.
`SENSELAB_1X_STANDARDIZE` names a directory holding the 1.x `standardize_encoding` package at the mark (`members.yaml`).
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import clips_fixture as clips
import pytest
from senselab.video.tasks.standardize import ffmpeg as worker
from senselab.video.tasks.standardize.api import StandardizeParams
from senselab.video.tasks.standardize.settings import packaged_settings
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import FaultClass
from senselab_worker.files import OUTPUT_DIR_KEY

pytestmark = [pytest.mark.env, pytest.mark.model]

TASK = "video.standardize"
DIGESTS = os.environ.get("SENSELAB_STANDARDIZE_DIGESTS")
MARK_1X = os.environ.get("SENSELAB_1X_STANDARDIZE")
SETTINGS = packaged_settings().model_dump()
OUTPUTS = Path(os.environ.get("TMPDIR", "/tmp")) / "senselab-standardize-outputs"


@pytest.fixture
def workers(site_profile: Callable[..., ExecutionProfile]) -> Iterator[Callable[[str], RealWorkers]]:
    """Real workers on `cpu` or `cuda`, as asked for; each is stopped at the next start and at the end."""
    started: list[RealWorkers] = []

    def start(device: str) -> RealWorkers:
        started.append(RealWorkers(site_profile(), device=device))
        return started[-1]

    yield start
    for w in started:
        w.close()


def _python(backend: str, device: str, real: RealWorkers) -> str:
    [spec] = [b for b in REGISTRY.backends(TASK) if b.name == backend]
    return str(packaged().open_env(spec, real.profile, device).python)


def _tools(python: str) -> worker.Tools:
    return worker.Tools.beside(python)


def _cpu_model() -> str:
    text = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    found = re.search(r"model name\s*:\s*(.+)", text)
    return found[1].strip() if found else "unknown"


def _record(backend: str, digests: dict[str, str]) -> None:
    if not DIGESTS:
        return
    path = Path(DIGESTS)
    held = json.loads(path.read_text()) if path.exists() else {}
    held.setdefault(backend, {"cpu": _cpu_model(), "digests": {}})["digests"].update(digests)
    path.write_text(json.dumps(held, indent=1, sort_keys=True))


def _request(real: RealWorkers, profile: str, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    shaped: dict[str, Any] = StandardizeParams(profile=profile).model_dump(mode="json")
    return shaped | {
        "backend_params": {"settings": SETTINGS},
        OUTPUT_DIR_KEY: str(out),
    }


def _clips(python: str, directory: Path, names: tuple[str, ...] = tuple(clips.CLIPS)) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    ffmpeg = str(_tools(python).ffmpeg)
    return {n: clips.make(ffmpeg, directory / f"{n}.mp4", seconds=2, **clips.CLIPS[n]) for n in names}  # type: ignore[arg-type]


def _run(real: RealWorkers, backend: str, profile: str, sources: dict[str, Path], out: Path) -> dict[str, Path]:
    """Standardize each source with the real worker of `backend`; return each output's file as the worker wrote it."""
    worker_ = real(TASK, backend)
    request = _request(real, profile, out)
    found: dict[str, Path] = {}
    for name, path in sources.items():
        [result] = worker_.run([{"id": name, "inputs": {"video": wire_form(video_io.open_video(path))}}], request)
        assert "outputs" in result, (name, result.get("error"))
        video = from_wire_form(result["outputs"]["video"])
        assert isinstance(video, Video), (name, result["outputs"])
        found[name] = Path(video.source)
    return found


def test_the_ffmpeg_env_is_the_gpl_build_with_libx264_and_ffprobe(
    workers: Callable[[str], RealWorkers], record_property: Callable[[str, Any], None]
) -> None:
    """The env's `ffmpeg` is the GPL build with libx264, and `ffprobe` is beside it; the banner is recorded."""
    python = _python("libx264", "cpu", workers("cpu"))
    tools = _tools(python)
    banner = subprocess.run([tools.ffmpeg, "-version"], capture_output=True, text=True, check=True, timeout=120).stdout
    assert "--enable-gpl" in banner and "--enable-libx264" in banner, banner
    assert subprocess.run([tools.ffprobe, "-version"], capture_output=True, check=False, timeout=120).returncode == 0
    record_property("ffmpeg_version", banner.splitlines()[0])
    record_property("ffmpeg_configuration", banner.splitlines()[2] if len(banner.splitlines()) > 2 else "")


def test_the_reference_encoder_gives_the_same_bytes_every_time_and_records_them(
    workers: Callable[[str], RealWorkers], tmp_path: Path
) -> None:
    """Each clip standardizes to the same bytes in two runs in this env; the digests are recorded for the other host."""
    real = workers("cpu")
    sources = _clips(_python("libx264", "cpu", real), tmp_path / "in")
    first = _run(real, "libx264", "archival", sources, tmp_path / "one")
    again = _run(real, "libx264", "archival", sources, tmp_path / "two")
    one = {n: video_io.stamp(p).content for n, p in first.items()}
    assert one == {n: video_io.stamp(p).content for n, p in again.items()}
    _record("libx264", one)


@pytest.mark.gpu
def test_nvenc_passes_the_check_and_its_digests_are_recorded(
    workers: Callable[[str], RealWorkers], tmp_path: Path
) -> None:
    """The GPU encoder standardizes every clip at `transient`: the contract check ran inside the worker and held."""
    real = workers("cuda")
    sources = _clips(_python("nvenc", "cuda", real), tmp_path / "in")
    outputs = _run(real, "nvenc", "transient", sources, tmp_path / "out")
    assert set(outputs) == set(sources)
    _record("nvenc", {n: video_io.stamp(p).content for n, p in outputs.items()})


@pytest.mark.gpu
def test_nvenc_refuses_archival_in_the_worker_too(workers: Callable[[str], RealWorkers], tmp_path: Path) -> None:
    """A request for `archival` reaching the NVENC worker is a content fault, never an encode at another quality."""
    real = workers("cuda")
    sources = _clips(_python("nvenc", "cuda", real), tmp_path / "in", ("cfr30",))
    worker_ = real(TASK, "nvenc")
    [result] = worker_.run(
        [{"id": "a", "inputs": {"video": wire_form(video_io.open_video(sources["cfr30"]))}}],
        _request(real, "archival", tmp_path / "out"),
    )
    assert result["error"]["fault"] is FaultClass.CONTENT and "nvenc preset" in result["error"]["message"]


def test_batch_invariant_libx264(
    workers: Callable[[str], RealWorkers], site_profile: Callable[..., ExecutionProfile]
) -> None:
    """The generated batch-invariance case on the real env, on the CPU: each item batched equals its output alone."""
    real = workers("cpu")
    cases = batch_invariance_cases(REGISTRY, sizes=probed_sizes(site_profile()), start=started_by(real))
    dict(cases)["test_batch_invariant_libx264"]()


@pytest.mark.gpu
def test_batch_invariant_nvenc(
    workers: Callable[[str], RealWorkers], site_profile: Callable[..., ExecutionProfile]
) -> None:
    """The generated batch-invariance case on the real env, on the GPU, over videos of the encoder's minimum size."""
    real = workers("cuda")
    cases = batch_invariance_cases(REGISTRY, sizes=probed_sizes(site_profile()), start=started_by(real))
    dict(cases)["test_batch_invariant_nvenc"]()


def _load_1x() -> Any:  # noqa: ANN401 - the 1.x package at the mark, loaded under a name of its own
    if not MARK_1X:
        pytest.skip("SENSELAB_1X_STANDARDIZE names no 1.x checkout at the mark")
    package = Path(MARK_1X)
    spec = importlib.util.spec_from_file_location(
        "standardize_encoding_1x", package / "__init__.py", submodule_search_locations=[str(package)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "backend", [pytest.param("libx264", id="libx264"), pytest.param("nvenc", marks=pytest.mark.gpu)]
)
def test_member_standardize_video_encoding_parity(
    workers: Callable[[str], RealWorkers], tmp_path: Path, backend: str
) -> None:
    """1.x at the mark and this task, on the env's own `ffmpeg`, write the same bytes for every synthetic clip."""
    one = _load_1x()
    device, profile = ("cpu", "archival") if backend == "libx264" else ("cuda", "transient")
    real = workers(device)
    python = _python(backend, device, real)
    tools = _tools(python)
    sources = _clips(python, tmp_path / "in")
    ours = _run(real, backend, profile, sources, tmp_path / "out")
    for name, path in sources.items():
        former = one.standardize_video_encoding(
            path,
            tmp_path / "1x" / f"{name}.mp4",
            profile=profile,
            backend="libx264" if backend == "libx264" else "h264_nvenc",
            ffmpeg=tools.ffmpeg,
            ffprobe=tools.ffprobe,
        )
        assert former.ok, (name, former.provenance["check"])
        assert video_io.stamp(former.output_path).content == video_io.stamp(ours[name]).content, name
