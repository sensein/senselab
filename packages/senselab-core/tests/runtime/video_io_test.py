"""Opening a video file: its stamp, the check of it, and the prober that reads its streams."""

import io
import os
import subprocess
from pathlib import Path
from typing import BinaryIO

import pytest
from senselab_core.kernel.media import AudioStream, Video, VideoStream
from senselab_core.kernel.signals import StaleSource, UndecodableSource
from senselab_core.runtime import stamping, video_io
from senselab_core.testing.synth_video import avi_streams, synth_video, write_avi
from senselab_worker import container

pytestmark = pytest.mark.logic

CHUNK = 256
"""A chunk size far below the file's, so a stamp has many chunks."""


def _stamped(path: Path) -> Video:
    """Return `path`'s video as `open_video` builds it, its streams those the writer wrote."""
    taken, streams = video_io.stamp(path, lambda _file: avi_streams(6), chunk_size=CHUNK)
    return Video.from_stamp(str(path), taken, streams)


def _rewrite_in_place(path: Path, at: int) -> None:
    """Flip one byte of `path`, keeping its size, mtime and inode as `cp -p` of an edited copy does."""
    data = bytearray(path.read_bytes())
    data[at] ^= 0xFF
    edited = path.with_suffix(".edited")
    edited.write_bytes(bytes(data))
    st = path.stat()
    os.utime(edited, ns=(st.st_atime_ns, st.st_mtime_ns))
    subprocess.run(["cp", "-p", str(edited), str(path)], check=True, timeout=30)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns, after.st_ino) == (st.st_size, st.st_mtime_ns, st.st_ino)


def test_video_stamp_detects_rewrite(tmp_path: Path) -> None:
    """A rewrite that keeps size, mtime and inode is caught.

    By the ctime of a stamp this process took, and by the chunk digests of one it did not.
    """
    path = write_avi(tmp_path / "a.avi", frames=6)
    video = _stamped(path)
    video_io.check(video.stamp, path)
    _rewrite_in_place(path, video.stamp.size // 2)
    with pytest.raises(StaleSource, match="changed since it was opened"):
        video_io.check(video.stamp, path)
    stamping.VERIFIED.clear()
    with pytest.raises(StaleSource, match="changed since it was opened"):
        video_io.check(video.stamp, path)


def test_a_stamp_of_another_process_is_checked_by_content(tmp_path: Path) -> None:
    """With no memo of the stamp, an unchanged file passes by its chunk digests and is then remembered."""
    path = write_avi(tmp_path / "a.avi", frames=6)
    video = _stamped(path)
    stamping.VERIFIED.clear()
    video_io.check(video.stamp, path)
    assert stamping.checked_by_stat(video.stamp, path)


def test_a_file_of_other_size_is_stale(tmp_path: Path) -> None:
    """A file replaced by a longer one fails the check."""
    path = write_avi(tmp_path / "a.avi", frames=6)
    video = _stamped(path)
    stamping.VERIFIED.clear()
    write_avi(path, frames=7)
    with pytest.raises(StaleSource):
        video_io.check(video.stamp, path)


def test_the_prober_reads_the_file_from_its_start(tmp_path: Path) -> None:
    """The prober is given the open file at position zero, and the stamp's header is the digest of what it returned."""
    path = write_avi(tmp_path / "a.avi", frames=6)
    seen: list[bytes] = []

    def prober(file: BinaryIO) -> tuple[VideoStream | AudioStream, ...]:
        seen.append(file.read(4))
        return avi_streams(6)

    video = video_io.open_video(path, prober)
    assert seen == [b"RIFF"] and video.streams == avi_streams(6) and video.source == str(path)


def test_a_file_the_prober_refuses_is_undecodable(tmp_path: Path) -> None:
    """The prober's refusal is the caller's `UndecodableSource`."""
    path = tmp_path / "a.txt"
    path.write_text("not a container")

    def refuse(file: BinaryIO) -> tuple[VideoStream | AudioStream, ...]:
        raise UndecodableSource("no")

    with pytest.raises(UndecodableSource):
        video_io.open_video(path, refuse)


def test_the_default_prober_maps_a_container_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyAV's `NotAContainer` becomes `UndecodableSource`; a missing `av` stays a `ModuleNotFoundError`."""

    def not_a_container(file: BinaryIO) -> list[dict[str, object]]:
        raise container.NotAContainer("no")

    monkeypatch.setattr(container, "probe", not_a_container)
    with pytest.raises(UndecodableSource):
        video_io.probe_streams(io.BytesIO(b""))

    def no_av(file: BinaryIO) -> list[dict[str, object]]:
        raise ModuleNotFoundError("av")

    monkeypatch.setattr(container, "probe", no_av)
    with pytest.raises(ModuleNotFoundError):
        video_io.probe_streams(io.BytesIO(b""))


def test_the_default_prober_builds_the_stream_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe's plain streams become `VideoStream` and `AudioStream` by their kind."""
    plain = [s.model_dump() for s in avi_streams(6)]
    monkeypatch.setattr(container, "probe", lambda file: plain)
    assert video_io.probe_streams(io.BytesIO(b"")) == avi_streams(6)


def test_the_decoder_names_pyav_and_its_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decoder is `pyav` and the installed version, or `pyav` alone when `av` is not installed."""
    monkeypatch.setattr(container, "library_version", lambda: "19.1.0")
    assert video_io.decoder() == "pyav 19.1.0"
    monkeypatch.setattr(container, "library_version", lambda: None)
    assert video_io.decoder() == "pyav"


def test_synth_video_is_deterministic(tmp_path: Path) -> None:
    """The same frames and seed write the same bytes; another seed writes other bytes."""
    a = synth_video(tmp_path / "a.avi", frames=4)
    b = synth_video(tmp_path / "b.avi", frames=4)
    c = synth_video(tmp_path / "c.avi", frames=4, seed=1)
    assert a.identity == b.identity != c.identity
