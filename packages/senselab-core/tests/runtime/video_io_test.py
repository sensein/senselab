"""Opening a video file: its stamp, the check of it, and that the host needs no container library."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import StaleSource
from senselab_core.runtime import stamping, video_io
from senselab_core.testing.synth_video import synth_video, write_avi

pytestmark = pytest.mark.logic

CHUNK = 256
"""A chunk size far below the file's, so a stamp has many chunks."""


def _stamped(path: Path) -> Video:
    """Return `path`'s video with a stamp on a small chunk size."""
    return Video.from_stamp(str(path), video_io.stamp(path, chunk_size=CHUNK))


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


def test_open_video_makes_the_path_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative path is kept as an absolute one, since a worker starts in another directory."""
    write_avi(tmp_path / "a.avi", frames=3)
    monkeypatch.chdir(tmp_path)
    video = video_io.open_video("a.avi")
    assert video.source == str(tmp_path / "a.avi") and Path(video.source).is_absolute()


def test_the_host_needs_no_av(tmp_path: Path) -> None:
    """With `av` unimportable, a path binds as a video, becomes a task call and has a wire form.

    The streams are read by the worker in its env; an import of `av` on the host would fail this call.
    """
    path = write_avi(tmp_path / "a.avi", frames=3)
    code = "\n".join(
        [
            "import sys",
            "sys.modules['av'] = None",
            "import senselab as sl",
            "from senselab_core.kernel.wire import wire_form",
            "from senselab_core.runtime.call import bind_input",
            f"identity, video, decoder = bind_input('video', 'Video', {str(path)!r})",
            "assert decoder is None and wire_form(video)['format'] == 'video@1.0'",
            f"sl.multimodal.Demux().call(video={str(path)!r})",
        ]
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]


def test_synth_video_is_deterministic(tmp_path: Path) -> None:
    """The same frames and seed write the same bytes; another seed writes other bytes."""
    a = synth_video(tmp_path / "a.avi", frames=4)
    b = synth_video(tmp_path / "b.avi", frames=4)
    c = synth_video(tmp_path / "c.avi", frames=4, seed=1)
    assert a.identity == b.identity != c.identity
