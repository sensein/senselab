"""The caller's env needs no `av`: a path becomes a `multimodal.demux` call with `av` unimportable."""

import subprocess
import sys
from pathlib import Path

import pytest
from senselab_core.testing.synth_video import write_avi

pytestmark = pytest.mark.logic


def test_a_demux_call_is_built_with_av_unimportable(tmp_path: Path) -> None:
    """A video path becomes a validated `multimodal.demux` call on a host where importing `av` fails.

    The streams are read by the worker in its env; an import of `av` on the host would fail this call.
    """
    path = write_avi(tmp_path / "a.avi", frames=3)
    code = "\n".join(
        [
            "import sys",
            "sys.modules['av'] = None",
            "import senselab as sl",
            f"call = sl.multimodal.Demux().call(video={str(path)!r})",
            "assert call is not None",
        ]
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
