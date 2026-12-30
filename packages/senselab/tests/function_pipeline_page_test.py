"""The code of the page on function pipelines (draft) runs as it stands, and gives what `pipelines/draft/` gives."""

import re
from pathlib import Path
from typing import Any

import pytest
from pipeline_fixture import every_step, names_heard, recording, stand_in
from senselab.pipelines.draft.clips import clips
from senselab.pipelines.draft.mask_all import mask_all
from senselab.pipelines.draft.masked_activity import masked_activity
from senselab.pipelines.draft.speech_pii import speech_pii
from senselab.pipelines.draft.voice_activity import voice_activity
from senselab_core.testing.synth_video import synth_video

__all__ = ["every_step", "names_heard", "stand_in"]
pytestmark = pytest.mark.contract
PAGE = Path(__file__).resolve().parents[3] / "specs/20261030-140022-senselab-2x-api/draft-pipeline-api.md"
SOUND = {"voice_activity": voice_activity, "clips": clips}
VIDEO = {"speech_pii": speech_pii, "masked_activity": masked_activity}


def _shown() -> dict[str, Any]:
    """Return the names the code of the page defines."""
    names: dict[str, Any] = {"__name__": "page"}
    for block in re.findall(r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL):
        exec(block, names)  # noqa: S102 - the page's own code
    return names


def _same(name: str, own: Any, given: object) -> None:  # noqa: ANN401
    """Compare the outputs of pipeline `name` of the page with those of `own`, by checksum."""
    page, file = _shown()[name](given), own(given)
    assert page.origins and {n: o.entry.checksum for n, o in page.origins.items()} == {
        n: o.entry.checksum for n, o in file.origins.items()
    }


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize("name", SOUND)
def test_a_pipeline_of_the_page_on_a_recording(name: str, tmp_path: Path) -> None:
    """Those that diarize."""
    _same(name, SOUND[name], recording(tmp_path / "talk.wav"))


@pytest.mark.usefixtures("every_step")
@pytest.mark.parametrize("name", VIDEO)
def test_a_pipeline_of_the_page_on_a_video(name: str, tmp_path: Path) -> None:
    """Those that mask the sound of a video."""
    _same(name, VIDEO[name], synth_video(tmp_path / "talk.avi", frames=4))


@pytest.mark.usefixtures("names_heard")
def test_the_page_masks_what_any_model_heard(tmp_path: Path) -> None:
    """`mask_all`, with the two models that the page names."""
    _same("mask_all", mask_all, recording(tmp_path / "talk.wav"))
