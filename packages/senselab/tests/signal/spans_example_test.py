"""The talk-time part of the example of `signal.spans`, run as it is on its page."""

from pathlib import Path
from typing import Any

import pytest
from api_test import _this_interpreter
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl


@pytest.mark.contract
def test_the_example_gives_each_speaker_their_time_share_and_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SPEAKER_00 holds 0-6 s in 2 turns, SPEAKER_01 2-5 s and 6-8 s in 2 turns, SPEAKER_02 2-4 s in 1 turn.

    The per-speaker unions sum to 6 + 5 + 2 = 13 s, so the shares are 6/13, 5/13 and 2/13, and the largest is
    6/13. At least two speakers speak from 2 to 5 s, so the overlapped time is 3 s, not 13 - 8 = 5 s: the
    stretch from 2 to 4 s, when all three speak, is clock time once.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, REGISTRY, mit_lock_records))
    try:
        _pipeline, _, talk_time = CODE_EXAMPLES["signal.spans"].partition(
            "# Talk time by speaker, from the turns of `audio.diarize`, written out here."
        )
        assert talk_time.startswith("\n")
        names: dict[str, Any] = {}
        with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            exec("import senselab as sl\n" + talk_time, names)  # noqa: S102 - the text of our own page
    finally:
        use_packaged(previous)
    assert names["speech"] == {"SPEAKER_00": (6.0, 2), "SPEAKER_01": (5.0, 2), "SPEAKER_02": (2.0, 1)}
    assert names["share"] == pytest.approx({"SPEAKER_00": 6 / 13, "SPEAKER_01": 5 / 13, "SPEAKER_02": 2 / 13})
    assert names["largest_share"] == pytest.approx(6 / 13)
    assert names["overlapped_s"] == pytest.approx(3.0)
