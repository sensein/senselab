"""What a user is told when `audio.speaker_roles` hears a voice where a recording is muted."""

from pathlib import Path

import numpy
import pytest
from packaged_stub_fixture import hosting
from senselab._api import voices_in_silence
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.testing.pools import served

import senselab as sl

pytestmark = pytest.mark.logic

TASK = "audio.speaker_roles"
RATE = 16_000


def _audio(muted: bool) -> Audio:
    samples = numpy.full((1, 25 * RATE), 0.1, dtype=numpy.float32)
    if muted:
        samples[:, 10 * RATE : 20 * RATE] = 0
    return Audio.from_array(samples, RATE)


def _said(caplog: pytest.LogCaptureFixture) -> list[str]:
    found = [r.getMessage() for r in caplog.records if "samples are all 0" in r.getMessage()]
    caplog.clear()
    return found


def test_a_run_and_a_call_say_once_where_a_voice_was_heard_in_a_muted_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The line names the recording and the time; a recording with sound throughout is not named."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    records = sl.Dataset.from_mapping({"p01": {"audio": _audio(muted=True)}, "p02": {"audio": _audio(muted=False)}})
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "vtc"]
    with (
        hosting(REGISTRY.spec(TASK), backend),
        served(tmp_path / "pool") as (session, _),
        sl.use(pool=session, execution=session.profile),
    ):
        sl.run(sl.audio.SpeakerRoles(), records)
        [run] = _said(caplog)
        sl.audio.speaker_roles(_audio(muted=True))
        [call] = _said(caplog)
        sl.audio.speaker_roles(_audio(muted=False))
        assert not _said(caplog)
    assert "p01: 10.0 to 20.0 s" in run and "p02" not in run
    assert "this recording: 10.0 to 20.0 s" in call


def test_the_line_names_the_first_places_and_how_many_more() -> None:
    """Times are seconds from the start of the recording."""
    places = [("a", 10**9 * k, 10**9 * k + 5 * 10**8) for k in range(7)]
    assert voices_in_silence.named(places[:2]) == "a: 0.0 to 0.5 s; a: 1.0 to 1.5 s"
    assert voices_in_silence.named(places).endswith("a: 4.0 to 4.5 s; and 2 more")
