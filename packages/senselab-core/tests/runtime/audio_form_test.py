"""The form of audio a backend takes, and the refusal of recordings in another at planning."""

import pytest
from senselab_core.kernel.dataset import InputManifest, ManifestRow
from senselab_core.runtime.audio_form import Form, OtherForm, Taken, refuse_other_forms
from senselab_core.runtime.call import GivenInput

pytestmark = pytest.mark.logic

MONO = Taken(name="audio", task="t.hear", backend="b", channels=1, rate=16000)


def _refuse(taken: Taken, **forms: Form | None) -> None:
    """Check records named and formed as `forms`; None is an input that is not audio."""
    identities = {name: f"content:{i:064x}" for i, name in enumerate(forms)}
    rows = tuple(ManifestRow(id=n, entities={}, inputs={"audio": identity}) for n, identity in identities.items())
    given = {identities[n]: GivenInput("input 'audio'", [], [], False, form) for n, form in forms.items()}
    refuse_other_forms([taken], InputManifest(rows=rows), given)


def test_the_refusal_counts_the_forms_and_names_the_steps() -> None:
    """Each other form is named once with its count and first record; the steps are those the forms need."""
    with pytest.raises(OtherForm) as refused:
        _refuse(MONO, a=(1, 16000.0), b=(2, 44100.0), c=(2, 44100.0), d=(1, 8000.0))
    assert str(refused.value) == (
        "t.hear (b) takes mono audio at 16000 Hz; 3 of 4 recordings have another form: 1 with 1 channel at 8000 Hz "
        "(such as 'd'), 2 with 2 channels at 44100 Hz (such as 'b'). Before it, use signal.channels with op=\"mean\", "
        'or op="select" if each channel holds one speaker, and signal.resample with target_rate=16000'
    )
    assert refused.value.forms == {(2, 44100.0): ["b", "c"], (1, 8000.0): ["d"]} and refused.value.total == 4
    with pytest.raises(OtherForm) as rate_only:
        _refuse(MONO, a=(1, 8000.0))
    assert "signal.channels" not in str(rate_only.value)


def test_what_a_backend_takes_is_not_refused() -> None:
    """A part that is None takes any value, and an input that is no audio is passed over."""
    _refuse(MONO, a=(1, 16000.0), b=None)
    _refuse(Taken("audio", "t", "b", channels=None, rate=None), a=(2, 44100.0), b=(1, 8000.0))
    _refuse(Taken("audio", "t", "b", channels=1, rate=None, rate_known=False), a=(1, 8000.0))
