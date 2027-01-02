"""What a user is told of the counts in the notes of a task's results."""

import pytest
from senselab.audio.tasks.embeddings.common import SHORTER_THAN_TRAINING
from senselab.audio.tasks.forced_alignment.common import CHANGED
from senselab.audio.tasks.segment_times import CROWDED, DOUBTFUL, UNHEARD, UNORDERED
from senselab.audio.tasks.speaker_diarization.pyannote import NOT_GROUPED, WINDOW_VOICES
from senselab.audio.tasks.speaker_diarization.sortformer import AT_SPEAKER_LIMIT, PERIOD_NOT_USED, SETTINGS_NOT_USED
from senselab.audio.tasks.speaker_roles.windows import VOICE_WITHOUT_SOUND
from senselab.audio.tasks.speech_to_text.whisper_frontend import CUT_OFF, FILLED_END, FILLED_START
from senselab.text.tasks.pii_spans.engine import TWO_CATEGORIES
from senselab.video.tasks.face_landmarks.mediapipe import OVER
from senselab_core.runtime.call import packaged

import senselab as sl


@pytest.mark.logic
@pytest.mark.parametrize(
    ("task", "count"),
    [
        ("audio.speech_to_text", CUT_OFF),
        ("audio.speech_to_text", FILLED_START),
        ("audio.speech_to_text", FILLED_END),
        *(("audio.speech_to_text", count) for count in (DOUBTFUL, CROWDED, UNORDERED, UNHEARD)),
        ("audio.align", CHANGED),
        ("audio.embeddings", SHORTER_THAN_TRAINING),
        ("audio.speaker_roles", VOICE_WITHOUT_SOUND),
        ("text.pii_spans", TWO_CATEGORIES),
        ("video.face_landmarks", OVER),
        *(("audio.diarize", count) for count in (WINDOW_VOICES, NOT_GROUPED, AT_SPEAKER_LIMIT)),
        *(("audio.diarize", count) for count in (SETTINGS_NOT_USED, PERIOD_NOT_USED)),
    ],
)
def test_a_count_that_only_some_results_have_is_declared(task: str, count: str) -> None:
    """The contract harness may meet no result with it."""
    spec = packaged().registry.spec(task)
    assert count in {**spec.reply_changes, **spec.other_counts}


@pytest.mark.logic
def test_the_page_of_a_task_says_what_each_of_its_counts_means() -> None:
    """Each declared count is in the limits of its task, those of a reply with where to read them."""
    specs = [spec for spec in packaged().registry.tasks() if spec.reply_changes or spec.other_counts]
    assert {spec.name for spec in specs if spec.reply_changes} == {
        "audio.describe",
        "audio.speech_to_text",
        "text.dialogue_acts",
        "video.describe_scene",
        "video.localize_events",
    }
    for spec in specs:
        limits = sl.describe(spec.name)["limits"]
        for where, counts in (("results.reply_notes", spec.reply_changes), ("senselab:validation", spec.other_counts)):
            said = [line for line in limits if where in line]
            assert all(any(f"`{name}`, {what}" in line for line in said) for name, what in counts.items())
