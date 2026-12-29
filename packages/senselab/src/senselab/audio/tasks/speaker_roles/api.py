"""The task `audio.speaker_roles`."""

from senselab_core.kernel.declare import task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio


@task(
    name="audio.speaker_roles",
    version="1",
    kind="transform",
    other_counts={"voice_without_sound": "stretches where a voice was heard and all samples are 0"},
)
class SpeakerRoles:
    """Find when a child and when an adult is heard in mono speech: a voice type for each span, and never who it is.

    `spans` has the model's own labels, and `roles` has the same speech as `child` and `adult`. With
    `whisper-child-adult`, `both` becomes one row of each. With `vtc`, `KCHI` (the child who wears the recorder) and
    `OCH` (another child) become `child`, and `MAL` (a man) and `FEM` (a woman) become `adult`. Rows are ordered by
    start, and rows of different labels overlap where people speak at once. The column `score` is the mean, over the
    frames of the span, of the model's score for the label. It is not calibrated.

    A label is a voice type, not a person: two children are both `child`, and a role cannot be used as the name of a
    speaker. Use `audio.diarize` to tell speakers apart.
    """

    inputs = {"audio": Audio}
    outputs = {"spans": Intervals, "roles": Intervals}
