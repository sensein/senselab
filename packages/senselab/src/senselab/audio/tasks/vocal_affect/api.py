"""The task `audio.vocal_affect`."""

from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio

from senselab._api.declarations import ClassifyParams
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE


class VocalAffectParams(ClassifyParams):
    """Params of `audio.vocal_affect`: windows of `win_length_s` every `hop_length_s` inside each span."""

    win_length_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Window length in seconds, at most the model's longest input (12 s for the default model). "
        "None: windows of that length, tiling each span.",
        examples=[4.0],
    )


@task(
    name="audio.vocal_affect",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("audio", "spans"), property="clock_id"),),
    bounded_by_input=("win_length_s",),
    data_sources=(SLICE_SOURCE,),
)
class VocalAffect:
    """Score how a voice sounds in mono speech: `valence`, `arousal`, and `dominance`, one row per window.

    `spans` says where to look: any `Intervals` on the audio's clock, such as the turns of `audio.diarize`. Without it
    the whole recording is one span. Each span is windowed on its own, and its rows have its label; without `spans` the
    rows are labeled by their number. A span no longer than a window is one window, and a longer one ends in a full
    window that may overlap the one before. A span outside the audio is refused.

    The numbers are the model's own. It learned the average of raters' scores on a scale from 1 to 7, moved to 0 to 1:
    `valence` 0 very negative and 1 very positive, `arousal` 0 very calm and 1 very active, `dominance` 0 very weak and
    1 very strong. About 0.5 is the middle of the scale. A number can fall a little outside 0 to 1. A window shorter
    than 25 ms, or whose samples are all equal, has no sound to score, and its three values are missing (NaN).

    It does not look for a voice: noise or music gets numbers too. The numbers describe how a voice was heard by
    raters of other recordings; they do not measure what a person feels.

    Limit: on natural podcast speech, the model's card gives a concordance correlation (CCC) with the raters' average
    of 0.58 for `valence`, 0.41 for `arousal`, and 0.58 for `dominance` (test set 3 of the Odyssey 2024 challenge, from
    MSP-Podcast; https://huggingface.co/3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes). Raters agreed with each
    other only moderately: Krippendorff's alpha was 0.59, 0.61, and 0.58 on test set 3 of MSP-Podcast 2.0
    (https://arxiv.org/abs/2509.09791). Alpha and CCC are different measures. Not evaluated by senselab.

    Limit: trained on English podcasts, and not tested on other languages.

    Limit: no evidence for children under six years of age.

    Limit: do not read low values in speech affected by a speech or voice disorder as feelings. A sibling of this
    model, which names emotions, called 69 to 82 % of the less intelligible read speech of people with Parkinson's
    disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to 74 % of the more intelligible, against 4 % of
    the read speech of others (https://arxiv.org/abs/2504.16283).

    Limit: the model was trained on turns of about 3 to 11 seconds. Values of much shorter windows rest on less.
    """

    inputs = {"audio": Audio, "spans": Intervals | None}
    outputs = {"affect": Intervals}
    Params = VocalAffectParams
