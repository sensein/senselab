"""The task `audio.vocal_affect`."""

from importlib import resources

from pydantic import Field, model_validator
from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.config import load_yaml

from senselab._api.declarations import ClassifyParams
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE

SETTINGS_FILE = "audio/data/vocal_affect.yaml"
SETTINGS = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), "vocal_affect.yaml")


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
    min_length_s: float = Field(
        default=SETTINGS["min_length_s"],
        ge=0,
        allow_inf_nan=False,
        description="A window shorter than this, in seconds, gets missing values: the shorter the window, the further "
        "its values are from those of the whole utterance.",
        examples=[0.5],
    )

    @model_validator(mode="after")
    def _windows_can_have_values(self) -> "VocalAffectParams":
        if self.win_length_s is not None and self.win_length_s < self.min_length_s:
            raise ValueError(f"win_length_s {self.win_length_s} is under min_length_s {self.min_length_s}; lower both")
        return self


@task(
    name="audio.vocal_affect",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("audio", "spans"), property="clock_id"),),
    bounded_by_input=("win_length_s",),
    input_forms={"spans": "senselab.audio.tasks.vocal_affect.forms:inside"},
    data_sources=(SLICE_SOURCE, SETTINGS_FILE),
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
    than `min_length_s` (1 second unless set) or than 25 milliseconds, or whose samples are all equal, has missing
    values (NaN).

    The default model is refused until you allow it: its card gives MIT, but it was trained on MSP-Podcast, whose
    academic agreement allows non-commercial research only. To allow it:
    `allowed = {"3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}`, then
    `sl.use(config=sl.RunConfig(licenses=sl.LicensePolicy(accept=allowed)))`.

    It does not look for a voice: noise or music gets numbers too. The numbers describe how a voice was heard by
    raters of other recordings; they do not measure what a person feels.

    Limit: on natural podcast speech (test set 3 of the Odyssey 2024 challenge, from MSP-Podcast), the authors give a
    concordance correlation (CCC) with the raters' average of 0.577 for `valence`, 0.577 for `arousal`, and 0.405 for
    `dominance` (multi-task model;
    https://github.com/MSP-UTD/MSP-Podcast_Challenge/blob/main/Baseline_Model.pdf). The column labels of the model's
    card give `arousal` and `dominance` the other way round. Raters agreed with each other only moderately:
    Krippendorff's alpha was 0.59, 0.61, and 0.58 on test set 3 of MSP-Podcast 2.0
    (https://arxiv.org/abs/2509.09791). Alpha and CCC are different measures. Not evaluated by senselab.

    Limit: trained on English podcasts, and not tested on other languages.

    Limit: tried on no children.

    Limit: do not read low values in speech affected by a speech or voice disorder as feelings. A sibling of this
    model, which names emotions, called 69 to 82 % of the less intelligible read speech of people with Parkinson's
    disease, cerebral palsy, ALS, or similar conditions "sad", and 49 to 74 % of the more intelligible, against 4 % of
    the read speech of others (https://arxiv.org/abs/2504.16283).

    Limit: the model was trained on turns of about 3 to 11 seconds. On 614 utterances of read English of 10 seconds
    or more (LibriSpeech), the values of a piece of 1 second were off from those of the utterance's first 12 seconds
    by 0.06 to 0.07 in the mean, of a piece of 0.5 seconds by 0.07 to 0.08, of a piece of 2.75 seconds by 0.03 to
    0.05; two utterances differ by about 0.1. A piece of 25 milliseconds gave numbers far outside 0 to 1.
    """

    inputs = {"audio": Audio, "spans": Intervals | None}
    outputs = {"affect": Intervals}
    Params = VocalAffectParams
