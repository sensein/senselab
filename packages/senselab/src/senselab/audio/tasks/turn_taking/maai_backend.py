"""The task `audio.turn_taking` and its backend `maai`, MaAI in its locked isolated env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env, TaskParams, backend, task
from senselab_core.kernel.languages import LANGUAGE_FORMS, LanguageCode
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.turn_taking.maai import (
    BACKCHANNEL_MODEL,
    DEFAULT_CHECKPOINT,
    ENCODER,
    EXPECTED_RATE,
    MIN_INPUT_NS,
    MODEL_ID,
    SPEAKERS,
    WORKER_MODULE,
    Checkpoint,
)

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "maai.py"),
    "senselab.audio.tasks.classify.common": str(_HERE.parent / "classify" / "common.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    "senselab.stand_ins": str(_HERE.parents[2] / "stand_ins.py"),
    "senselab.url_files": str(_HERE.parents[2] / "url_files.py"),
}


class TurnTakingParams(TaskParams):
    """Params of `audio.turn_taking`: the `language` spoken, and whether to predict `backchannel`s."""

    language: LanguageCode | None = Field(
        default=None,
        description=(
            f"The language the two speak: {LANGUAGE_FORMS}. One the model is not for is refused; with none given, "
            "the result says which was assumed."
        ),
        examples=["en"],
    )
    backchannel: bool = Field(
        default=True,
        description="Also predict each speaker's backchannels, as the columns `p_bc.<speaker>`; false saves two of "
        "the three model passes.",
        examples=[False],
    )


@task(
    name="audio.turn_taking",
    version="1",
    kind="transform",
    input_forms={"audio": "senselab.audio.tasks.turn_taking.forms:two_speakers"},
)
class TurnTaking:
    """Project who holds the floor next from two speakers' audio, one speaker per channel, named by its channel.

    `frames` has a row per model frame. A row's values use only audio up to the row's end. For each speaker, in
    channel order: `p_now.<speaker>` and `p_future.<speaker>`, the share of the projected voice activity that is
    theirs 0 to 0.6 s and 0.6 to 2 s after the row's end (the two speakers' shares sum to 1); `vad.<speaker>`, the
    probability that they are speaking; and `p_bc.<speaker>`, the probability that they give a backchannel now while
    the other speaks. Audio after the last whole frame has no row.
    """

    inputs = {"audio": Audio}
    outputs = {"frames": Intervals}
    Params = TurnTakingParams


class MaaiParams(BackendParams):
    """Backend params of `maai`."""

    checkpoint: Checkpoint = Field(
        default=DEFAULT_CHECKPOINT,
        description="Which weights of the projection model: `multi-condition` was trained with noise and gain changes "
        "added, `standard` without.",
    )


@backend(
    task="audio.turn_taking",
    name="maai",
    version="1",
    audio_channels=SPEAKERS,
    audio_rate=EXPECTED_RATE,
    stack="maai",
    env=Env.isolated("maai"),
    models=(MODEL_ID,),
    companions=(
        Companion(role=BACKCHANNEL_MODEL, model="maai-kyoto/vap_bc_en@3ff203ce14de279045eb1b145a1dd24caa8f1c9d"),
        Companion(
            role=ENCODER,
            model="url:https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt"
            "#sha256=d0f474de968c7243c20f43dee1626681618f2f150d3e638e82b79e22563b17f1",
        ),
    ),
    params=MaaiParams,
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    **ISOLATED_CUDA_CPU,
)
class Maai:
    """MaAI's streaming models at 10 frames per second with 20 s of context, run over the whole recording.

    On the CPU its three passes run at once, each on one thread in a process with models of its own, up to the threads
    torch would use (`OMP_NUM_THREADS`, else the CPUs). On a GPU they run in turn, which for now is no faster than
    a CPU with 8 cores. The whole recording is read into memory, so memory grows with its length; the models' own state
    does not.

    The models were trained on English conversations. Audio said to be in another language is refused; when
    no language is given, the result records that English was assumed.
    """
