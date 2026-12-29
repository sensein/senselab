"""Backend `vllm` of `text.dialogue_acts`: the catalogue's language model served in the `vllm-server` env."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.variations import Variation

from senselab.text.tasks.conversation.dialogue_acts import ACT_SETTINGS, SOURCES
from senselab.text.tasks.conversation.dialogue_acts_vllm import WORKER_MODULE
from senselab.text.tasks.pii_spans.vllm_backend import served_backend


class VllmParams(BackendParams):
    """Params of the backend `vllm`: how much of the conversation one request holds."""

    utterances_per_request: int = Field(
        default=ACT_SETTINGS["utterances_per_request"], ge=1, description="Utterances labeled in one request."
    )
    context_utterances: int = Field(
        default=ACT_SETTINGS["context_utterances"], ge=0, description="Earlier utterances shown before them."
    )


@served_backend(
    "text.dialogue_acts",
    WORKER_MODULE,
    params=VllmParams,
    data_sources=SOURCES,
    batch_invariant=False,
    varies=(Variation(on="cuda"),),
)
class Vllm:
    """The catalogue's language model labelling utterances with greedy decoding, one conversation per request."""
