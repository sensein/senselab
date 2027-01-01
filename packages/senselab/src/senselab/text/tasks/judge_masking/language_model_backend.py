"""Backend `vllm` of `text.judge_masking`: a served language model."""

from importlib import resources

from senselab_core.kernel.variations import Variation

from senselab.text.tasks.judge_masking.language_model import WORKER_MODULE
from senselab.text.tasks.judge_masking.params import VllmParams
from senselab.text.tasks.judge_masking.settings import SETTINGS_SOURCE
from senselab.text.tasks.pii_spans.vllm_backend import served_backend, server_config

VLLM_SERVER = "data/server_settings/judge_masking_vllm.yaml"


@served_backend(
    "text.judge_masking",
    WORKER_MODULE,
    version="1",
    server=server_config(resources.files("senselab").joinpath(VLLM_SERVER)),
    params=VllmParams,
    data_sources=(SETTINGS_SOURCE, VLLM_SERVER),
    varies=(Variation(on="cuda"),),
)
class Vllm:
    """The catalogue's language model asked for a list of what is left; each text alone."""
