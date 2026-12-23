"""Backend `vllm` of `text.pii_spans`: the catalogue's model served by `VllmServer` in the `vllm-server` env."""

from importlib import resources
from pathlib import Path

from senselab_core.kernel.declare import Env, ServerConfig, backend
from senselab_core.runtime.config import load_yaml

from senselab.text.tasks.pii_spans.engine import MODEL_ID
from senselab.text.tasks.pii_spans.vllm import WORKER_MODULE

SETTINGS_FILE = "pii_spans_vllm.yaml"
SETTINGS_FORMAT = "server-settings@3.0"


def server_config(source: Path | None = None) -> ServerConfig:
    """Return the server configuration in `source`, by default the packaged one.

    The settings carry `unbudgeted_bytes`, the memory held outside what vLLM is given, and `device_memory_bytes`, that
    and the file's weights, overhead and `kv_requests` requests of `max_model_len` tokens of KV cache.

    Raises:
        ValueError: if the file is not a `server-settings@3.0`; the message names the tag it has.
    """
    where = (
        source if source is not None else resources.files("senselab").joinpath("data", "server_settings", SETTINGS_FILE)
    )
    raw = load_yaml(where, SETTINGS_FILE)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{SETTINGS_FILE} is tagged {raw.get('format')!r}, not the {SETTINGS_FORMAT} this build reads")
    memory, settings = raw["memory"], raw["settings"]
    kv_bytes = memory["kv_requests"] * settings["max_model_len"] * memory["kv_bytes_per_token"]
    need = memory["weights_bytes"] + memory["overhead_bytes"] + kv_bytes + memory["unbudgeted_bytes"]
    return ServerConfig(
        settings={**settings, "device_memory_bytes": need, "unbudgeted_bytes": memory["unbudgeted_bytes"]}
    )


_CONFIG = server_config()


@backend(
    task="text.pii_spans",
    name="vllm",
    version="1",
    stack="vllm",
    env=Env.server("vllm-server"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    devices=("cuda",),
    load_stub={"stub": True, "device": "cpu"},
    server=_CONFIG,
    device_memory_bytes=_CONFIG.settings["device_memory_bytes"],
    batch_invariant=True,
    data_sources=(f"data/server_settings/{SETTINGS_FILE}",),
)
class Vllm:
    """The catalogue's language model answering the profile's prompt with greedy decoding; each item alone."""
