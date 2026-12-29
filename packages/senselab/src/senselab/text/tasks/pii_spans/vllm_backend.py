"""Backend `vllm` of `text.pii_spans`: the catalogue's model served by `VllmServer` in the `vllm-server` env."""

from collections.abc import Callable
from importlib import resources
from importlib.resources.abc import Traversable

from senselab_core.kernel.declare import BackendParams, Env, ServerConfig, backend
from senselab_core.kernel.variations import Variation
from senselab_core.runtime.config import load_yaml

from senselab.text.tasks.pii_spans.engine import MODEL_ID
from senselab.text.tasks.pii_spans.vllm import WORKER_MODULE

SETTINGS_FILE = "pii_spans_vllm.yaml"
SETTINGS_FORMAT = "server-settings@3.0"


def server_config(source: Traversable | None = None) -> ServerConfig:
    """Return the server configuration in `source`, by default the packaged one of `text.pii_spans`.

    The settings carry `unbudgeted_bytes`, the memory held outside what vLLM is given, and `device_memory_bytes`, that
    and the file's weights, overhead and `kv_requests` requests of `max_model_len` tokens of KV cache.

    Raises:
        ValueError: if the file is not a `server-settings@3.0`; the message names the tag it has.
    """
    where = (
        source if source is not None else resources.files("senselab").joinpath("data", "server_settings", SETTINGS_FILE)
    )
    raw = load_yaml(where, where.name)
    if raw.get("format") != SETTINGS_FORMAT:
        raise ValueError(f"{where.name} is tagged {raw.get('format')!r}, not the {SETTINGS_FORMAT} this build reads")
    memory, settings = raw["memory"], raw["settings"]
    kv_bytes = memory["kv_requests"] * settings["max_model_len"] * memory["kv_bytes_per_token"]
    need = memory["weights_bytes"] + memory["overhead_bytes"] + kv_bytes + memory["unbudgeted_bytes"]
    return ServerConfig(
        settings={**settings, "device_memory_bytes": need, "unbudgeted_bytes": memory["unbudgeted_bytes"]}
    )


def served_backend(  # noqa: PLR0913 - what differs between the tasks the model serves
    task: str,
    worker: str,
    *,
    name: str = "vllm",
    version: str = "2",
    env: str = "vllm-server",
    model: str = MODEL_ID,
    server: ServerConfig | None = None,
    params: type[BackendParams] = BackendParams,
    data_sources: tuple[str, ...] = (),
    batch_invariant: bool = True,
    varies: tuple[Variation, ...] = (),
) -> Callable[[type], type]:
    """Return the decorator that declares backend `name` of `task`: the served `model`, asked by the module `worker`.

    `server` is the server's configuration, by default that of `text.pii_spans`, and `env` its env. One that is not
    `batch_invariant` is never batched by the pool: it is sent one item per request.
    """
    config = server or server_config()
    return backend(
        task=task,
        name=name,
        version=version,
        stack="vllm",
        env=Env.server(env),
        models=(model,),
        params=params,
        worker=worker,
        devices=("cuda",),
        varies=varies,
        precision={"cuda": config.settings["dtype"]},
        recorded_precision=True,
        load_stub={"stub": True, "device": "cpu"},
        server=config,
        device_memory_bytes=config.settings["device_memory_bytes"],
        batch_invariant=batch_invariant,
        output_affecting=() if batch_invariant else ("batch_formation",),
        data_sources=(f"data/server_settings/{SETTINGS_FILE}", *data_sources),
    )


@served_backend("text.pii_spans", WORKER_MODULE)
class Vllm:
    """The catalogue's language model answering the profile's prompt with greedy decoding; each item alone."""
