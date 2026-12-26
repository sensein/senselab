"""Backend `transformers` of `text.pii_spans`: a pinned instruction-tuned language model in its locked isolated env."""

from importlib import resources
from pathlib import Path

from senselab_core.kernel.declare import Env, backend
from senselab_core.runtime.config import load_yaml

from senselab.text.tasks.pii_spans.transformers import MODEL_ID, WORKER_MODULE

MEMORY_FILE = "pii_spans_transformers.yaml"
MEMORY_FORMAT = "device-memory@1.0"


def device_memory_bytes() -> int:
    """Return the device memory the backend was measured to hold, in bytes, from the packaged file.

    Raises:
        ValueError: if the file is not a `device-memory@1.0`; the message names the tag it has.
    """
    raw = load_yaml(resources.files("senselab").joinpath("data", "device_memory", MEMORY_FILE), MEMORY_FILE)
    if raw.get("format") != MEMORY_FORMAT:
        raise ValueError(f"{MEMORY_FILE} is tagged {raw.get('format')!r}, not the {MEMORY_FORMAT} this build reads")
    return int(raw["device_memory_bytes"])


_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "transformers.py"),
    "senselab.text.tasks.pii_spans.engine": str(_HERE / "engine.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
}


@backend(
    task="text.pii_spans",
    name="transformers",
    version="1",
    stack="transformers",
    env=Env.isolated("pii-spans"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    devices=("cuda",),
    precision={"cuda": "bfloat16"},
    recorded_precision=True,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    device_memory_bytes=device_memory_bytes(),
    data_sources=(f"data/device_memory/{MEMORY_FILE}",),
)
class Transformers:
    """The catalogue's language model answering the profile's prompt with greedy decoding; each item alone."""
