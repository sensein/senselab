"""Backend `transformers` of `audio.classify`: a transformers audio classifier in the host env."""

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.classify.transformers import (
    AST_MODEL,
    EMOTION_MODEL,
    MIN_INPUT_NS,
    WORKER_MODULE,
    TransformersParams,
)
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE


@backend(
    task="audio.classify",
    name="transformers",
    version="1",
    stack="transformers",
    env=Env.host(),
    models=(AST_MODEL, EMOTION_MODEL),
    params=TransformersParams,
    worker=WORKER_MODULE,
    devices=("cuda", "cpu"),
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    min_input_ns=MIN_INPUT_NS,
    requirements=("transformers>=5.8", "torch>=2.4", "numpy"),
    data_sources=(SLICE_SOURCE,),
)
class Transformers:
    """A transformers audio classifier over the pinned catalogue model it is called with; windows are scored alone."""
