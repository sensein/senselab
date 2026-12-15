"""Backend `transformers` of `audio.embeddings`: a transformers audio encoder in the host env."""

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.embeddings.transformers import MIN_INPUT_NS, WAV2VEC2_MODEL, WHISPER_MODEL, WORKER_MODULE


@backend(
    task="audio.embeddings",
    name="transformers",
    version="1",
    stack="transformers",
    env=Env.host(),
    models=(WAV2VEC2_MODEL, WHISPER_MODEL),
    worker=WORKER_MODULE,
    devices=("cuda", "cpu"),
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    min_input_ns=MIN_INPUT_NS,
    requirements=("transformers>=5.8", "torch>=2.4", "numpy"),
)
class Transformers:
    """A transformers audio encoder over the pinned catalogue model it is called with; each item is encoded alone."""
