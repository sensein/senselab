"""Backend `silero` of `audio.speech_probability`: Silero VAD as an ONNX file, on the CPU."""

from pathlib import Path

from senselab_core.kernel.declare import Env, backend

from senselab.audio.tasks.speech_probability.silero import EXPECTED_RATE, WORKER_MODULE

_COMMIT = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"
MODEL_ID = f"https://raw.githubusercontent.com/snakers4/silero-vad/{_COMMIT}/src/silero_vad/data/silero_vad.onnx"
"""The file at a URL with its commit (release v6.3)."""
_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    WORKER_MODULE: str(_HERE / "silero.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    "senselab.url_files": str(_HERE.parents[2] / "url_files.py"),
    "senselab.url_weights": str(_HERE.parents[2] / "url_weights.py"),
}


@backend(
    task="audio.speech_probability",
    name="silero",
    version="1",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="onnxruntime",
    env=Env.isolated("body-pose"),
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    load_stub={"stub": True, "device": "cpu"},
    devices=("cpu",),
    precision={"cpu": "float32"},
    batch_invariant=True,
)
class Silero:
    """Silero VAD over the pinned catalogue file it is called with, in the body-pose env, which holds ONNX Runtime."""
