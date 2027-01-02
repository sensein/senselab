"""An audio model of transformers gets its input from the extractor of its own checkpoint."""

import ast
from pathlib import Path

import pytest

import senselab

AUDIO = Path(senselab.__file__).parent / "audio"
PREPARERS = ("FeatureExtractor", "Processor")
"""The classes that prepare the input as the checkpoint's `preprocessor_config.json` says, by the end of their name."""
WITHOUT = {
    "tasks/speech_to_text/crisperwhisper.py",
    "tasks/speaker_roles/vtc.py",
    "tasks/speaker_roles/whisper_child_adult.py",
    "tasks/vocal_affect/network.py",
    "tasks/voice_conversion/networks.py",
}
"""Files that import `transformers` and have no extractor of a checkpoint to apply.

The first reads a helper of a library that loads the model. The checkpoints of the others hold no extractor
(`vocal_affect` has its scaling in `config.json`; `voice_conversion` takes the samples as they are), and their outputs
were compared with those of the originals.
"""


def _uses_transformers(tree: ast.Module) -> bool:
    modules = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0]
    modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    return any(m.split(".")[0] == "transformers" for m in modules)


def _name(node: ast.expr) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _applies_a_preparer(tree: ast.Module) -> bool:
    """Say whether a `pipeline` is made, or a preparer is loaded and something is called with the `sampling_rate`."""
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    loaded = any(
        isinstance(n.func, ast.Attribute)
        and n.func.attr == "from_pretrained"
        and _name(n.func.value).endswith(PREPARERS)
        for n in calls
    )
    applied = any(k.arg == "sampling_rate" for n in calls for k in n.keywords)
    return any(_name(n.func) == "pipeline" for n in calls) or (loaded and applied)


def _unprepared(source: str) -> bool:
    tree = ast.parse(source)
    return _uses_transformers(tree) and not _applies_a_preparer(tree)


@pytest.mark.logic
def test_every_audio_file_that_uses_transformers_applies_an_extractor() -> None:
    """The settings of a checkpoint, such as the scaling of a recording, are applied by its own extractor."""
    found = {p.relative_to(AUDIO).as_posix() for p in AUDIO.rglob("*.py") if _unprepared(p.read_text("utf-8"))}
    assert found == WITHOUT


@pytest.mark.logic
@pytest.mark.parametrize(
    "source",
    [
        "from transformers import Wav2Vec2ForCTC",
        "from transformers import Wav2Vec2Model",
        "from transformers.models.whisper import WhisperModel",
        "import transformers",
        "from transformers import AutoProcessor, WhisperModel\np = AutoProcessor.from_pretrained('x')",
        "from transformers import AutoFeatureExtractor as E, AutoModel\nAutoModel.from_pretrained('x')(samples)",
    ],
)
def test_a_file_that_feeds_a_model_itself_is_found(source: str) -> None:
    """Positive control: no extractor, or one that is loaded and not applied."""
    assert _unprepared(source)


@pytest.mark.logic
@pytest.mark.parametrize(
    "source",
    [
        "from transformers import AutoProcessor\np = AutoProcessor.from_pretrained('x')\np(x, sampling_rate=16000)",
        "from transformers import pipeline\npipeline('asr')(samples)",
        "from senselab.audio.tasks.embeddings.transformers import load",
    ],
)
def test_a_file_that_applies_one_is_not(source: str) -> None:
    """Negative control: an extractor that is called, a pipeline, and a module of ours named like the library."""
    assert not _unprepared(source)
