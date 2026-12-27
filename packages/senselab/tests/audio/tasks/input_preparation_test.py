"""An audio model of transformers gets its input from the extractor of its own checkpoint."""

import ast
from pathlib import Path

import pytest

import senselab

TASKS = Path(senselab.__file__).parent / "audio" / "tasks"
PREPARES = ("FeatureExtractor", "Processor", "pipeline")
"""What prepares the input as the checkpoint's `preprocessor_config.json` says, by the end of its name."""


def _imported(source: str) -> set[str]:
    """Return the names `source` imports from `transformers` itself."""
    nodes = (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and n.module == "transformers")
    return {alias.name for n in nodes for alias in n.names}


def _unprepared(source: str) -> bool:
    names = _imported(source)
    loads = any(n.startswith("AutoModel") or "For" in n for n in names)
    return loads and not any(n.endswith(PREPARES) for n in names)


@pytest.mark.logic
def test_every_worker_that_loads_an_audio_model_loads_its_extractor() -> None:
    """The settings of a checkpoint, such as the scaling of a recording, are applied by its own extractor."""
    sources = {p: p.read_text("utf-8") for p in sorted(TASKS.rglob("*.py"))}
    assert sum(bool(_imported(s)) for s in sources.values()) >= 4
    assert [str(p.relative_to(TASKS)) for p, s in sources.items() if _unprepared(s)] == []


@pytest.mark.logic
def test_a_worker_that_feeds_a_model_itself_is_found() -> None:
    """Positive control: a model without an extractor."""
    assert _unprepared("from transformers import Wav2Vec2ForCTC")
    assert not _unprepared("from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC")
