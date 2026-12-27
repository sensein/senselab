"""`scripts/check_offline_models.py`: what a traced run of a backend opened, against the models it declares."""

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.identity import ModelRef

ROOT = Path(__file__).resolve().parents[4]
COMMIT = "a" * 40


def _script() -> Any:  # noqa: ANN401
    spec = importlib.util.spec_from_file_location(
        "check_offline_models_under_test", ROOT / "scripts" / "check_offline_models.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _written(path: Path, content: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path.resolve()


@pytest.mark.logic
def test_a_trace_names_the_files_that_were_opened() -> None:
    """Each form of a line; a file that was not opened is not one, and a name without the suffix keeps the one asked."""
    lines = [
        '7 openat(AT_FDCWD</work>, "/hub/snapshots/x/model.safetensors", O_RDONLY|O_CLOEXEC) = 3</hub/blobs/12ab>',
        '7 open("/env/assets/w.pt", O_RDONLY) = 4</env/assets/w.pt>',
        "7 <... openat resumed>) = 5</env/late.onnx>",
        '7 openat(AT_FDCWD</work>, "/env/none.pt", O_RDONLY) = -1 ENOENT (No such file or directory)',
        '7 openat(AT_FDCWD</work>, "/etc/hosts", O_RDONLY) = 6</etc/hosts>',
    ]
    assert _script().opened(lines) == {
        Path("/hub/blobs/12ab"): ".safetensors",
        Path("/env/assets/w.pt"): ".pt",
        Path("/env/late.onnx"): ".onnx",
        Path("/etc/hosts"): "",
    }


@pytest.mark.logic
def test_a_run_is_judged_by_what_it_opened_of_what_is_declared(tmp_path: Path) -> None:
    """Weights of no declaration, and a declared model nothing was opened of, are told; the rest is not."""
    script, home, fresh = _script(), tmp_path / "home", tmp_path / "fresh"
    weights = hashlib.sha256(b"pitch").hexdigest()
    refs = [
        ModelRef(source="hf", id="o/m", ref=COMMIT),
        ModelRef(source="hf", id="o/idle", ref=COMMIT),
        ModelRef(source="url", id="https://example.org/e.pt", ref="b" * 64),
        ModelRef(source="package", id="p==1/p/w.pt", ref=weights),
    ]
    blob = _written(home / "hub/models--o--m/blobs/12ab")
    _written(home / "hub/models--o--idle/blobs/34cd")
    assert script.linked(refs, home, fresh) == [refs[2]]
    encoder = _written(home / f"senselab/{'b' * 64}.pt")
    fresh = tmp_path / "second"
    assert script.linked(refs, home, fresh) == []
    assert not (fresh / "hub/models--o--other").exists()
    pitch, hidden = _written(tmp_path / "env/w.pt", b"pitch"), _written(tmp_path / "env/hidden.pt", b"other")
    files = {blob: ".safetensors", encoder: ".pt", pitch: ".pt", hidden: ".pt", _written(tmp_path / "env/a.py"): ""}
    assert script.judged(files, refs, fresh) == {"undeclared": [str(hidden)], "not_opened": [f"o/idle@{COMMIT}"]}


@pytest.mark.contract
def test_every_backend_is_a_case_with_each_model_a_call_may_name() -> None:
    """A backend whose task has a default model and that takes none is one case too; an unknown label is refused."""
    script = _script()
    models = {(b.task, b.name, model) for _, b, model in script.cases([])}
    assert ("audio.voice_features", "praat", None) in models
    assert {m for t, n, m in models if n == "qwen-asr"} == {"Qwen/Qwen3-ASR-1.7B", "drivendata/pasketti-word"}
    with pytest.raises(SystemExit, match="no backend nothing"):
        list(script.cases(["nothing"]))
