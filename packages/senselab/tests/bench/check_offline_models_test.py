"""`scripts/check_offline_models.py`: what a traced run of a backend opened, against the models it declares."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.identity import ModelRef
from senselab_core.runtime.launch import launch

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
        '7 openat(AT_FDCWD</work>, "/tmp/w.ckpt", O_RDONLY) = 3</tmp/w.ckpt>(deleted)',
        '7 openat(AT_FDCWD</work>, "/env/none.pt", O_RDONLY) = -1 ENOENT (No such file or directory)',
        '7 openat(AT_FDCWD</work>, "/env/site-packages/paths.pth", O_RDONLY) = 3</env/site-packages/paths.pth>',
        '7 openat(AT_FDCWD</work>, "/tmp/senselab-arrays-a/b.npy", O_RDONLY) = 3</tmp/senselab-arrays-a/b.npy>',
        '7 openat(AT_FDCWD</work>, "/etc/hosts", O_RDONLY) = 6</etc/hosts>',
    ]
    assert _script().opened(lines) == {
        Path("/hub/blobs/12ab"): ".safetensors",
        Path("/env/assets/w.pt"): ".pt",
        Path("/env/late.onnx"): ".onnx",
        Path("/tmp/w.ckpt"): ".ckpt",
        Path("/env/site-packages/paths.pth"): "",
        Path("/tmp/senselab-arrays-a/b.npy"): "",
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
    blob = _written(home / "hub/blobs/12/12ab")
    shown = home / f"hub/models--o--m/snapshots/{COMMIT}/model.safetensors"
    shown.parent.mkdir(parents=True)
    shown.symlink_to(blob)
    other = _written(home / "hub/models--o--m/snapshots/main/model.bin")
    _written(home / "hub/models--o--idle/blobs/34cd")
    assert script.linked(refs, home, fresh / "hf") == [refs[2]]
    encoder = _written(home / f"senselab/{'b' * 64}.pt")
    fresh = tmp_path / "second"
    assert script.linked(refs, home, fresh / "hf") == []
    assert not (fresh / "hf/hub/models--o--other").exists()
    pitch, hidden = _written(tmp_path / "env/w.pt", b"pitch"), _written(tmp_path / "env/hidden.pt", b"other")
    env = tmp_path / "env/lib"
    large, gone = _written(env / "ner/model", bytes(script.LARGE_BYTES)), tmp_path.resolve() / "x.ckpt"
    made, cached = fresh.resolve() / "tmp/a/w.ckpt", _written(fresh / "list", bytes(script.LARGE_BYTES))
    files = {blob: ".safetensors", encoder: ".pt", pitch: ".pt", hidden: ".pt", gone: ".ckpt", made: ".ckpt"}
    tree = _written(home / f"hub/models--o--m/trees/{COMMIT}.json", bytes(script.LARGE_BYTES))
    files |= {tree: "", other: ".bin", _written(env / "tool", b"\x7fELF" + bytes(script.LARGE_BYTES)): ""}
    files |= {
        large: "",
        cached: "",
        _written(env / "small", b"s"): "",
        _written(env / "p.dist-info/RECORD", bytes(script.LARGE_BYTES)): "",
    }
    files |= {_written(env / "lib.so.6", bytes(script.LARGE_BYTES)): "", Path("/usr/lib/locale/archive"): ""}
    assert script.judged(files, refs, fresh) == {
        "undeclared": [str(hidden), str(other), f"{gone} (deleted since)"],
        "not_opened": [f"o/idle@{COMMIT}"],
        "made": ["new home: tmp/a/w.ckpt"],
        "large": {str(large): script.LARGE_BYTES, "new home: list": script.LARGE_BYTES},
    }


@pytest.mark.logic
def test_a_file_somebody_read_is_not_listed_again_and_a_model_among_them_has_to_be_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The digest says which file it is: with other content it is a new one."""
    script = _script()
    words, cascade, new = (letter * script.LARGE_BYTES for letter in (b"w", b"c", b"n"))
    digests = [hashlib.sha256(content).hexdigest() for content in (words, cascade)]
    monkeypatch.setattr(
        script, "READ", {digests[0]: ("p, w.dict", "word list"), digests[1]: ("p, c.xml", script.MODEL)}
    )
    files = [_written(tmp_path / f"env/{n}", c) for n, c in (("w.dict", words), ("c.xml", cascade), ("n.dict", new))]
    ref = ModelRef(source="package", id="p==1/env/c.xml", ref=digests[1])
    for refs, undeclared in (([], [str(files[1])]), ([ref], [])):
        found = script.judged(dict.fromkeys(files, ""), refs, tmp_path / "home")
        assert (found["undeclared"], found["large"]) == (undeclared, {str(files[2]): script.LARGE_BYTES})
        assert found["not_opened"] == []
    folder = script.COMPILED[0]
    code = [_written(tmp_path / f"{root}/{folder}/graph/x.ir", new) for root in ("home", "elsewhere")]
    assert script.judged(dict.fromkeys(code, ""), [], tmp_path / "home")["large"] == {str(code[1]): script.LARGE_BYTES}


FETCHES = """
import os, pathlib, tempfile
for folder in (pathlib.Path.home() / ".cache/torch/hub", pathlib.Path(tempfile.gettempdir())):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "w.pth").write_bytes(b"w")
repo = pathlib.Path(os.environ["HF_HOME"], "hub/models--o--other/refs")
repo.mkdir(parents=True)
(repo / "main").write_text("a")
"""


@pytest.mark.logic
def test_what_a_launched_worker_fetches_lands_in_the_new_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real launch drops most variables: a library's own cache, the temporary files and the hub are all under it."""
    script, home, new = _script(), tmp_path / "home", tmp_path / "new"
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "old"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "old"))
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    ref = ModelRef(source="hf", id="o/m", ref=COMMIT)
    _written(home / "hub/models--o--m/blobs/12ab.bin")
    script.linked([ref], home, new / "hf")
    (new / "tmp").mkdir()
    assert script.added(new) == ([], [])
    environment = script.new_home({**script.os.environ, "XDG_DATA_HOME": "/data"}, new)
    assert environment["UV_PYTHON_INSTALL_DIR"] == "/data/uv/python" and environment["HF_TOKEN_PATH"]
    for name in script.os.environ:
        monkeypatch.delenv(name)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    started = launch(sys.executable)
    subprocess.run([started.python, "-I", "-c", FETCHES], env=dict(started.variables), check=True)
    assert script.added(new) == (["models--o--other"], ["new home: .cache/torch/hub/w.pth", "new home: tmp/w.pth"])
    assert not (tmp_path / "old").exists()


@pytest.mark.logic
def test_only_a_file_the_run_without_a_network_also_makes_is_not_fetched() -> None:
    """A model unpacked under another temporary name is made; a weights file of the online run alone fails it."""
    script = _script()
    offline = {"made": ["new home: tmp/x1/unpacked.ckpt"], "repos": [], "large": {}}
    online = {
        "made": ["new home: tmp/y2/unpacked.ckpt", "new home: .cache/torch/hub/w.pth"],
        "repos": ["models--o--n"],
        "large": {},
    }
    found = script.compared(online, offline)
    assert found == {
        "online": {
            "made": ["new home: tmp/y2/unpacked.ckpt"],
            "fetched": ["models--o--n", "new home: .cache/torch/hub/w.pth"],
        },
        "offline": {"made": ["new home: tmp/x1/unpacked.ckpt"]},
    }
    assert script.failed(found) and not script.failed(script.compared(offline, offline))


@pytest.mark.logic
def test_the_report_tells_a_failure_a_skipped_backend_and_the_files_to_read() -> None:
    """A file that is only listed fails nothing; the report names it once, with its size and cases."""
    script = _script()
    listed = {
        "a": {"online": {"large": {"f": 1, "g": 2}}, "offline": {"large": {"f": 1}, "made": ["h"]}},
        "b": {"offline": {"large": {"f": 1}}},
    }
    code = script.exit_code
    assert [code(listed, []), code(listed, ["b"]), code({}, ["b"]), code({}, [])] == [0, 3, 3, 1]
    for found in ("undeclared", "not_opened", "fetched", "not_kept", "refused", "error"):
        assert code({"a": {"online": {found: ["f"]}}}, ["b"]) == 1
    record = json.loads(json.dumps(script.recorded(listed, ["c"], complete=False)))
    assert record["complete"] is False and record["skipped"] == ["c"] and record["to_read_count"] == 2
    assert record["to_read"] == [
        {"file": "g", "bytes": 2, "cases": ["a"]},
        {"file": "f", "bytes": 1, "cases": ["a", "b"]},
    ]
    assert record["cases"] == {"a": {"online": {}, "offline": {"made": ["h"]}}, "b": {"offline": {}}}


@pytest.mark.contract
def test_every_backend_is_a_case_with_each_model_and_each_companion_on() -> None:
    """A backend that takes no model is one case too; an unknown label is refused."""
    script = _script()
    models = {(b.task, b.name, model) for _, b, model, _ in script.cases([])}
    assert ("audio.voice_features", "praat", None) in models
    assert {m for t, n, m in models if n == "qwen-asr"} == {"Qwen/Qwen3-ASR-1.7B", "drivendata/pasketti-word"}
    ran: dict[tuple[str, str], set[str]] = {(b.task, b.name): set() for _, b, *_ in script.cases([])}
    for task, backend, _, asked in script.cases([]):
        ran[backend.task, backend.name] |= {c.role for c in script._run_by(task, backend, asked)}
        assert ran[backend.task, backend.name] <= {c.role for c in backend.companions}
    assert all(ran[b.task, b.name] == {c.role for c in b.companions} for _, b, *_ in script.cases([]))
    with pytest.raises(SystemExit, match="no backend nothing"):
        list(script.cases(["nothing"]))


@pytest.mark.logic
def test_the_words_to_align_are_put_in_the_place_of_the_example_s() -> None:
    """The example's transcript is longer than its audio; another task's item is given as it is."""
    script = _script()
    item = {
        "id": "i",
        "inputs": {"audio": 1, "transcript": {"format": "f", "segments": [], "extent": 2, "time_step_ns": 3}},
    }
    given = {t.name: script._spoken(t, item) for t, *_ in script.cases(["mms", "praat"])}
    assert given["audio.voice_features"] is item
    transcript = given["audio.align"]["inputs"]["transcript"]
    assert [s["text"] for s in transcript["segments"]] == ["one two"] and transcript["format"] == "f"
    assert given["audio.align"]["inputs"]["audio"] == 1 and transcript["extent"] is None
