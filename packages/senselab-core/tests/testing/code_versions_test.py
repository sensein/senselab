"""The code-version record: a declaration whose implementation changed needs a version bump or a recorded refactor."""

import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from senselab_core.kernel.declare import Registry, declare_module
from senselab_core.testing import code_versions
from senselab_core.testing.code_versions import Refused

pytestmark = pytest.mark.logic

PACKAGE = "cvplant"
COMMAND = "record"
DECLARATIONS = '''"""Planted declarations."""

from senselab_core.kernel.declare import Env, backend, task
from senselab_core.kernel.signals import Audio, Text

WORKER_MODULE = "cvplant.worker"


@task(name="p.t", version="{task}", kind="transform")
class T:
    """A task."""

    inputs = {{"audio": Audio}}
    outputs = {{"text": Text}}


@backend(
    task="p.t",
    name="b",
    version="{backend}",
    stack="fake",
    env=Env.host(),
    devices=("cpu",),
    batch_invariant=True,
    worker=WORKER_MODULE,
    load_stub={{}},
)
class B:
    """A backend."""
'''
WORKER = '''"""The worker."""

from cvplant import helper

LIMIT = 1
"""The limit."""


def handle(state, items, params):
    """Scale the items."""
    return helper.scale(items)
'''
HELPER = "def scale(items):\n    return items\n"


@pytest.fixture
def plant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Registry]]:
    """Write the planted package (versions, file overrides, `decl` a template) and return its registry."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    root = tmp_path / PACKAGE

    def write(task: str = "1", backend: str = "1", **files: str) -> Registry:
        root.mkdir(exist_ok=True)
        declarations = files.pop("decl", DECLARATIONS).format(task=task, backend=backend)
        texts = {"__init__": "", "decl": declarations, "worker": WORKER, "helper": HELPER, "unrelated": HELPER} | files
        for name, text in texts.items():
            (root / f"{name}.py").write_text(text)
        for name in [m for m in sys.modules if m.split(".")[0] == PACKAGE]:
            del sys.modules[name]
        importlib.invalidate_caches()
        registry = Registry()
        declare_module(registry, importlib.import_module(f"{PACKAGE}.decl"))
        return registry

    yield write
    for name in [m for m in sys.modules if m.split(".")[0] == PACKAGE]:
        del sys.modules[name]


def _problems(record: dict[str, code_versions.Entry], registry: Registry) -> dict[str, str]:
    return {f.name: f.problem for f in code_versions.findings(record, code_versions.declared(registry))}


def test_the_record_lists_each_declaration_with_its_modules(plant: Callable[..., Registry]) -> None:
    """A task hashes its declaring module; a backend adds its worker and the first-party modules they import."""
    current = code_versions.declared(plant())
    assert sorted(current) == ["p.t", "p.t/b"]
    assert sorted(current["p.t"].modules) == ["cvplant.decl"]
    assert sorted(current["p.t/b"].modules) == ["cvplant.decl", "cvplant.helper", "cvplant.worker"]
    assert current["p.t/b"].version == "1"
    assert _problems(current, plant()) == {}


@pytest.mark.parametrize(
    "files",
    [
        {"decl": DECLARATIONS.replace('outputs = {{"text": Text}}', 'outputs = {{"text": Text}}\n    extra = 1')},
        {"worker": WORKER.replace("return helper.scale(items)", "return helper.scale(items[:1])")},
        {"helper": HELPER.replace("return items", "return items * 2")},
    ],
    ids=["declaration", "worker", "helper"],
)
def test_a_body_change_without_a_bump_fails(plant: Callable[..., Registry], files: dict[str, str]) -> None:
    """A changed declaration, worker or imported helper at an unchanged version is named, with the changed module."""
    record = code_versions.declared(plant())
    registry = plant(**files)
    problems = _problems(record, registry)
    assert set(problems.values()) == {"changed"}
    assert "p.t/b" in problems and ("p.t" in problems) == ("decl" in files)
    (finding,) = [f for f in code_versions.findings(record, code_versions.declared(registry)) if f.name == "p.t/b"]
    changed = f"cvplant.{next(iter(files))}"
    assert finding.changed_modules() == [changed]
    message = code_versions.describe(finding, COMMAND)
    assert (
        f"cvplant/{next(iter(files))}.py changed" in message
        and f"`{COMMAND}`" in message
        and f"`{COMMAND} --output-unchanged p.t/b`" in message
    )


@pytest.mark.parametrize(
    "files",
    [
        {"decl": DECLARATIONS.replace('"""A task."""', '"""Edited."""  # a comment')},
        {
            "worker": WORKER.replace(
                "def handle(state, items, params):", "def handle(  # note\n    state, items, params\n):"
            )
        },
        {"worker": WORKER.replace('"""The limit."""', '"""Edited."""')},
        {"unrelated": HELPER.replace("return items", "return None")},
    ],
    ids=["docstring_and_comment", "formatting", "attribute_docstring", "unimported_module"],
)
def test_docstrings_comments_and_formatting_change_nothing(
    plant: Callable[..., Registry], files: dict[str, str]
) -> None:
    """Docstrings, comments, formatting and modules no declaration imports are outside the hash."""
    record = code_versions.declared(plant())
    assert _problems(record, plant(**files)) == {}


def test_a_bump_passes_once_recorded(plant: Callable[..., Registry]) -> None:
    """A bumped version is recorded by `rerecord` without a flag, after which nothing is named."""
    record = code_versions.declared(plant())
    bumped = plant(backend="2", helper=HELPER.replace("return items", "return items * 2"))
    assert _problems(record, bumped) == {"p.t/b": "bumped"}
    rerecorded = code_versions.rerecord(record, code_versions.declared(bumped), ())
    assert rerecorded["p.t/b"].version == "2"
    assert _problems(rerecorded, bumped) == {}


def test_only_the_version_argument_of_a_bump_is_outside_the_hash(plant: Callable[..., Registry]) -> None:
    """Bumping the backend leaves the task declared in the same module unchanged."""
    record = code_versions.declared(plant())
    assert _problems(record, plant(backend="2")) == {"p.t/b": "bumped"}


def test_a_lowered_version_fails_and_is_not_recorded(plant: Callable[..., Registry]) -> None:
    """A version below the recorded one is named, and `rerecord` refuses it even when named as unchanged."""
    record = code_versions.declared(plant(backend="3"))
    lowered = code_versions.declared(plant(backend="2"))
    assert _problems(record, plant(backend="2")) == {"p.t/b": "lowered"}
    for unchanged in ((), ("p.t/b",)):
        with pytest.raises(Refused, match="p.t/b"):
            code_versions.rerecord(record, lowered, unchanged)


def test_rerecord_refuses_a_changed_entry_unless_named_unchanged(plant: Callable[..., Registry]) -> None:
    """A changed entry at its version is refused without `--output-unchanged`, and re-recorded at it when named."""
    record = code_versions.declared(plant())
    changed = code_versions.declared(plant(worker=WORKER.replace("scale(items)", "scale(items[:1])")))
    with pytest.raises(Refused, match="p.t/b") as refused:
        code_versions.rerecord(record, changed, ())
    assert "--output-unchanged p.t/b" in str(refused.value)
    rerecorded = code_versions.rerecord(record, changed, ("p.t/b",))
    assert rerecorded == changed and rerecorded["p.t/b"].version == record["p.t/b"].version
    with pytest.raises(Refused, match="p.t: not changed"):
        code_versions.rerecord(record, changed, ("p.t/b", "p.t"))


def test_a_new_declaration_fails_until_recorded_and_a_removed_one_until_dropped(
    plant: Callable[..., Registry],
) -> None:
    """A declaration with no entry, and an entry with no declaration, are named; `rerecord` adds and drops them."""
    current = code_versions.declared(plant())
    partial = {k: v for k, v in current.items() if k != "p.t/b"}
    assert _problems(partial, plant()) == {"p.t/b": "unrecorded"}
    stale = current | {"p.gone": current["p.t"]}
    assert _problems(stale, plant()) == {"p.gone": "removed"}
    assert code_versions.rerecord(partial, current, ()) == current
    assert code_versions.rerecord(stale, current, ()) == current
    messages = [code_versions.describe(f, COMMAND) for f in code_versions.findings(partial, current)]
    assert messages == [f"p.t/b: no recorded entry; record it with `{COMMAND}`."]


def test_the_record_round_trips_through_its_file(plant: Callable[..., Registry], tmp_path: Path) -> None:
    """`write_record` and `read_record` round-trip; a missing file is an empty record; another format is refused."""
    current = code_versions.declared(plant())
    path = tmp_path / "code_versions.json"
    assert code_versions.read_record(path) == {}
    code_versions.write_record(path, current)
    assert code_versions.read_record(path) == current
    path.write_text('{"format": "other@1", "declarations": {}}\n')
    with pytest.raises(ValueError, match=code_versions.FORMAT):
        code_versions.read_record(path)


def test_a_declaration_without_a_recorded_module_is_refused(plant: Callable[..., Registry]) -> None:
    """A registry entry with no declaring module cannot be hashed and is refused by name."""
    registry = plant()
    bare = Registry()
    bare.add_task(registry.spec("p.t"))
    with pytest.raises(LookupError, match="p.t"):
        code_versions.declared(bare)
