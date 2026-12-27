"""The code-version record: a declaration whose implementation changed needs a version bump or a recorded refactor."""

import importlib
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from senselab_core.kernel.declare import Registry, declare_module
from senselab_core.testing import code_versions
from senselab_core.testing.code_versions import Entry, Refused, UndeclaredData

pytestmark = pytest.mark.logic

PACKAGE = "cvplant"
COMMAND = "record"
KERNEL = "senselab_core.kernel.declare"
TABLE = "cvplant/data/table.yaml"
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
    data_sources=("data/table.yaml",),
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
HELPER = """from importlib import resources

TABLE_FILE = "table.yaml"
TABLE = resources.files("cvplant").joinpath("data", TABLE_FILE).read_text()


def scale(items):
    return items
"""


@pytest.fixture
def plant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Registry]]:
    """Write the planted package (versions, file overrides by path, `decl.py` a template) and return its registry."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    root = tmp_path / PACKAGE

    def write(task: str = "1", backend: str = "1", **files: str) -> Registry:
        (root / "data").mkdir(parents=True, exist_ok=True)
        declarations = files.pop("decl.py", DECLARATIONS).format(task=task, backend=backend)
        texts = {"__init__.py": "", "decl.py": declarations, "worker.py": WORKER, "helper.py": HELPER}
        texts |= {"unrelated.py": HELPER, "data/table.yaml": "k: 1\n"} | files
        for name, text in texts.items():
            (root / name).write_text(text)
        for name in [m for m in sys.modules if m.split(".")[0] == PACKAGE]:
            del sys.modules[name]
        importlib.invalidate_caches()
        registry = Registry()
        declare_module(registry, importlib.import_module(f"{PACKAGE}.decl"))
        return registry

    yield write
    for name in [m for m in sys.modules if m.split(".")[0] == PACKAGE]:
        del sys.modules[name]


def _problems(record: dict[str, Entry], registry: Registry) -> dict[str, str]:
    return {f.name: f.problem for f in code_versions.findings(record, code_versions.declared(registry))}


def _planted(entry: Entry) -> list[str]:
    return sorted(s for s in entry.sources if s.startswith(PACKAGE))


def test_the_record_lists_each_declaration_with_its_sources(plant: Callable[..., Registry]) -> None:
    """A task hashes its declaring module; a backend adds its worker, the modules they import and its data files."""
    current = code_versions.declared(plant())
    assert sorted(current) == ["p.t", "p.t/b"]
    assert _planted(current["p.t"]) == ["cvplant.decl"]
    assert _planted(current["p.t/b"]) == ["cvplant.decl", "cvplant.helper", "cvplant.worker", TABLE]
    for entry in current.values():
        assert KERNEL in entry.sources
        assert not [s for s in entry.sources if s.startswith(code_versions.VENDORED)]
    assert current["p.t/b"].version == "1"
    assert _problems(current, plant()) == {}


@pytest.mark.parametrize(
    ("files", "changed"),
    [
        (
            {
                "decl.py": DECLARATIONS.replace(
                    'outputs = {{"text": Text}}', 'outputs = {{"text": Text}}\n    extra = 1'
                )
            },
            "cvplant.decl",
        ),
        ({"worker.py": WORKER.replace("helper.scale(items)", "helper.scale(items[:1])")}, "cvplant.worker"),
        ({"helper.py": HELPER.replace("return items", "return items * 2")}, "cvplant.helper"),
        ({"data/table.yaml": "k: 2\n"}, TABLE),
    ],
    ids=["declaration", "worker", "helper", "data"],
)
def test_a_change_without_a_bump_fails(plant: Callable[..., Registry], files: dict[str, str], changed: str) -> None:
    """A changed declaration, worker, imported helper or data file at an unchanged version is named."""
    record = code_versions.declared(plant())
    registry = plant(**files)
    problems = _problems(record, registry)
    assert set(problems.values()) == {"changed"}
    assert "p.t/b" in problems and ("p.t" in problems) == ("decl.py" in files)
    (finding,) = [f for f in code_versions.findings(record, code_versions.declared(registry)) if f.name == "p.t/b"]
    assert finding.changed_sources() == [changed]
    shown = changed if "/" in changed else changed.replace(".", "/") + ".py"
    message = code_versions.describe(finding, COMMAND)
    assert f"{shown} changed" in message and f"`{COMMAND}`" in message
    assert f"`{COMMAND} --output-unchanged p.t/b`" in message


@pytest.mark.parametrize(
    "files",
    [
        {"decl.py": DECLARATIONS.replace('"""A task."""', '"""Edited."""  # a comment')},
        {
            "worker.py": WORKER.replace(
                "def handle(state, items, params):", "def handle(  # note\n    state, items, params\n):"
            )
        },
        {"worker.py": WORKER.replace('"""The limit."""', '"""Edited."""')},
        {"unrelated.py": HELPER.replace("return items", "return None")},
    ],
    ids=["docstring_and_comment", "formatting", "attribute_docstring", "unimported_module"],
)
def test_docstrings_comments_and_formatting_change_nothing(
    plant: Callable[..., Registry], files: dict[str, str]
) -> None:
    """Docstrings, comments, formatting and modules no declaration imports are outside the hash."""
    record = code_versions.declared(plant())
    assert _problems(record, plant(**files)) == {}


@pytest.mark.parametrize(
    ("source", "normalised"),
    [('x = "\u00e9"\n', "x = '\\xe9'"), ('x = "\U0001fae9"\n', "x = '\\U0001fae9'"), ("x = '\\xe9'\n", "x = '\\xe9'")],
    ids=["latin", "unicode_16", "escaped"],
)
def test_the_normalised_source_is_ascii_whatever_the_unicode_database(source: str, normalised: str) -> None:
    """A non-ASCII literal hashes as its escape, so interpreters with different Unicode versions agree."""
    assert code_versions.normalised(source) == normalised


@pytest.mark.parametrize(
    ("helper", "match"),
    [
        (HELPER + 'OTHER = resources.files("cvplant").joinpath("data/other.yaml")\n', "p.t/b.*cvplant/data/other.yaml"),
        (HELPER + 'NAME = str(LIMIT)\nOTHER = resources.files("cvplant").joinpath(NAME)\n', "cvplant.helper.*resolve"),
    ],
    ids=["undeclared", "unresolvable"],
)
def test_a_packaged_data_read_must_be_declared(plant: Callable[..., Registry], helper: str, match: str) -> None:
    """A packaged file read in an entry's own package and absent from its `data_sources` is refused by name."""
    with pytest.raises(UndeclaredData, match=match):
        code_versions.declared(plant(**{"helper.py": "LIMIT = 1\n" + helper}))


def test_a_declared_data_source_that_does_not_exist_is_refused(plant: Callable[..., Registry]) -> None:
    """A `data_sources` path that names no packaged file is refused by name."""
    missing = DECLARATIONS.replace('("data/table.yaml",)', '("data/table.yaml", "data/missing.yaml")')
    with pytest.raises(LookupError, match="data/missing.yaml"):
        code_versions.declared(plant(**{"decl.py": missing}))


def test_a_bump_passes_once_recorded(plant: Callable[..., Registry]) -> None:
    """A bumped version is recorded by `rerecord` without a flag, after which nothing is named."""
    record = code_versions.declared(plant())
    bumped = plant(backend="2", **{"helper.py": HELPER.replace("return items", "return items * 2")})
    assert _problems(record, bumped) == {"p.t/b": "bumped"}
    rerecorded = code_versions.rerecord(record, code_versions.declared(bumped))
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
            code_versions.rerecord(record, lowered, output_unchanged=unchanged)


def test_rerecord_refuses_a_changed_entry_unless_named_unchanged(plant: Callable[..., Registry]) -> None:
    """A changed entry at its version is refused without `output_unchanged`, and re-recorded at it when named."""
    record = code_versions.declared(plant())
    changed = code_versions.declared(plant(**{"worker.py": WORKER.replace("scale(items)", "scale(items[:1])")}))
    with pytest.raises(Refused, match="p.t/b") as refused:
        code_versions.rerecord(record, changed)
    assert "--output-unchanged p.t/b" in str(refused.value)
    rerecorded = code_versions.rerecord(record, changed, output_unchanged=("p.t/b",))
    assert rerecorded == changed and rerecorded["p.t/b"].version == record["p.t/b"].version
    with pytest.raises(Refused, match="p.t: not changed"):
        code_versions.rerecord(record, changed, output_unchanged=("p.t/b", "p.t"))


def _moved(entry: Entry, *sources: str) -> Entry:
    return Entry(entry.version, entry.sources | {s: "0" * 64 for s in sources})


def test_rerecord_from_a_module_takes_only_the_entries_it_alone_moved(plant: Callable[..., Registry]) -> None:
    """`unchanged_from` re-records the entries whose only moved source is the named module, and refuses the rest."""
    current = code_versions.declared(plant())
    record = {name: _moved(entry, KERNEL) for name, entry in current.items()}
    assert code_versions.rerecord(record, current, unchanged_from=(KERNEL,)) == current
    record["p.t/b"] = _moved(record["p.t/b"], "cvplant.worker")
    with pytest.raises(Refused, match="p.t/b: changed"):
        code_versions.rerecord(record, current, unchanged_from=(KERNEL,))
    with pytest.raises(Refused, match="cvplant.unrelated: moved no entry"):
        code_versions.rerecord(
            record, current, output_unchanged=("p.t/b",), unchanged_from=(KERNEL, "cvplant.unrelated")
        )
    assert code_versions.rerecord(record, current, output_unchanged=("p.t/b",), unchanged_from=(KERNEL,)) == current


def test_a_new_declaration_needs_new_and_a_removed_one_is_dropped(plant: Callable[..., Registry]) -> None:
    """An unrecorded declaration is refused unless `new` names it; an entry with no declaration is dropped."""
    current = code_versions.declared(plant())
    partial = {k: v for k, v in current.items() if k != "p.t/b"}
    assert _problems(partial, plant()) == {"p.t/b": "unrecorded"}
    with pytest.raises(Refused, match="p.t/b: unrecorded"):
        code_versions.rerecord(partial, current)
    assert code_versions.rerecord(partial, current, new=("p.t/b",)) == current
    with pytest.raises(Refused, match="p.t: already recorded"):
        code_versions.rerecord(partial, current, new=("p.t/b", "p.t"))
    stale = current | {"p.gone": current["p.t"]}
    assert _problems(stale, plant()) == {"p.gone": "removed"}
    assert code_versions.rerecord(stale, current) == current
    messages = [code_versions.describe(f, COMMAND) for f in code_versions.findings(partial, current)]
    assert messages == [f"p.t/b: no recorded entry; record it with `{COMMAND} --new p.t/b`."]


def test_attested_lists_entries_re_recorded_at_an_unchanged_version(plant: Callable[..., Registry]) -> None:
    """Between two records, an entry whose sources moved at the same version is listed with them; a bump is not."""
    base = code_versions.declared(plant())
    head = {"p.t": _moved(base["p.t"], KERNEL), "p.t/b": Entry("2", base["p.t/b"].sources | {KERNEL: "0" * 64})}
    assert code_versions.attested(base, head) == [f"p.t: {KERNEL.replace('.', '/')}.py"]
    assert code_versions.attested(base, base) == []


def test_the_record_holds_each_digest_once_and_a_record_of_another_format_is_refused(
    plant: Callable[..., Registry], tmp_path: Path
) -> None:
    """Entries name the sources not all of them have; each digest is in a table; a `code-versions@1` file is refused."""
    current = code_versions.declared(plant())
    path = tmp_path / "code_versions.json"
    code_versions.write_record(path, current)
    document = json.loads(path.read_text())
    assert document["format"] == code_versions.FORMAT
    assert set(document["modules"]) == {s for e in current.values() for s in e.sources}
    assert all(isinstance(e["sources"], list) for e in document["declarations"].values())
    legacy = {
        "format": "code-versions@1",
        "declarations": {n: {"version": e.version, "sources": e.sources} for n, e in current.items()},
    }
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="code-versions@3"):
        code_versions.read_record(path)


def test_an_entry_that_differs_in_a_digest_holds_its_own(tmp_path: Path) -> None:
    """The table holds the commonest digest of a source; an entry with another keeps its digests, and all round-trip."""
    same, other = "0" * 64, "1" * 64
    record = {
        "a": Entry("1", {KERNEL: same, "x": same}),
        "b": Entry("1", {KERNEL: same}),
        "c": Entry("1", {KERNEL: other}),
    }
    path = tmp_path / "record.json"
    code_versions.write_record(path, record)
    document = json.loads(path.read_text())
    declarations = document["declarations"]
    assert document["shared"] == [KERNEL]
    assert declarations["a"]["sources"] == ["x"] and declarations["b"]["sources"] == []
    assert declarations["c"]["sources"] == {KERNEL: other}
    assert code_versions.read_record(path) == record


def test_the_record_round_trips_through_its_file(plant: Callable[..., Registry], tmp_path: Path) -> None:
    """`write_record` and `read_record` round-trip; a missing file and another format are refused."""
    current = code_versions.declared(plant())
    path = tmp_path / "code_versions.json"
    with pytest.raises(FileNotFoundError, match=path.name):
        code_versions.read_record(path)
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


@pytest.mark.parametrize("argument", ['input_forms={"a": "m:f"}', 'by_position=("a",)'])
def test_a_class_decorator_argument_that_shapes_no_output_is_outside_the_hash(argument: str) -> None:
    """The forms of a task's contract inputs and the ports it reads by position: declaring them moves no digest."""
    plain = '@task(name="t", version="1")\nclass T:\n    inputs = {}\n'
    formed = f'@task(name="t", version="1", {argument})\nclass T:\n    inputs = {{}}\n'
    assert code_versions.normalised(formed) == code_versions.normalised(plain)
