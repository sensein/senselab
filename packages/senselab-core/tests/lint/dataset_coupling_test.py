"""The dataset-coupling check: task, backend and pipeline code holds no dataset fact but declared slices (P-12)."""

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "check_dataset_coupling.py"
_spec = importlib.util.spec_from_file_location("check_dataset_coupling", _SCRIPT)
assert _spec and _spec.loader
dc = importlib.util.module_from_spec(_spec)
sys.modules["check_dataset_coupling"] = dc
_spec.loader.exec_module(dc)

READ = "literal key read of a dataset fact: "


def _reported(tmp_path: Path, files: dict[str, str], terms: frozenset[str] = frozenset()) -> list[str]:
    """Write `files` under `tmp_path/tasks/` and return what is reported of `m.py`, without its path and line."""
    for name, text in files.items():
        (tmp_path / "tasks").mkdir(exist_ok=True)
        (tmp_path / "tasks" / name).write_text(text)
    found = dc.findings([tmp_path / "tasks" / "m.py"], root=tmp_path, terms=terms)
    return [f.split(": ", 1)[1] for f in found]


def _body(*lines: str) -> str:
    return "def f(record, rows, row, profile):\n" + "".join(f"    {line}\n" for line in lines)


SPELLINGS = {
    "subscript": ({"m.py": _body('return record.sidecar["age"]')}, 'record.sidecar["age"]'),
    "entities": ({"m.py": _body('return record.entities["sub"]')}, 'record.entities["sub"]'),
    "get": ({"m.py": _body('return rows[0].sidecar.get("age")')}, 'rows[0].sidecar.get("age")'),
    "get-default": ({"m.py": _body('return record.entities.get("ses", None)')}, 'record.entities.get("ses", None)'),
    "get-keyword": ({"m.py": _body('return record.sidecar.get(key="age")')}, 'record.sidecar.get(key="age")'),
    "getattr": ({"m.py": _body('return getattr(record.sidecar, "age")')}, 'getattr(record.sidecar, "age")'),
    "attribute": ({"m.py": _body("return record.sidecar.age")}, "record.sidecar.age"),
    "in": ({"m.py": _body('return "age" in record.sidecar')}, '"age" in record.sidecar'),
    "f-string": ({"m.py": _body('return record.sidecar[f"age"]')}, 'record.sidecar[f"age"]'),
    "module-constant": ({"m.py": 'AGE = "age"\n' + _body("return record.sidecar[AGE]")}, "record.sidecar[AGE]"),
    "constant-f-string": (
        {"m.py": 'A = "a"\n' + _body('return record.sidecar[f"{A}ge"]')},
        'record.sidecar[f"{A}ge"]',
    ),
    "imported-constant": (
        {
            "constants.py": 'AGE_KEY = "age"\n',
            "m.py": "from constants import AGE_KEY\n" + _body("return record.sidecar[AGE_KEY]"),
        },
        "record.sidecar[AGE_KEY]",
    ),
    "alias": ({"m.py": _body("s = record.sidecar", 'return s["age"]')}, 's["age"]'),
    "getattr-section": (
        {"m.py": _body('return getattr(record, "sidecar")["age"]')},
        'getattr(record, "sidecar")["age"]',
    ),
    "row-form": ({"m.py": _body('return row["sidecar"]["age"]')}, 'row["sidecar"]["age"]'),
    "copied": ({"m.py": _body('return dict(record.sidecar)["age"]')}, 'dict(record.sidecar)["age"]'),
    "match": (
        {"m.py": _body("match record.sidecar:", '    case {"age": a}:', "        return a")},
        '{"age": a}',
    ),
    "comprehension": (
        {"m.py": _body('return [v for k, v in record.sidecar.items() if k == "age"]')},
        'k == "age"',
    ),
    "fitted": ({"m.py": _body('return profile.fitted["onset"]')}, 'profile.fitted["onset"]'),
    "views": ({"m.py": _body('return profile.views["motion"]')}, 'profile.views["motion"]'),
    "artifacts": ({"m.py": _body('return profile.artifacts.get("peaks")')}, 'profile.artifacts.get("peaks")'),
    "annotated": ({"m.py": _body("c: dict = record.sidecar", 'return c["age"]')}, 'c["age"]'),
    "walrus": ({"m.py": _body("if d := record.sidecar:", '    return d["age"]')}, 'd["age"]'),
    "unpacked": ({"m.py": _body("(a,) = (record.sidecar,)", 'return a["age"]')}, 'a["age"]'),
    "for-target": ({"m.py": _body("for e in [record.sidecar]:", '    return e["age"]')}, 'e["age"]'),
    "lambda": ({"m.py": _body('return (lambda b: b["age"])(record.sidecar)')}, 'b["age"]'),
    "inner-function": (
        {"m.py": _body("def read(m):", '    return m["age"]', "return read(record.sidecar)")},
        'm["age"]',
    ),
    "dict-unpacked": ({"m.py": _body('return {**record.sidecar}["age"]')}, '{**record.sidecar}["age"]'),
}


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_coupling_check_flags_literal_sidecar_read(tmp_path: Path, spelling: str) -> None:
    """A literal-key read of a record's entities or sidecar, or a profile section, is reported however it is spelled."""
    files, read = SPELLINGS[spelling]
    assert _reported(tmp_path, files) == [READ + read]


def test_a_read_by_a_variable_key_or_a_mapping_method_passes(tmp_path: Path) -> None:
    """Reading by a key the code is given, or iterating, is not dataset knowledge."""
    body = _body("return record.entities[key], record.sidecar.items(), record.entities.get(key), profile.fitted[k]")
    assert _reported(tmp_path, {"m.py": body.replace("profile)", "profile, key, k)")}) == []


def test_an_alias_in_one_function_is_not_one_in_another(tmp_path: Path) -> None:
    """A name holding a fact in one function is an ordinary name in another."""
    body = (
        _body("s = record.sidecar", "return list(s)")
        + "\n\ndef g(config):\n    s = config.settings\n    return s['batch']\n"
    )
    assert _reported(tmp_path, {"m.py": body}) == []


DECLARES = re.compile(r"(@task\(|@backend\(|\bTaskSpec\(|\bBackendSpec\(|\bPipeline\()")


def test_every_task_backend_and_pipeline_module_is_in_scope() -> None:
    """Each module of package source that declares a task, backend or pipeline is checked, wherever it lives."""
    outside = []
    for path in dc.default_paths():
        rel = path.relative_to(dc.ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        if not dc.unscoped(rel) and DECLARES.search(text) and not dc.in_scope(rel, ast.parse(text)):
            outside.append(rel)
    assert outside == []


READ_SIDECAR = _body('return record.sidecar["age"]')
PEAKS = "packages/x/src/x/peaks_worker.py"


def _checked(tmp_path: Path, files: dict[str, str], target: str) -> list[str]:
    """Write `files` under `tmp_path` and return the paths `findings` reports when given `target` alone."""
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    return sorted({f.split(":")[0] for f in dc.findings([tmp_path / target], root=tmp_path)})


@pytest.mark.parametrize(
    "header",
    [
        "from senselab_core.kernel.pipeline import Pipeline as P\nP('x')\n",
        "from senselab_core.kernel.pipeline import Pipeline\nPipeline.from_graph('x', {})\n",
        "from senselab_core.kernel.pipeline import Pipeline as P\nP.from_graph('x', {})\n",
        "from senselab_core.kernel.declare import TaskSpec\nTaskSpec.model_validate({})\n",
        "from senselab_core.kernel.declare import TaskSpec as T\nT.model_validate({})\n",
        "from senselab_core.kernel import declare as d\nd.BackendSpec.model_validate({})\n",
        "from senselab_core.kernel.declare import task as t\n@t('a.b')\ndef g(): ...\n",
    ],
)
def test_a_declaration_spelled_by_alias_or_constructor_call_is_in_scope(tmp_path: Path, header: str) -> None:
    """An imported name is resolved to the declaring name, and `.from_graph` / `.model_validate` count."""
    assert _checked(tmp_path, {"lib/m.py": header + READ_SIDECAR}, "lib/m.py") == ["lib/m.py"]


def test_a_call_of_an_unrelated_alias_is_not_a_declaration(tmp_path: Path) -> None:
    """An alias of a name that declares nothing, and `from_graph` on another name, leave a module out of scope."""
    header = "from other import Thing as P\nP('x')\nGraph.from_graph('x', {})\nGraph.model_validate({})\n"
    assert _checked(tmp_path, {"lib/m.py": header + READ_SIDECAR}, "lib/m.py") == []


@pytest.mark.parametrize(
    "declaration",
    [
        'WORKER_MODULE = "x.peaks_worker"\n',
        'from x import task\n@backend(task="p", name="n", worker="x.peaks_worker")\ndef f(): ...\n',
        'NAME = "x.peaks_worker"\nbackend(task="p", name="n", worker=NAME)\n',
    ],
)
def test_a_worker_module_named_by_a_backend_is_in_scope(tmp_path: Path, declaration: str) -> None:
    """A body module that declares nothing is checked once any backend or `WORKER_MODULE` names it."""
    files = {PEAKS: READ_SIDECAR, "packages/x/src/x/decl.py": declaration}
    assert _checked(tmp_path, files, PEAKS) == [PEAKS]


def test_a_module_no_backend_names_is_not_a_worker(tmp_path: Path) -> None:
    """A module that declares nothing and is named by nothing is out of scope."""
    files = {PEAKS: READ_SIDECAR, "packages/x/src/x/decl.py": 'WORKER_MODULE = "x.other"\n'}
    assert _checked(tmp_path, files, PEAKS) == []


def test_every_registered_module_is_in_scope() -> None:
    """Each module a registered task or backend is declared or run in is a file of package source, and is checked."""
    paths = {dc.module_name(p.relative_to(dc.ROOT).as_posix()): p for p in dc.default_paths()}
    names = dc.registered_modules()
    assert {"senselab.item_faults", "senselab.audio.tasks.speech_to_text.huggingface"} <= names
    unresolved = sorted(n for n in names if n not in paths)
    assert unresolved == []
    outside = [
        n
        for n in sorted(names)
        if not dc.unscoped(rel := paths[n].relative_to(dc.ROOT).as_posix())
        and not dc.in_scope(rel, ast.parse(paths[n].read_text()), names)
    ]
    assert outside == []


def test_excluded_directories_match_only_under_the_package(tmp_path: Path) -> None:
    """`kernel`, `testing` and `vendor` exclude a package's own subpackage, not a directory deeper in the path."""
    files = {
        "packages/x/src/x/kernel/m.py": READ_SIDECAR,
        "packages/x/src/x/testing/m.py": READ_SIDECAR,
        "packages/x/src/x/vendor/m.py": READ_SIDECAR,
        "packages/x/src/x/tasks/testing/m.py": READ_SIDECAR,
        "packages/x/src/x/tasks/kernel/m.py": READ_SIDECAR,
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    found = dc.findings(sorted(tmp_path.rglob("*.py")), root=tmp_path)
    assert sorted(f.split(":")[0] for f in found) == [
        "packages/x/src/x/tasks/kernel/m.py",
        "packages/x/src/x/tasks/testing/m.py",
    ]


def test_only_task_backend_and_pipeline_modules_are_checked(tmp_path: Path) -> None:
    """A module outside tasks, backends and pipelines, and a declared adapter, may read by a literal key."""
    read = _body('return record.entities["sub"]')
    adapter = tmp_path / dc.ADAPTERS[0]
    for path in (
        tmp_path / "runtime" / "locks.py",
        adapter,
        tmp_path / "pipelines" / "p.py",
        tmp_path / "x_backend.py",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(read)
    found = dc.findings(sorted(tmp_path.rglob("*.py")), root=tmp_path)
    assert sorted(f.split(":")[0] for f in found) == ["pipelines/p.py", "x_backend.py"]


def test_coupling_check_flags_profile_sidecar_key(tmp_path: Path) -> None:
    """A profile's name or sidecar key path used as a key or compared with one is reported; other strings are not."""
    profile = tmp_path / "toy.yaml"
    profile.write_text(
        "name: toy-cohort\nentities: {participant: {source: sub, level: 0}}\nsidecar: {age: participant.age_years}\n"
    )
    terms = dc.profile_terms([profile])
    assert terms == {"toy-cohort", "participant.age_years"}
    body = '"""Reads participant.age_years of toy-cohort."""\n' + _body(
        'note = "participant.age_years"',
        'return row["participant.age_years"], profile == "toy-cohort", {"sub": note}["sub"], "run toy-cohort"',
    )
    assert _reported(tmp_path, {"m.py": body}, terms) == [
        "dataset term 'participant.age_years'",
        "dataset term 'toy-cohort'",
    ]


def test_a_bare_sidecar_column_profile_is_clean_on_packages(tmp_path: Path) -> None:
    """A profile mapping bare column names (`sex`, `age`) finds nothing in the 2.x packages' source."""
    profile = tmp_path / "columns.yaml"
    profile.write_text("name: columns-fixture\nsidecar: {sex: sex, age: age}\n")
    assert dc.findings(dc.default_paths(), terms=dc.profile_terms([profile])) == []


def test_coupling_check_clean_on_packages() -> None:
    """The 2.x packages' task, backend and pipeline source reads no dataset fact by a literal key."""
    assert dc.findings(dc.default_paths()) == []


EXIT_PROFILES = [
    Path(__file__).parents[1] / "fixtures" / "profiles" / name / "profile.yaml"
    for name in ("adult-speech-fixture", "synthetic-cohort")
]


def test_coupling_check_clean_with_both_profiles(tmp_path: Path) -> None:
    """Neither exit profile's name or sidecar key path is a key or a comparison in task, backend or pipeline source."""
    terms = dc.profile_terms(EXIT_PROFILES)
    assert terms == {"adult-speech-fixture", "synthetic-cohort", "sex", "Gain"}
    assert dc.findings(dc.default_paths(), terms=terms) == []
    planted = _body('return row["Gain"], row["sex"] == profile, profile == "synthetic-cohort"')
    assert _reported(tmp_path, {"m.py": planted}, frozenset(terms)) == [
        "dataset term 'Gain'",
        "dataset term 'sex'",
        "dataset term 'synthetic-cohort'",
    ]


def test_every_adapter_module_exists() -> None:
    """Each declared adapter is a module of the 2.x packages, so a rename cannot leave an exemption behind."""
    assert [a for a in dc.ADAPTERS if not (dc.ROOT / a).is_file()] == []
