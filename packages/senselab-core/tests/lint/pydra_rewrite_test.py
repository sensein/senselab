"""The copy-time rewrite of pydra to `senselab_core.vendor.pydra`, one test per class on a fixture tree."""

import difflib
import importlib.util
import io
import sys
import tokenize
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.logic

REPO = Path(__file__).resolve().parents[4]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pr = _load("pydra_rewrite")
COMMIT = "c" * 40
DEPS = ("attrs >=24.2.0",)

PACKAGES = {
    "compose/__init__.py": "",
    "compose/python.py": "",
    "engine/__init__.py": "",
    "engine/run.py": "",
    "utils/__init__.py": "",
    "workers/__init__.py": "",
    "workers/pool/__init__.py": "",
    "workers/pool/runner.py": "",
}


def _tree(files: dict[str, str]) -> dict[str, bytes]:
    return {path: text.encode() for path, text in {**PACKAGES, **files}.items()}


def _one(path: str, source: str) -> str:
    rewritten: bytes = pr.rewrite(_tree({path: source}), "1.0", COMMIT, DEPS)[path]
    return rewritten.decode()


def test_from_import_gains_the_prefix() -> None:
    """``from pydra[.x] import`` becomes ``from senselab_core.vendor.pydra[.x] import``; relative imports stay."""
    source = "from pydra.engine.run import Job\nfrom pydra import compose\nfrom . import x\n"
    assert _one("engine/a.py", source) == (
        "from senselab_core.vendor.pydra.engine.run import Job\nfrom senselab_core.vendor.pydra import compose\n"
        "from . import x\n"
    )


def test_plain_import_keeps_the_name_pydra_bound() -> None:
    """``import pydra.x`` is prefixed and followed by a binding of the name ``pydra``, at the same indentation."""
    source = "import pydra.workers\n\nX = pydra.workers.__name__\n\n\ndef f():\n    import pydra.compose\n"
    assert _one("workers/a.py", source) == (
        "import senselab_core.vendor.pydra.workers\nfrom senselab_core.vendor import pydra\n\n"
        "X = pydra.workers.__name__\n\n\ndef f():\n    import senselab_core.vendor.pydra.compose\n"
        "    from senselab_core.vendor import pydra\n"
    )


def test_import_as_is_prefixed() -> None:
    """``import pydra.x as n`` is prefixed and binds only ``n``."""
    assert _one("a.py", "import pydra.engine.run as job\n") == "import senselab_core.vendor.pydra.engine.run as job\n"


def test_whole_token_module_path_is_prefixed() -> None:
    """A string that is wholly a module or package of the tree is prefixed."""
    source = 'ARGV = ["-m", "pydra.workers.pool.runner"]\nSKIP = frozenset({"pydra.workers.pool"})\n'
    assert _one("a.py", source) == (
        'ARGV = ["-m", "senselab_core.vendor.pydra.workers.pool.runner"]\n'
        'SKIP = frozenset({"senselab_core.vendor.pydra.workers.pool"})\n'
    )


def test_module_attr_reference_is_prefixed() -> None:
    """``"pydra.x:attr"`` is prefixed on its module part."""
    assert _one("a.py", 'E = "pydra.engine.run:run"\n') == 'E = "senselab_core.vendor.pydra.engine.run:run"\n'


@pytest.mark.parametrize(
    "literal",
    [
        'f"pydra.compose.{kind}"',
        'f"pydra.compose.{kind!r:>{width}}"',
        'f"pydra.compose.{kind:\'>4}"',
        "f'pydra.compose.{d[\"a}\"]}'",
        "f\"pydra.compose.{f'{kind}'}\"",
        'f"""pydra.compose.{\nkind\n}"""',
        'rf"pydra.compose.{kind}"',
    ],
)
def test_fstring_package_head_is_prefixed(literal: str) -> None:
    """The static head of an f-string naming a package of the tree is prefixed, whatever its fields hold."""
    source = f"m = import_module({literal})\n"
    vendored = literal.replace("pydra.", "senselab_core.vendor.pydra.", 1)
    assert _one("a.py", source) == f"m = import_module({vendored})\n"


def test_fstring_fields_are_code() -> None:
    """A name in an f-string's field is code: bound, it is a use; unbound, it stops the rewrite."""
    sites = pr.rewrite_file("a.py", 'import pydra.engine\nx = f"{pydra.engine!r} {{x}}"\n', _tree({}))[1]
    assert [(s.line, s.cls) for s in sites if s.line == 2] == [(2, "use")]
    with pytest.raises(pr.UnclassifiedSelfName):
        _one("a.py", 'x = f"{pydra.engine}"\n')


@pytest.mark.parametrize(
    ("source", "cls", "vendored"),
    [
        ("x = f\"{'pydra.compose'}\"\n", "P1", "x = f\"{'senselab_core.vendor.pydra.compose'}\"\n"),
        ("x = f\"{__import__('pydra')}\"\n", "P3", "x = f\"{__import__('senselab_core.vendor.pydra')}\"\n"),
    ],
)
def test_a_string_in_an_fstring_field_is_classified(source: str, cls: str, vendored: str) -> None:
    """A string literal inside an f-string's field is classified and rewritten like any other."""
    assert [s.cls for s in pr.rewrite_file("a.py", source, _tree({}))[1]] == [cls]
    assert _one("a.py", source) == vendored


@pytest.mark.parametrize("source", ["x = f\"{'pydra'}\"\n", 'x = f"{v:pydra}"\n', 'x = f"{v:pydra.compose}"\n'])
def test_an_unclassified_name_in_a_field_or_format_spec_stops_the_rewrite(source: str) -> None:
    """The word in a string inside a field, or in a format spec, falls in a class or stops the rewrite."""
    with pytest.raises(pr.UnclassifiedSelfName):
        _one("a.py", source)


def test_fstring_tokens_are_the_same_on_every_python() -> None:
    """An f-string is its literal parts, fields and format specs, alike on every supported Python."""
    kinds = [(t.type, t.string) for t in pr.tokens('f"a{{b}}{c!r:>{w}}d"\n')]
    assert kinds == [
        ("FSTRING_START", 'f"'),
        ("FSTRING_MIDDLE", "a{{b}}"),
        ("OP", "{"),
        ("NAME", "c"),
        ("OP", "!"),
        ("NAME", "r"),
        ("OP", ":"),
        ("FSTRING_MIDDLE", ">"),
        ("OP", "{"),
        ("NAME", "w"),
        ("OP", "}"),
        ("OP", "}"),
        ("FSTRING_MIDDLE", "d"),
        ("FSTRING_END", '"'),
        ("NEWLINE", "\n"),
        ("ENDMARKER", ""),
    ]


@pytest.mark.parametrize(
    ("source", "middles"),
    [('f"\\N{BULLET} {x}"\n', ["\\N{BULLET} "]), ('f"\\\\N{x}"\n', ["\\\\N"]), ('rf"\\N{x}"\n', ["\\N"])],
)
def test_fstring_escapes_are_literal_text(source: str, middles: list[str]) -> None:
    """A named escape's braces are literal text; an escaped backslash or a raw f-string's backslash is not one."""
    assert [t.string for t in pr.tokens(source) if t.type == "FSTRING_MIDDLE"] == middles


def test_bare_root_in_an_import_call_is_replaced() -> None:
    """The bare root in an import call or in ``LIBRARY_PACKAGES`` becomes the vendored root."""
    source = 'r = files("pydra") / "schema"\nLIBRARY_PACKAGES = ("pydra",)\n'
    assert _one("a.py", source) == (
        'r = files("senselab_core.vendor.pydra") / "schema"\nLIBRARY_PACKAGES = ("senselab_core.vendor.pydra",)\n'
    )


def test_module_parts_list_gains_the_root_parts() -> None:
    """A parts list headed by ``"pydra"`` compared with an open slice gains the root's three parts."""
    source = 'ok = parts[:-1] != ["pydra", "workers"]\n'
    assert _one("a.py", source) == 'ok = parts[:-1] != ["senselab_core", "vendor", "pydra", "workers"]\n'


def test_code_text_in_a_string_is_prefixed() -> None:
    """``from``/``import``/``-m`` code inside a string is prefixed, in plain and f-strings."""
    source = (
        'a = "from pydra.engine.run import run; run()"\nb = f"python -m pydra.workers.pool.runner {x}"\n'
        'c = "PYTHONPATH=x python -mpydra.workers.pool.runner"\n'
    )
    assert _one("a.py", source) == (
        'a = "from senselab_core.vendor.pydra.engine.run import run; run()"\n'
        'b = f"python -m senselab_core.vendor.pydra.workers.pool.runner {x}"\n'
        'c = "PYTHONPATH=x python -msenselab_core.vendor.pydra.workers.pool.runner"\n'
    )


STRUCTURAL = next(e for e in pr.STRUCTURAL if e.path == "compose/base/task.py")
METHOD = "class T:\n    def f(self, parts):\n        for _ in parts:\n            {}\n"


def test_structural_site_is_substituted_exactly_once() -> None:
    """A `STRUCTURAL` site is replaced by its pinned text."""
    rewritten = _one(STRUCTURAL.path, METHOD.format(STRUCTURAL.old))
    assert rewritten == METHOD.format(STRUCTURAL.new)


def test_moved_structural_site_stops_the_rewrite() -> None:
    """A `STRUCTURAL` site that is missing or occurs twice stops the rewrite."""
    with pytest.raises(pr.SiteMoved):
        _one(STRUCTURAL.path, "x = 1\n")
    with pytest.raises(pr.SiteMoved):
        _one(STRUCTURAL.path, METHOD.format(STRUCTURAL.old) + METHOD.format(STRUCTURAL.old))


def test_plain_names_are_untouched() -> None:
    """A `PLAIN` name is left alone; a `PLAIN` entry absent from its file stops the rewrite."""
    entry = next(e for e in pr.PLAIN if e.text == '"pydra.worker"')
    source = f"import logging\nlogger = logging.getLogger({entry.text})\n"
    assert _one(entry.paths[0], source) == source
    with pytest.raises(pr.SiteMoved):
        _one(entry.paths[0], "x = 1\n")


def test_docstrings_comments_and_messages_are_untouched() -> None:
    """Comments, docstrings and running text keep the word."""
    source = (
        '"""Run pydra.engine.run."""\n# see pydra.engine\nX = 1\n"""Attribute doc: pydra.engine."""\n'
        'logger.warning("install pydra.workers first")\nraise Bad(f"{x} needs pydra.workers")\n'
        'opt = option(help="the pydra.workers plugin")\n'
    )
    assert _one("a.py", source) == source


@pytest.mark.parametrize(
    "source",
    [
        'x = "pydra.nothing"\n',
        'x = load("pydra")\n',
        "x = pydra.engine\n",
        'x = "pydra-"\ny = "pydra"\n',
        'msg = "install pydra.workers first"\n',
        "code = \"import importlib; importlib.import_module('pydra.engine.run')\"\n",
        "code = \"import runpy; runpy.run_module('pydra.workers.pool.runner')\"\n",
        "code = \"import pickle, sys; sys.modules['pydra.engine']\"\n",
    ],
)
def test_unclassified_self_name_stops_the_rewrite(source: str) -> None:
    """An unresolved module path, a bare root in an unknown call or an unbound name stops the rewrite."""
    with pytest.raises(pr.UnclassifiedSelfName):
        _one("a.py", source)


def test_tests_are_left_out() -> None:
    """``tests/`` directories and ``conftest.py`` are not copied."""
    out = pr.rewrite(
        _tree({"engine/tests/test_a.py": "x = 1\n", "conftest.py": "", "engine/b.py": ""}), "1.0", COMMIT, DEPS
    )
    assert "engine/b.py" in out
    assert not [p for p in out if "tests/" in p or p.endswith("conftest.py")]


def test_version_file_is_written_from_the_record() -> None:
    """``utils/_version.py`` holds the recorded version alone, whatever the input held."""
    out = pr.rewrite(_tree({"utils/_version.py": '__version__ = "0"\n'}), "1.2.3", COMMIT, DEPS)
    assert out["utils/_version.py"] == b'__version__ = version = "1.2.3"\n'


def test_engine_file_declares_the_engine_identity_from_the_record() -> None:
    """``utils/_engine.py`` declares pydra's version, commit and requirements, whatever the input held."""
    out = pr.rewrite(_tree({"utils/_engine.py": "__engine_identity__ = None\n"}), "1.2.3", COMMIT, DEPS)
    declared: dict[str, object] = {}
    exec(out["utils/_engine.py"], declared)
    assert set(declared) - {"__builtins__"} == {"__engine_identity__"}
    assert declared["__engine_identity__"] == {"version": "1.2.3", "commit": COMMIT, "requires": list(DEPS)}


def test_an_unknown_version_reason_in_the_context_is_a_message() -> None:
    """The reason the context passes to ``_unknown`` (a warning) is message text; elsewhere it stops the rewrite."""
    source = 'import logging\nlogger = logging.getLogger("pydra")\nENGINE = "pydra"\n_unknown("x", "a pydra is here")\n'
    sites = pr.rewrite_file("engine/context.py", source, _tree({}))[1]
    assert [s.cls for s in sites if s.line == 4] == ["D"]
    with pytest.raises(pr.UnclassifiedSelfName):
        _one("engine/job.py", '_unknown("x", "a pydra is here")\n')


@pytest.mark.parametrize(
    ("path", "binding", "reason"),
    [
        ("engine/context.py", 'ENGINE = "pydra"', "the name the engine is recorded under"),
        ("utils/general.py", 'd = user_cache_dir(appname="pydra")', "the user cache directory's application name"),
    ],
)
def test_a_bound_plain_name_is_its_own_entry(path: str, binding: str, reason: str) -> None:
    """A plain ``"pydra"`` bound to a name or keyword is classified by its own `PLAIN` entry, not as a logger name."""
    source = f'import logging\nlogger = logging.getLogger("pydra")\n{binding}\n'
    sites = {s.line: s for s in pr.rewrite_file(path, source, _tree({}))[1] if s.cls == "N"}
    assert set(sites) == {2, 3}
    assert (sites[2].reason, sites[3].reason) == ("a logger name", reason)
    with pytest.raises(pr.SiteMoved):
        pr.rewrite_file(path, source.replace(binding, binding.replace('"pydra"', '"x"')), _tree({}))


def test_rewrite_is_deterministic() -> None:
    """Two rewrites are byte-identical, and rewriting the output changes nothing."""
    tree = _tree({"a.py": "import pydra.workers\nfrom pydra.engine import job\nE = 'pydra.engine.run:run'\n"})
    first = pr.rewrite(tree, "1.0", COMMIT, DEPS)
    assert first == pr.rewrite(tree, "1.0", COMMIT, DEPS) == pr.rewrite(first, "1.0", COMMIT, DEPS)


def _tokens(source: str) -> list[str]:
    return [t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)]


def test_rewrite_changes_no_other_token() -> None:
    """A token-level diff against the input changes only the classified sites' lines."""
    source = (
        '"""Doc."""\nimport pydra.workers\nfrom pydra.engine.run import Job\nA = files("pydra")\n'
        'B = parts[:-1] == ["pydra", "x"]\nC = "pydra.engine.run"\nD = 1  # pydra\n'
    )
    _, sites = pr.rewrite_file("a.py", source, _tree({}))
    rewritten = _one("a.py", source)
    edited = {s.line for s in sites if s.old != s.new}
    before, after = _tokens(source), _tokens(rewritten)
    lines = [t.start[0] for t in tokenize.generate_tokens(io.StringIO(source).readline)]
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes():
        if tag != "equal":
            assert {lines[i] for i in range(i1, max(i2, i1 + 1))} <= edited
