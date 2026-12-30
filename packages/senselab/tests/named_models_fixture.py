"""What a source names that a backend should declare: weights by commit, digest or URL, and models given to a loader."""

import ast
import importlib.util
import re
from collections.abc import Iterable, Iterator
from itertools import zip_longest
from pathlib import Path

PINNED = re.compile(r"\b(?:[0-9a-f]{40}|[0-9a-f]{64})\b|\w+://[^\s/]|\bhf\.co/")
"""A commit, a sha256 or a URL, anywhere in a string."""
REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+(@\S+)?")
LOADERS = frozenset(
    {
        "from_pretrained",
        "from_hparams",
        "snapshot_download",
        "hf_hub_download",
        "hf_hub_url",
        "cached_file",
        "pipeline",
        "create_model",
        "load_url",
        "load_state_dict_from_url",
        "download_url_to_file",
        "urlretrieve",
        "urlopen",
    }
)
"""The calls that fetch weights by a name given to them."""
OF_ONE_FILE = frozenset({"hf_hub_download", "hf_hub_url", "cached_file"})
"""The loaders whose second argument, `filename`, is a file of the repo."""


def _documentation(tree: ast.AST) -> set[int]:
    bare = (n.value for n in ast.walk(tree) if isinstance(n, ast.Expr))
    return {id(value) for value in bare if isinstance(value, ast.Constant)}


def _strings(node: ast.AST) -> Iterator[ast.Constant]:
    yield from (n for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def _loader(call: ast.Call) -> bool:
    return ast.unparse(call.func).endswith("hub.load") or _called(call) in LOADERS


def _called(call: ast.Call) -> str | None:
    return getattr(call.func, "attr", getattr(call.func, "id", None))


def named_models(source: str) -> set[str]:
    """Return what `source` names outside its documentation: pinned weights, and a repo or `revision` a loader is given.

    A loader's argument is read where it is a literal, or a name the module gives a literal.
    """
    tree = ast.parse(source)
    ignored = _documentation(tree)
    found = {str(n.value) for n in _strings(tree) if id(n) not in ignored and PINNED.search(str(n.value))}
    given = {
        target.id: node.value.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and isinstance(node.value.value, str)
    }
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and _loader(n)):
        names = (None, "filename") if _called(call) in OF_ONE_FILE else ()
        given_to = [*zip_longest(names, call.args), *((k.arg, k.value) for k in call.keywords)]
        for name, value in given_to:
            if name == "filename":
                continue
            text = value.value if isinstance(value, ast.Constant) else given.get(getattr(value, "id", ""))
            if isinstance(text, str) and (
                name == "revision" or REPO.fullmatch(text) or _called(call) == "create_model"
            ):
                found.add(text)
    return found


def _file(module: str) -> Path | None:
    try:
        found = importlib.util.find_spec(module)
    except ModuleNotFoundError:
        return None
    return Path(found.origin) if found is not None and found.origin and found.origin.endswith(".py") else None


def _imported(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module
            yield from (f"{node.module}.{a.name}" for a in node.names)


def imported_files(modules: Iterable[str], package: str) -> dict[str, Path]:
    """Return the source files of `modules` and of every module under `package` they import, by module name."""
    files: dict[str, Path] = {}
    waiting = list(modules)
    while waiting:
        module = waiting.pop()
        path = None if module in files else _file(module)
        if path is None:
            continue
        files[module] = path
        waiting += [m for m in _imported(ast.parse(path.read_text("utf-8"))) if m.split(".")[0] == package]
    return files
