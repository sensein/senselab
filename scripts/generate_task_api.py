"""Generate `senselab/_api/generated.py`, the task classes and functions, from the task declarations.

uv run python scripts/generate_task_api.py          # write the module
uv run python scripts/generate_task_api.py --check  # exit 1 if the committed module differs
"""

import argparse
import importlib
import json
import math
import sys
import textwrap
import types
import typing
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, Registry, TaskSpec
from senselab_core.kernel.declare import kernel_types

from senselab._api.call import callable_names
from senselab._api.describe import input_texts, limits_of, task_text
from senselab._api.information import ABOUT
from senselab._api.modules import DECLARATION_MODULES
from senselab._api.packaged import CATALOGUE

OUTPUT = Path(__file__).resolve().parents[1] / "packages" / "senselab" / "src" / "senselab" / "_api" / "generated.py"
DOC_WIDTH = 100
"""The characters of a line of a generated docstring, before its indent."""
LINE_WIDTH = 120
"""The line length of `ruff format`, past which it wraps an import."""
RESERVED = frozenset({"self", "model", "backend_params"})
_SCALARS = (bool, int, float, str)


class _Imports:
    def __init__(self) -> None:
        self.names: dict[str, set[str]] = {}

    def add(self, module: str, name: str) -> None:
        self.names.setdefault(module, set()).add(name)

    def lines(self) -> list[str]:
        found = []
        for module, names in sorted(self.names.items()):
            line = f"from {module} import {', '.join(sorted(names))}"
            if len(line) > LINE_WIDTH:
                line = f"from {module} import (\n" + "".join(f"    {n},\n" for n in sorted(names)) + ")"
            found.append(line)
        return found


def _annotation(t: object, imports: _Imports) -> str:  # noqa: PLR0911 - one return per annotation form
    origin = typing.get_origin(t)
    args = typing.get_args(t)
    if t is None or t is type(None):
        return "None"
    if origin is Annotated:
        return _annotation(args[0], imports)
    if origin is Literal:
        imports.add("typing", "Literal")
        return f"Literal[{', '.join(_literal(a) for a in args)}]"
    if origin in (Union, types.UnionType):
        return " | ".join(_annotation(a, imports) for a in args)
    if origin is not None:
        inner = ", ".join("..." if a is Ellipsis else _annotation(a, imports) for a in args)
        if origin is Mapping or origin is typing.Mapping:
            imports.add("collections.abc", "Mapping")
            return f"Mapping[{inner}]"
        return f"{origin.__name__}[{inner}]"
    assert isinstance(t, type), f"unrenderable annotation {t!r}"
    if t.__module__ == "builtins":
        return t.__name__
    return _named(t, imports)


def _named(t: type, imports: _Imports) -> str:
    if "<locals>" in t.__qualname__:
        raise ValueError(f"{t.__module__}.{t.__qualname__} is not importable; declare it at module level")
    imports.add(t.__module__, t.__qualname__.split(".")[0])
    return t.__qualname__


def _literal(value: object) -> str:
    return json.dumps(value) if isinstance(value, str) else repr(value)


def _default(field: FieldInfo, imports: _Imports) -> str | None:
    """The source of a field's default: `None` if it has none, `UNSET` if it is not a literal."""
    d = field.default
    if d is PydanticUndefined:
        return None if field.is_required() else "UNSET"
    if isinstance(d, Enum):
        return _member(d, imports)
    if d is None or (isinstance(d, _SCALARS) and not (isinstance(d, float) and not math.isfinite(d))):
        return _literal(d)
    if isinstance(d, tuple) and all(x is None or isinstance(x, (*_SCALARS, Enum)) for x in d):
        return (
            "("
            + ", ".join(_member(x, imports) if isinstance(x, Enum) else _literal(x) for x in d)
            + ("," if len(d) == 1 else "")
            + ")"
        )
    return "UNSET"


def _member(value: Enum, imports: _Imports) -> str:
    return f"{_named(type(value), imports)}.{value.name}"


def _port_annotation(spec: TaskSpec, port: str, imports: _Imports) -> str:
    kernel = kernel_types().get(spec.inputs[port])
    absent = f" | {_named(Absent, imports)}" if spec.absent.get(port) == "accept" else ""
    if kernel is None:
        return f"object{absent}"
    imports.add("os", "PathLike")
    return f"{_named(kernel, imports)}{absent} | str | PathLike[str]"


def _signature(defs: str, head: list[str], keyword: list[str], returns: str, indent: str = "") -> list[str]:
    items = [*head, *(["*"] if keyword else []), *keyword]
    return [f"{indent}{defs}(", *(f"{indent}    {i}," for i in items), f"{indent}) -> {returns}:"]


def _call(callee: str, args: list[str], indent: str) -> list[str]:
    return [f"{indent}{callee}(", *(f"{indent}    {a}," for a in args), f"{indent})"]


def _mapping(names: list[str]) -> list[str]:
    """The lines of a dict literal `{"n": n, ...}`, exploded so its layout never depends on the formatter."""
    return ["{", *(f'    "{n}": {n},' for n in names), "}"] if names else ["{}"]


def _said(spec: TaskSpec, registry: Registry) -> list[str]:
    """Return the lines that say what `spec` does, takes and gives and where it fails; none if no module declares it."""
    if not (text := task_text(spec.name, registry)):
        return []
    lines = [*_wrapped(text.split("\n\n")[0], "", ""), ""]
    if about := ABOUT.get(spec.name):
        lines += [
            "Limits:",
            *(w for t in limits_of(about, spec, registry.backends(spec.name)) for w in _wrapped(f"- {t}", "    ", " " * 6)),
            "",
        ]
        measures = {port: output.measures for port, output in about.outputs.items()}
        for title, texts in (("Args", input_texts(spec, about)), ("Outputs", measures)):
            lines += [f"{title}:", *(w for p, t in texts.items() for w in _wrapped(f"{p}: {t}", "    ", " " * 8)), ""]
    return [*lines, f'`senselab.describe("{spec.name}")` has every setting, with its default and range.']


def _wrapped(text: str, first: str, rest: str) -> list[str]:
    words = " ".join(text.split())
    return textwrap.wrap(
        words, DOC_WIDTH, initial_indent=first, subsequent_indent=rest, break_long_words=False, break_on_hyphens=False
    )


def _quoted(doc: list[str]) -> list[str]:
    """Return the lines of `doc` as an indented docstring."""
    lines = [f'    """{doc[0]}', *(f"    {line}" if line else "" for line in doc[1:])]
    return [*lines, '    """'] if len(lines) > 1 else [f'{lines[0]}"""']


def _render_task(spec: TaskSpec, imports: _Imports, said: list[str]) -> tuple[list[str], str, str]:
    qualified, function = callable_names(spec)
    *namespace, segment = spec.name.split(".")
    cls, func = qualified.rsplit(".", 1)[-1], segment
    ports = list(spec.inputs)
    fields = spec.params.model_fields
    refused = sorted(n for n in {*ports, *fields} if n in RESERVED or not n.isidentifier() or n.startswith("_"))
    if refused:
        raise ValueError(f"task {spec.name!r}: names {refused} are reserved, not identifiers, or start with '_'")
    for module, name in (
        ("senselab._api.call", "ConfiguredTask"),
        ("senselab._api.call", "checked"),
        ("senselab_core.runtime.call", "Result"),
        ("senselab_core.runtime.call", "TaskCall"),
        ("senselab_core.kernel.dataset", "Dataset"),
        ("senselab_core.runtime.execution.results", "ResultSet"),
        ("senselab._api.call", "UNSET"),
        ("senselab_core.kernel.identity", "ModelRef"),
        ("collections.abc", "Mapping"),
        ("typing", "Any"),
    ):
        imports.add(module, name)
    params, optional = [], []
    for name, field in fields.items():
        default = _default(field, imports)
        annotated = f"{name}: {_annotation(field.annotation, imports)}"
        params.append(annotated if default is None else f"{annotated} = {default}")
        optional.append(f"{annotated} = UNSET")
    data = [f"{p}: {_port_annotation(spec, p, imports)}{' | None = None' * (p in spec.optional)}" for p in ports]
    backend = "backend_params: Mapping[str, Any] | None = None"
    model = "model: ModelRef | str | None = None"
    summary = f"{spec.name} v{spec.version} ({spec.kind}): {', '.join(ports)} -> {', '.join(spec.outputs)}."
    names = list(fields)
    names_of_models = [e.name for e in CATALOGUE.entries if e.name and spec.name in e.tasks]
    if names_of_models:
        imports.add("senselab._api.model_names", "Models")
        imports.add("senselab._api.model_names", "with_models")
    named = f"The configured, immutable task {summary}"
    pointer = f"`help(senselab.{function})` says what it takes and gives and where it fails."
    of_class = [*said[: said.index("")], "", named, pointer] if said else [named]
    run = f"Run `{qualified}` on the inputs: exactly `{qualified}(model, **params)(...)`."
    doc = [*said, "", run] if said else [run]
    lines = [
        f"class {cls}(ConfiguredTask):",
        *_quoted(of_class),
        "",
        f'    name = "{spec.name}"',
        "",
        *_models(spec.name, names_of_models),
        *_signature("def __init__", ["self", model], [*params, backend], "None", "    "),
        '        """Configure the task; params are validated now."""',
        "        super().__init__(",
        "            model,",
        *_dict_arg(names, "            "),
        "            backend_params,",
        "        )",
        "",
        *_signature("def with_params", ["self"], optional, f'"{qualified}"', "    "),
        '        """Return a new task with these params changed; this one is unchanged."""',
        "        return self._replace(",
        *_dict_arg(names, "            "),
        "        )",
        "",
        *_signature("def call", ["self", *data], [], "TaskCall", "    "),
        '        """Return the validated call of this task on the inputs."""',
        "        return self._call(",
        *_dict_arg(ports, "            "),
        "        )",
        "",
        *_signature("def __call__", ["self", *data], [], "Result", "    "),
        '        """Run this task on the inputs on a warm pool and return its one result."""',
        "        return self._run(",
        *_dict_arg(ports, "            "),
        "        )",
        "",
        *_signature(
            "def map",
            ["self", "dataset: Dataset"],
            ["bind: Mapping[str, str] | None = None"],
            "ResultSet",
            "    ",
        ),
        '        """Run this task on every record of the dataset and return its `ResultSet`.',
        "",
        "        A port reads `bind[port]`, else the record input of its name; the one port with neither reads the",
        "        records' single input when no other port reads it. Kernel values in the records stay in memory, so such a",
        "        run cannot be resumed by another process.",
        '        """',
        "        return self._map(dataset, bind)",
        *([""] if namespace else ["", ""]),
        *([f"@with_models({cls}.models)"] if names_of_models else []),
        *(["@staticmethod"] if namespace else []),
        f'@checked("{spec.name}")',
        *_signature(f"def {func}", data, [model, *params, backend], "Result"),
        *_quoted(doc),
        f"    return {_alias(qualified)}(",
        "        model,",
        *(f"        {n}={n}," for n in names),
        "        backend_params=backend_params,",
        f"    )({', '.join(ports)})",
    ]
    return lines, qualified, ".".join([*namespace, func])


def _models(task: str, names: list[str]) -> list[str]:
    """Return the lines of a task class that declare its models by short name; none for a task without models."""
    if not names:
        return []
    members = [f"        {name}: str" for name in names]
    return ["    class _Models(Models):", *members, "", f'    models = _Models("{task}")', ""]


def _alias(qualified: str) -> str:
    """The module-level name of a class or function: a task function calls its class by it, and no port shadows it,
    since none starts with `_`; a namespace package imports its functions by it, so that a type checker has their types.
    """
    return "_" + qualified.replace(".", "_")


def _dict_arg(names: list[str], indent: str) -> list[str]:
    body = _mapping(names)
    if len(body) == 1:
        return [f"{indent}{{}},"]
    return [f"{indent}{body[0]}", *(f"{indent}{b}" for b in body[1:-1]), f"{indent}}},"]


_TASKS = ""
"""The key of a namespace's own tasks in the tree `render` builds; no namespace segment is empty."""


def _blocks(node: Mapping[str, Any], path: str) -> list[str]:
    """The source blocks of a namespace: its tasks, then one class per sub-namespace holding its blocks."""
    blocks = ["\n".join(body) for body in node.get(_TASKS, [])]
    for name in sorted(k for k in node if k != _TASKS):
        inner = _blocks(node[name], f"{path}{name}.")
        indented = ["\n".join(f"    {line}" if line else "" for line in b.split("\n")) for b in inner]
        head = f'class {name}:\n    """The `{path}{name}.*` tasks."""'
        blocks.append(head + "".join(f"\n\n{b}" for b in indented))
    return blocks


def render(registry: Registry = REGISTRY) -> str:
    """Return the source of the generated module for the tasks of `registry`."""
    imports = _Imports()
    tree: dict[str, Any] = {}
    exported: list[str] = []
    for spec in registry.tasks():
        body, cls, func = _render_task(spec, imports, _said(spec, registry))
        node = tree
        for part in spec.name.split(".")[:-1]:
            node = node.setdefault(part, {})
        node.setdefault(_TASKS, []).append(body)
        exported += [cls, func]
    if len(set(exported)) != len(exported):
        raise ValueError(f"two tasks share a class or function name: {sorted(exported)}")
    bodies = _blocks(tree, "")
    head = (
        '"""Task classes and functions generated from the task declarations; do not edit.\n\n'
        'Regenerate with `uv run python scripts/generate_task_api.py`.\n"""\n\n# ruff: noqa'
    )
    modules = [f"import {m}" for m in DECLARATION_MODULES]
    top = sorted({n.split(".", 1)[0] for n in exported})
    names = "".join(f'    "{n}",\n' for n in top)
    all_ = f"__all__ = [\n{names}]" if exported else "__all__: list[str] = []"
    parts = [head, *(["\n".join(modules)] if modules else []), *(["\n".join(imports.lines())] if exported else [])]
    classes = sorted(c for c in exported if c.split(".")[-1][:1].isupper())
    functions = sorted(f for f in exported if "." in f and f not in classes)
    aliases = "".join(f"\n{_alias(c)} = {c}" for c in [*classes, *functions])
    tail = f"\n\n{aliases}" if aliases else ""
    return "\n\n".join(parts) + "\n\n" + all_ + "".join(f"\n\n\n{b}" for b in bodies) + tail + "\n"


def render_namespace(registry: Registry, root: str) -> str:
    """Return the source of the package `senselab.<root>`: its tasks re-exported for type checkers, `__all__` and
    `__dir__` listing them, and `__getattr__` reading them from the generated module."""
    members: set[str] = set()
    functions: set[str] = set()
    for spec in registry.tasks():
        parts = spec.name.split(".")
        if parts[0] != root or len(parts) < 2:
            continue
        qualified, function = callable_names(spec)
        functions |= {function} if len(parts) == 2 else set()
        members |= {parts[1]} if len(parts) > 2 else {qualified.rsplit(".", 1)[-1], function.rsplit(".", 1)[-1]}
    names = sorted(members)
    exported = "".join(f'    "{n}",\n' for n in names)
    imported = {f.rsplit(".", 1)[-1]: _alias(f) for f in sorted(functions)}
    imports = "".join(f"    from senselab._api.generated import {a} as {n}\n" for n, a in imported.items())
    aliases = "".join(f"    {n} = _namespace.{n}\n" for n in names if n not in imported)
    return (
        f'"""The `{root}.*` tasks, generated from the declarations; do not edit.\n\n'
        'Regenerate with `uv run python scripts/generate_task_api.py`.\n"""\n\n'
        "# ruff: noqa\n\n"
        "from typing import TYPE_CHECKING, Any\n\n"
        "from senselab._api.namespaces import generated_attribute\n\n"
        f"__all__ = [\n{exported}]\n\n"
        "if TYPE_CHECKING:\n"
        f"    from senselab._api.generated import {root} as _namespace\n"
        f"{imports}\n"
        f"{aliases}\n\n"
        "def __getattr__(name: str) -> Any:\n"
        f'    """Return the generated task class or function `name` of `{root}`."""\n'
        f'    return generated_attribute("{root}", name)\n\n\n'
        "def __dir__() -> list[str]:\n"
        '    """Return the module\'s names and its tasks."""\n'
        "    return sorted({*globals(), *__all__})\n"
    )


def namespace_outputs(registry: Registry, output: Path) -> dict[Path, str]:
    """Return each namespace package's `__init__.py` beside the generated module `output`, with its source."""
    roots = sorted({s.name.split(".")[0] for s in registry.tasks() if "." in s.name})
    return {output.parents[1] / root / "__init__.py": render_namespace(registry, root) for root in roots}


def is_current(registry: Registry, output: Path) -> bool:
    """Whether `output` holds exactly the module generated from `registry`."""
    return output.exists() and output.read_text() == render(registry)


def main(argv: list[str] | None = None) -> int:
    """Write the module of the declared tasks and its namespace packages, or with `--check` compare them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the module differs")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="the module to write or check")
    args = parser.parse_args(argv)
    for module in DECLARATION_MODULES:
        importlib.import_module(module)
    packages = namespace_outputs(REGISTRY, args.output)
    if args.check:
        stale = [p for p, text in packages.items() if not p.exists() or p.read_text() != text]
        if not is_current(REGISTRY, args.output) or stale:
            print(f"{[args.output, *stale]} out of date; run scripts/generate_task_api.py", file=sys.stderr)
            return 1
        return 0
    args.output.write_text(render(REGISTRY))
    for path, text in packages.items():
        path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
