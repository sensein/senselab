"""Markdown and text of the docs site: guide, task and pipeline pages, `llms.txt` and `llms-full.txt`.

`pages` returns every page; `scripts/build_docs.py` renders them to HTML and writes the machine-readable files.
"""

import importlib
import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from senselab._api.describe import packaged_pipelines
from senselab.reference._catalog import MODALITIES, catalogue
from senselab.reference._render import table

SOURCES = "docs_site"
"""The checkout directory of the hand-written pages and the quick start script."""

HAND_WRITTEN = ("index", "install", "quickstart", "concepts", "tasks", "pipelines")
"""The hand-written pages, by file stem, in navigation order."""

_INCLUDE = re.compile(r"<!-- generated: ([a-z_]+) -->")


@dataclass(frozen=True)
class Page:
    """One page of the site: its HTML path from the site root, its title, its markdown and its one-line summary."""

    path: str
    title: str
    markdown: str
    summary: str

    @property
    def markdown_path(self) -> str:
        """The path of the page's markdown beside its HTML."""
        return self.path.removesuffix(".html") + ".md"


def expand(text: str, includes: Mapping[str, Callable[[], str]]) -> str:
    """Return `text` with each `<!-- generated: name -->` line replaced by `includes[name]()`.

    Raises:
        KeyError: a name is not in `includes`; the message lists those that are.
    """

    def one(found: re.Match[str]) -> str:
        if found[1] not in includes:
            raise KeyError(f"unknown include {found[1]!r}; known: {', '.join(sorted(includes))}")
        return includes[found[1]]()

    return _INCLUDE.sub(one, text)


def _summary(markdown: str) -> str:
    """Return the first paragraph after the title, on one line."""
    paragraphs = [p for p in markdown.split("\n\n") if p.strip() and not p.lstrip().startswith(("#", "<", "|", "`"))]
    return " ".join(paragraphs[0].split()) if paragraphs else ""


def _title(markdown: str) -> str:
    return markdown.split("\n", 1)[0].removeprefix("# ").strip("` ")


def _gb(size: int | None) -> str:
    return "-" if size is None else f"{size / 1e9:.1f} GB"


def _env(env: Mapping[str, Any]) -> str:
    return {"host": "this Python", "isolated": f"own env `{env['name']}`", "server": f"server env `{env['name']}`"}[
        env["kind"]
    ]


def _licence(record: Mapping[str, Any] | None) -> tuple[str, str, str]:
    if record is None:
        return ("unrecorded", "unknown", "unknown")
    return (record["expression"], record["commercial_use"], record["copyleft"])


def _supports(supports: Mapping[str, Sequence[Any]]) -> str:
    """A backend's `supports` as `param: a, b` per param, or `every value` when it declares none."""
    return "; ".join(f"`{k}`: {', '.join(repr(v) for v in vs)}" for k, vs in supports.items()) or "every value"


def _param_rows(params: Mapping[str, Any]) -> str:
    rows = [
        (
            f"`{name}`",
            p["type"],
            "required" if p["required"] else f"`{json.dumps(p['default'])}`",
            p["description"] or "",
        )
        for name, p in params.items()
    ]
    return table(["Param", "Type", "Default", "Meaning"], rows) if rows else "No params."


def task_page(entry: Mapping[str, Any]) -> str:
    """Return the markdown page of one `tasks.json` entry."""
    name = entry["name"]
    inputs = table(
        ["Port", "Type", "Given as"],
        [(f"`{p}`", f"`{v['type']}`", v["given_as"] or "") for p, v in entry["inputs"].items()],
    )
    outputs = table(["Port", "Type"], [(f"`{p}`", f"`{v['type']}`") for p, v in entry["outputs"].items()])
    backends = table(
        ["Backend", "Runs in", "Devices", "GPU memory", "Code licence", "Commercial use", "Copyleft", "Supports"],
        [
            (
                f"`{b['name']}`",
                _env(b["env"]),
                ", ".join(b["devices"]),
                _gb(b["device_memory_bytes"]),
                *_licence(b["license"]),
                _supports(b["supports"]),
            )
            for b in entry["backends"]
        ],
    )
    backend_params = "\n\n".join(
        f'Params of the `{b["name"]}` backend, given as `backend_params={{"{b["name"]}": {{...}}}}`:\n\n'
        + _param_rows(b["params"])
        for b in entry["backends"]
        if b["params"]
    )
    models = table(
        ["Model", "Revision", "Backends", "Licence", "Commercial use", "Gated", "Default"],
        [
            (
                f"`{m['id']}`",
                f"`{m['revision'][:12]}`",
                ", ".join(m["backends"]),
                m["license"]["expression"],
                m["license"]["commercial_use"],
                "yes" if m["license"]["gated"] else "no",
                "yes" if m["default"] else "",
            )
            for m in entry["models"]
        ],
    )
    constraints = "\n".join(f"- `{json.dumps(c)}`" for c in entry["constraints"])
    return f"""# `{name}`

{entry["description"]}

Modality `{entry["modality"]}`, version {entry["version"]}. Machine-readable: [{name}.json]({name}.json), the full
JSON Schema; the [task catalogue](../tasks.json) holds this entry.

## Example

```python
{entry["example"]["python"]}```

The same call as JSON, for an agent or a script: `{json.dumps(entry["example"]["call"])}`.

## Call

`{entry["function"]}(...)` runs the task once. `{entry["class"]}(...)` configures it without running it: call it,
`.map` it over a dataset or add it to a `Pipeline`.

## Inputs

{inputs}

## Outputs

{outputs}

## Params

{entry["params_description"]}

{_param_rows(entry["params"])}

{"Constraints between inputs or params:" + chr(10) * 2 + constraints if constraints else ""}

## Backends

The execution profile picks the backend; `backend_params` tunes it.

{backends}

{backend_params}

## Models

{models if entry["models"] else "This task loads no model."}
"""


def tasks_index(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return the tasks grouped by modality: one table each, a row per task with its summary and backends."""
    sections = []
    for modality in MODALITIES:
        rows = [
            (f"[`{e['name']}`](tasks/{e['name']}.html)", e["summary"], ", ".join(b["name"] for b in e["backends"]))
            for e in entries
            if e["modality"] == modality
        ]
        if rows:
            sections.append(f"## {modality}\n\n{table(['Task', 'What it does', 'Backends'], rows)}")
    return "\n\n".join(sections)


def backends_by_device(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return every backend that is not plain CPU code in this Python: its env, devices and GPU memory."""
    rows = [
        (
            f"[`{e['name']}`](tasks/{e['name']}.html)",
            f"`{b['name']}`",
            _env(b["env"]),
            ", ".join(b["devices"]),
            _gb(b["device_memory_bytes"]),
        )
        for e in entries
        for b in e["backends"]
        if b["env"]["kind"] != "host" or b["devices"] != ["cpu"]
    ]
    return table(["Task", "Backend", "Runs in", "Devices", "GPU memory"], rows)


def pipelines_section() -> str:
    """Return a section per packaged pipeline: what it computes, its ports, how to build it and its graph."""
    sections = []
    for found in packaged_pipelines():
        module = importlib.import_module(f"senselab.pipelines.{found['name']}")
        example = getattr(module, "EXAMPLE", None)
        build = (
            f"{found['name']}.build()"
            if example is None
            else f'{found["name"]}.build(load_profile("run", "default", overrides={example!r}))'
        )
        imports = "" if example is None else "from senselab_core.runtime.layers import load_profile\n"
        ports = ", ".join(f"`{p}` ({t})" for p, t in found["inputs"].items())
        outs = ", ".join(f"`{p}` ({t})" for p, t in found["outputs"].items())
        sections.append(
            f"""## `{found["name"]}`

{inspect.getdoc(module) or ""}

Inputs: {ports}. Outputs: {outs}.

```python
import senselab as sl
{imports}from senselab.pipelines import {found["name"]}

pipeline = {build}
results = sl.run(pipeline, sl.Dataset.layout("path/to/dataset"))
```

The graph it builds:

```text
{found["listing"]}
```"""
        )
    return "\n\n".join(sections)


def pages(root: Path, entries: Sequence[Mapping[str, Any]] | None = None) -> list[Page]:
    """Return every page: the hand-written ones under `root / SOURCES`, includes expanded, then one per task.

    Raises:
        FileNotFoundError: a hand-written page is missing.
        KeyError: a page names an unknown include.
    """
    entries = entries if entries is not None else catalogue()["tasks"]
    source = root / SOURCES
    includes: dict[str, Callable[[], str]] = {
        "quickstart": lambda: f"```python\n{(source / 'quickstart.py').read_text('utf-8').strip()}\n```",
        "tasks": lambda: tasks_index(entries),
        "backends": lambda: backends_by_device(entries),
        "pipelines": pipelines_section,
    }
    found = []
    for stem in HAND_WRITTEN:
        text = expand((source / f"{stem}.md").read_text("utf-8"), includes)
        found.append(Page(f"{stem}.html", _title(text), text, _summary(text)))
    for entry in entries:
        found.append(Page(entry["page"], entry["name"], task_page(entry), entry["summary"]))
    return found


_MACHINE = (
    ("tasks.json", "the task catalogue: per task its modality, ports, params with defaults, backends and models"),
    ("llms-full.txt", "every page below in one plain-text file"),
)
_REFERENCE = (
    ("api/senselab.html", "API reference: the public `senselab` package"),
    ("dev/index.html", "Developer reference: `senselab_core`, `senselab_worker` and their internals"),
)


def llms_txt(found: Sequence[Page], base: str = "") -> str:
    """Return `llms.txt`: the site's title and summary, then links to each page's markdown, `base` prefixed."""
    guides = [p for p in found if not p.path.startswith("tasks/")]
    tasks = [p for p in found if p.path.startswith("tasks/")]

    def links(group: Sequence[Page]) -> str:
        return "\n".join(f"- [{p.title}]({base}{p.markdown_path}): {p.summary}" for p in group)

    def plain(group: Sequence[tuple[str, str]]) -> str:
        return "\n".join(f"- [{path}]({base}{path}): {what}" for path, what in group)

    home = guides[0]
    return f"""# senselab

> {home.summary}

## Docs

{links(guides)}

## Tasks

{links(tasks)}

## Machine-readable

{plain(_MACHINE)}

## Optional

{plain(_REFERENCE)}
"""


def llms_full(found: Sequence[Page]) -> str:
    """Return `llms-full.txt`: every page's markdown, each under a line naming its path."""
    return "\n\n".join(f"<!-- page: {p.markdown_path} -->\n\n{p.markdown.strip()}" for p in found) + "\n"
