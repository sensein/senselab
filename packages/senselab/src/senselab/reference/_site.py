"""The docs site: its guide, question, task and pipeline pages, its menu, `llms.txt` and `llms-full.txt`.

`pages` returns every page; `scripts/build_docs.py` renders them to HTML and writes the machine-readable files.
"""

import ast
import hashlib
import importlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.config import load_yaml
from senselab_core.runtime.envs import lock_file_sha
from senselab_core.runtime.training_data import WORDS

from senselab._api.describe import COUNTS_NOTE, models
from senselab._api.information import EXAMPLE_DATASET
from senselab._api.information.diagrams import DIAGRAMS
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import env_lock
from senselab.reference import _comparisons, _robustness
from senselab.reference._catalog import MODALITIES, catalogue
from senselab.reference._diagram import ran_flowchart
from senselab.reference._render import fold, linked, table

SOURCES = "docs_site"
"""The checkout directory of the hand-written pages, the quick start and the question examples."""

EXAMPLES = "examples"
"""The directory under `SOURCES` of the runnable examples, `<question id>.py` and `pipeline_<name>.py`."""

PIPELINE_EXAMPLE = "pipeline_"
"""What the file name of a pipeline's example starts with, before the pipeline's name."""

OUTPUTS = "example_outputs"
"""The directory under `SOURCES` of the CPU examples' records, `<question id>.json`, fetched from CI."""

RECORDS = "example_records"
"""The directory under `SOURCES` of the GPU examples' records, `<question id>.json`, made on a cluster and committed."""

FROM_1X = "from_1x.yaml"
"""The file under `SOURCES` mapping each 1.x audio task to its 2.x counterpart."""

FROM_1X_STATUSES = ("same", "renamed or merged", "partial", "planned", "not planned yet", "dropped")
"""The statuses a row of `FROM_1X` may have."""
_FROM_1X_KEYS = frozenset({"area", "1x", "tasks", "in_2x", "status", "note"})

HAND_WRITTEN = (
    "index",
    "install",
    "quickstart",
    "concepts",
    "pipelines",
    "tasks",
    "runs_on",
    "comparisons",
    "network",
    "sharing_errors",
    "from_1x",
)
"""The hand-written pages, by file stem."""

_INCLUDE = re.compile(r"<!-- generated: ([a-z_0-9]+) -->")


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


def _gb(size: int | None, devices: Sequence[str]) -> str:
    """The declared GPU memory; for a CUDA backend that declares none, `not declared`."""
    if size is None:
        return "not declared" if "cuda" in devices else "-"
    return f"{size / 1e9:.1f} GB"


def _env(env: Mapping[str, Any]) -> str:
    return {"host": "this Python", "isolated": f"own env `{env['name']}`", "server": f"server env `{env['name']}`"}[
        env["kind"]
    ]


def _license(record: Mapping[str, Any] | None) -> tuple[str, str, str]:
    if record is None:
        return ("unrecorded", "unknown", "unknown")
    return (record["expression"], record["commercial_use"], record["copyleft"])


def _when(values: Mapping[str, Sequence[Any]]) -> str:
    """The params a companion is loaded for, as `_supports`, or `every call`."""
    return _supports(values) if values else "every call"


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


def _code(text: str, language: str = "python") -> str:
    return f"```{language}\n{text.rstrip()}\n```"


def _what_you_get(entry: Mapping[str, Any]) -> str:
    """The outputs: what each measures, its units, its time resolution, its stored unit fields and its columns."""
    parts = []
    for port, out in entry["outputs"].items():
        stored = ", ".join(f"`{name}` ({unit})" for name, unit in out["fields"].items())
        columns = [
            fold(
                f"{len(cols)} columns from the <code>{backend}</code> backend, with their units",
                table(["Column", "Unit"], [(f"`{c}`", u) for c, u in cols.items()]),
            )
            for backend, cols in out["columns"].items()
        ]
        held = [f"- **Units:** {out['units']}", f"- **Time resolution:** {out['resolution']}"]
        held += [f"- **Stored as:** {stored}"] if stored else []
        measures = [out["measures"]] if len(entry["outputs"]) > 1 else []
        parts += [f"### `{port}` ({out['type']})", *measures, "\n".join(held), *columns]
    return "\n\n".join(parts)


def _refused(entry: Mapping[str, Any]) -> str:
    return ", ".join(f"`{name}`" for name in entry["refused_by_default"])


def _companions(entry: Mapping[str, Any]) -> str:
    """Return the table of the models the backends of `entry` load by themselves, with their terms."""
    return table(
        ["Model", "Backend", "Role", "Loaded for", "License", "Training data", "Commercial use"],
        [
            (
                f"`{c['model']}`",
                b["name"],
                c["role"],
                _when(c["when"]),
                _license(c["license"])[0],
                linked(c["training_data"]["text"]),
                _license(c["license"])[1],
            )
            for b in entry["backends"]
            for c in b["companions"]
        ],
    )


def _choosing(entry: Mapping[str, Any]) -> str:
    """The backends with when to pick each, then the models and companions with their licenses."""
    backends = table(
        [
            "Backend",
            "Pick it when",
            "Runs in",
            "Devices",
            "GPU memory",
            "Code: commercial use",
            "Models: commercial use",
        ],
        [
            (
                f"`{b['name']}`" + ("" if b["stack"] == b["name"] else f" (stack `{b['stack']}`)"),
                b["choose_when"],
                _env(b["env"]),
                ", ".join(b["devices"]),
                _gb(b["device_memory_bytes"], b["devices"]),
                _license(b["license"])[1],
                ", ".join(
                    sorted(
                        {m["license"]["commercial_use"] for m in entry["models"] if b["name"] in m["backends"]}
                        | {_license(c["license"])[1] for c in b["companions"]}
                    )
                )
                or "-",
            )
            for b in entry["backends"]
        ],
    )
    models = table(
        [
            "Name",
            "Default",
            "License",
            "Training data",
            "Commercial use",
            "Runs by default",
            "Sign-up",
            "GPU",
            "What it gives",
            "Longest input",
            "Backends",
            "Model",
        ],
        [
            (
                f"`{m['name']}`",
                "yes" if m["default"] else "",
                m["license"]["expression"],
                linked(m["training_data"]["text"]),
                m["license"]["commercial_use"],
                "refused until you allow it" if m["refused"] else "yes",
                "needed" if m["license"]["gated"] else "no",
                m["gpu"],
                m["gives"],
                "-" if m["max_input_s"] is None else f"{m['max_input_s']:g} s",
                ", ".join(m["backends"]),
                f"`{m['ref']}`",
            )
            for m in entry["models"]
        ],
    )
    pick = (
        f"Name a model as `model=sl.{entry['name']}.models.<name>`, or give its id and commit as the last column of "
        f"the table below writes it; `print(sl.{entry['name']}.models)` shows the table in short. The model picks the "
        "backend: among backends that "
        "serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another "
        "([Concepts](../concepts.html#choosing-a-backend))."
    )
    companions = _companions(entry)
    beside = "Models a backend loads by itself, which a call does not name:"
    why = entry["default_model_why"]
    chosen = f"**The default model.** {why} [How to choose another](../concepts.html#default-models)." if why else ""
    parts = [
        *([*filter(None, (chosen, pick)), backends, f"Models:\n\n{models}"] if entry["models"] else [backends]),
        *([f"{beside}\n\n{companions}"] if any(b["companions"] for b in entry["backends"]) else []),
    ]
    parts = parts if len(parts) > 1 else [backends, "This task loads no model."]
    if entry["refused_by_default"]:
        parts.append(
            f"Refused until you allow it, for its license: {_refused(entry)}. "
            "[Licenses](../concepts.html#licenses) says why and how."
        )
    return "\n\n".join(parts)


def _api_details(entry: Mapping[str, Any]) -> str:
    """The call, ports, params, constraints, backend licenses and backend params."""
    name = entry["name"]
    inputs = table(
        ["Port", "Type", "Given as"],
        [(f"`{p}`", f"`{v['type']}`", v["given_as"] or "") for p, v in entry["inputs"].items()],
    )
    licenses = table(
        ["Backend", "Version", "Code license", "Copyleft", "Supports"],
        [
            (f"`{b['name']}`", b["version"], *_license(b["license"])[::2], _supports(b["supports"]))
            for b in entry["backends"]
        ],
    )
    backend_params = "\n\n".join(
        f'Params of the `{b["name"]}` backend, given as `backend_params={{"{b["name"]}": {{...}}}}`:\n\n'
        + _param_rows(b["params"])
        for b in entry["backends"]
        if b["params"]
    )
    constraints = "\n".join(f"- `{json.dumps(c)}`" for c in entry["constraints"])
    sections = [
        entry["description"],
        f"`{entry['function']}(...)` runs the task once. `{entry['class']}(...)` configures it without running it: "
        "call it, `.map` it over a dataset or add it to a `Pipeline`."
        + (
            ""
            if any(v["type"].startswith("list[") for v in entry["inputs"].values())
            else f" The same call as JSON, for an agent or a script: `{json.dumps(entry['example']['call'])}`."
        ),
        f"### Inputs\n\n{inputs}",
        f"### Settings\n\n{entry['params_description']}\n\n{_param_rows(entry['params'])}",
        f"Constraints between inputs or settings:\n\n{constraints}" if constraints else "",
        f"### Settings of one backend\n\n{backend_params}" if backend_params else "",
        f"### Versions and licenses of the code\n\n{licenses}",
        f"### Machine-readable\n\n[{name}.json]({name}.json) is the full JSON Schema; "
        "the [task catalogue](../tasks.json) "
        f"holds this page's entry. Version {entry['version']}.",
    ]
    return "\n\n".join(s for s in sections if s)


DEVICES = {"cpu": "CPU", "cuda": "NVIDIA GPU", "mps": "Apple GPU"}
"""The name of each device, in the order a page lists them."""


def _glance(entry: Mapping[str, Any], compared: str) -> str:
    """Return the facts to choose a task by: where it runs, its default model with the terms, what is refused."""
    devices = {device for b in entry["backends"] for device in b["devices"]}
    default = [m for m in entry["models"] if m["default"]]
    if default:
        [model] = default
        sign_up = "needs a sign-up" if model["license"]["gated"] else "no sign-up"
        used = f"`{model['id']}`, {model['license']['expression']}, {sign_up}"
        used += f"; commercial use: {model['license']['commercial_use']}"
        used += f"; training data: {WORDS[model['training_data']['known']]}"
    else:
        alone = any(b["companions"] for b in entry["backends"])
        no_choice = "none to choose; a backend loads its own, listed below" if alone else "this task loads no model"
        needs_none = next((b["name"] for b in entry["backends"] if not b["models"]), None)
        unnamed = f"none; without one, `{needs_none}` runs, which needs no model" if needs_none else "none, so name one"
        used = unnamed if entry["models"] else no_choice
    facts = {
        "Runs on": ", ".join(name for device, name in DEVICES.items() if device in devices),
        "Default model": used,
        "Refused until you allow it": f"{_refused(entry)} ([why and how](../concepts.html#licenses))"
        if entry["refused_by_default"]
        else "",
        "Compared with other tools": compared,
        "Tried on": f"[recordings of many kinds](../runs_on.html#{_robustness.anchor(entry['name'])})",
    }
    listed = "\n".join(f"- **{name}:** {fact}" for name, fact in facts.items() if fact)
    return f'<div class="glance" markdown="1">\n\n{listed}\n\n</div>'


def question_path(question: str) -> str:
    """Return the path of the page of the question named `question`, from the site root."""
    return f"questions/{question}/index.html"


def task_page(
    entry: Mapping[str, Any], questions: Mapping[str, str] | None = None, compared: Sequence[tuple[str, str]] = ()
) -> str:
    """Return the markdown page of one `tasks.json` entry: what it answers and gives first, programming details last.

    `compared` has the name and title of each comparison the task is in.
    """
    beside = ", ".join(f"[{title}](../comparisons.html#{name})" for name, title in compared)
    asked = questions or {}
    answers = ", ".join(f"[{asked.get(q, q)}](../{question_path(q)})" for q in entry["questions"])
    counts = [limit for limit in entry["limits"] if limit.startswith(COUNTS_NOTE)]
    limits = "\n".join(f"- {limit}" for limit in entry["limits"] if limit not in counts)
    counted = f"\n\n### What the record of a result counts\n\n- {counts[0]}" if counts else ""
    measured = f"\n\nMeasured beside other tools on the same public data: {beside}." if beside else ""
    return f"""# `{entry["name"]}`

{gives(entry)}

**Helps answer:** {answers}

**Used for:** {entry["research_use"]}

{_glance(entry, beside)}

## What you get

{_what_you_get(entry)}

## Example

{_code(entry["example"]["python"])}

## Limits and accuracy

{limits}{measured}

<a id="choosing-a-backend"></a>

## {"Choosing a model" if entry["models"] else "How it is computed"}

{_choosing(entry)}

<a id="api-details"></a>

## Settings and programming details

{_api_details(entry)}{counted}
"""


def gives(entry: Mapping[str, Any]) -> str:
    """Return what a task gives, in plain words: what its first output measures."""
    return str(next(iter(entry["outputs"].values()))["measures"])


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`])")


def _first_sentence(text: str) -> str:
    return _SENTENCE.split(text, maxsplit=1)[0]


def git(root: Path, *args: str) -> str:
    """Return the stripped output of `git <args>` in the checkout at `root`."""
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def source_commit(root: Path) -> str:
    """Return the commit a build or record is made from: `SOURCE_COMMIT` (a pull request's head), else `HEAD`."""
    return os.environ.get("SOURCE_COMMIT") or git(root, "rev-parse", "HEAD")


RUNS_ON = re.compile(r"^# runs-on: (cpu|gpu)\b(.*)$", re.MULTILINE)
"""The line of an example stating where it runs, and what else it needs."""

_CI_RUN = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+/actions/runs/\d+")


def record_path(root: Path, question: str, source: str) -> Path:
    """Return where the record of example `question` is read: `RECORDS` for a GPU example, else `OUTPUTS`."""
    found = RUNS_ON.search(source)
    folder = RECORDS if found is not None and found[1] == "gpu" else OUTPUTS
    return root / SOURCES / folder / f"{question}.json"


def check_records(root: Path) -> None:
    """Refuse a committed record (`RECORDS`) that is not of a GPU example.

    Raises:
        ValueError: a record's example is missing or does not run on a GPU; the message names the record.
    """
    for record in sorted((root / SOURCES / RECORDS).glob("*.json")):
        example = root / SOURCES / EXAMPLES / f"{record.stem}.py"
        source = example.read_text("utf-8") if example.is_file() else ""
        if record_path(root, record.stem, source) != record:
            raise ValueError(f"{record.relative_to(root)} is committed for an example that does not run on a GPU")


def example_slot(root: Path, question: str, tasks: Mapping[str, Mapping[str, Any]], output_first: bool = False) -> str:
    """Return the runnable example of `question`, `SOURCES/EXAMPLES/<question>.py`, with its recorded output.

    Without an example file, a note that one is being prepared. `tasks` are the catalogue entries by task name. With
    `output_first`, the output leads and the code is under a line that opens it.
    """
    path = root / SOURCES / EXAMPLES / f"{question}.py"
    if not path.is_file():
        return "_A worked example on a public recording is being prepared._"
    source = path.read_text("utf-8")
    repo = EXAMPLE_DATASET[0]
    said = (
        f"Example (`{path.relative_to(root)}`), reading the public [{repo}](https://huggingface.co/datasets/{repo}) "
        "dataset at a pinned commit:"
    )
    record = record_path(root, question, source)
    if output_first:
        ran, output = _recorded(record, source, tasks)
        about = (ast.get_docstring(ast.parse(source)) or "").strip()
        body = "\n\n".join(part for part in (said, _code(source), ran) if part)
        return f"{about}\n\n{output}\n\n{fold('The code of this run', body)}"
    return f"{said}\n\n{_code(source)}\n\n{recorded_output(record, source, tasks)}"


def _longest_run(text: str, mark: str) -> int:
    return max((len(run) for run in re.findall(f"{re.escape(mark)}+", text)), default=0)


def _text(value: object) -> str:
    """Return `value` as a markdown code span, which markdown renders as literal text.

    The span's backticks outnumber any run of them in the value, and a line break becomes a space.
    """
    text = " ".join(str(value).splitlines())
    ticks = "`" * (_longest_run(text, "`") + 1)
    pad = " " if text.startswith("`") or text.endswith("`") or not text.strip() else ""
    return f"{ticks}{pad}{text}{pad}{ticks}"


def _literal_block(text: str) -> str:
    """Return `text` as a fenced block whose fence is longer than any backtick run in it: literal in markdown."""
    fence = "`" * max(3, _longest_run(text, "`") + 1)
    return f"{fence}text\n{text.rstrip()}\n{fence}"


def _call_text(call: Mapping[str, Any]) -> str:
    default = "" if call.get("model_given") else ", the default"
    model = f", model {_text(call['model'])}{default}" if call.get("model") else ""
    backend = f"{_text(call['backend'])} v{_text(call['backend_version'])}"
    return f"{_text(call['task'])} v{_text(call['version'])} on {backend} ({_text(call['device'])}{model})"


def _outdated(call: Mapping[str, Any], tasks: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return how the declarations `call` was recorded with differ from this build's."""
    name = call["task"]
    entry = tasks.get(name)
    if entry is None:
        return [f"recorded with {_text(name)}, which this build does not have"]
    found = []
    if call["version"] != entry["version"]:
        found.append(
            f"recorded with {_text(name)} v{_text(call['version'])}; this build has v{_text(entry['version'])}"
        )
    backend = next((b for b in REGISTRY.backends(name) if b.name == call["backend"]), None)
    if backend is None:
        return [*found, f"recorded with backend {_text(call['backend'])}, which this build does not have"]
    used = f"backend {_text(backend.name)}"
    if call["backend_version"] != backend.version:
        found.append(
            f"recorded with {used} v{_text(call['backend_version'])}; this build has v{_text(backend.version)}"
        )
    if call["env_lock"] != lock_file_sha(env_lock(backend)):
        found.append(f"recorded with another {_text(backend.name)} environment lock")
    default = entry["default_model"]
    if not call["model_given"] and call["model"] != default:
        found.append(f"recorded with model {_text(call['model'])}; this build's default is {_text(default)}")
    return found


def recorded_output(path: Path, source: str, tasks: Mapping[str, Mapping[str, Any]]) -> str:
    """Return the record at `path` of the example `source`: what ran, then its output, as `_recorded` gives them."""
    ran, output = _recorded(path, source, tasks)
    return "\n\n".join(part for part in (ran, output) if part)


def _stale(run: Mapping[str, Any], source: str) -> bool:
    """Return whether the record `run` is of another example source than `source`, or of another dataset revision."""
    made_from = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return bool(run["example_sha256"] != made_from or run["dataset"]["revision"] != EXAMPLE_DATASET[1])


def _recorded(path: Path, source: str, tasks: Mapping[str, Mapping[str, Any]]) -> tuple[str, str]:
    """Return what ran and the output of the record at `path` of the example `source`, as this build may show them.

    A record of another example source or dataset revision is stale and its output is not shown. Otherwise the output,
    with what ran: the commit run (a pull request's merge commit) and the one it was built from, the dataset revision
    and each call's task, backend, device and model. A call whose task or backend version, env lock or default model
    is not the one `tasks` (the catalogue entries by name) and this checkout declare says which, and so does a record
    from a checkout with local modifications. Every field is a code span or a fenced block, so markdown renders it as
    text.
    """
    if not path.is_file():
        return "", "_Its output has not been recorded in this build._"
    run = json.loads(path.read_text("utf-8"))
    if _stale(run, source):
        return "", "_Its last recorded output is stale: it was made from another version of this example or dataset._"
    ci_run = run.get("ci_run")
    if ci_run and _CI_RUN.fullmatch(str(ci_run)):
        where = f"[CI run]({ci_run})"
    else:
        where = f"a run on {_text(run['platform']['system'])}"
    if run["returncode"] != 0:
        return "", f"_This example failed when last run ({where}, exit {_text(run['returncode'])})._"
    notes = list(dict.fromkeys(note for c in run["calls"] for note in _outdated(c, tasks)))
    if run["dirty"]:
        notes.append("recorded from a checkout with local modifications")
    calls = "; ".join(_call_text(c) for c in run["calls"])
    note = f"**Note: {'; '.join(notes)}.**\n\n" if notes else ""
    ran = (
        f"Output, recorded by {where} on {_text(run['started'])}: senselab {_text(run['senselab_commit'][:12])} "
        f"(built from {_text(run['source_commit'][:12])}), dataset revision {_text(run['dataset']['revision'][:12])}; "
        f"calls: {calls}."
    )
    return ran, f"{note}{_literal_block(str(run['stdout']))}"


_LOCAL_LINK = re.compile(r"\]\((?![a-z]+:|[#/])")


def _from(up: str, markdown: str) -> str:
    """Return `markdown`, whose links are relative to the site root, with each link prefixed by `up`."""
    return _LOCAL_LINK.sub(f"]({up}", markdown)


def question_page(
    question: Mapping[str, Any],
    document: Mapping[str, Any],
    root: Path,
    compared: Mapping[str, Sequence[tuple[str, str]]],
) -> str:
    """Return the page of one question: what senselab gives, its tasks and pipelines, comparisons and an example."""
    tasks = {t["name"]: t for t in document["tasks"]}
    needs = {p["name"]: p["need"] for p in document["pipelines"]}
    primary = [t for t in question["tasks"] if tasks[t]["questions"][0] == question["id"]]
    also = ", ".join(f"[`{t}`](tasks/{t}.html)" for t in question["tasks"] if t not in primary)
    beside = dict(pair for t in question["tasks"] for pair in compared.get(t, ()))
    pipelines = "\n".join(f"- [`{p}` pipeline](pipelines.html#{p}): {needs[p]}" for p in question["pipelines"])
    rows = [(f"[`{t}`](tasks/{t}.html)", _first_sentence(gives(tasks[t]))) for t in primary]
    listed = "\n".join(f"- [{title}](comparisons.html#{name})" for name, title in beside.items())
    parts = [
        f"# {question['question']}",
        question["answer"],
        f"## Tasks\n\n{table(['Task', 'What it gives'], rows)}",
        f"Also useful here: {also}." if also else "",
        f"## Ready-made pipelines\n\n{pipelines}" if pipelines else "",
        f"## Compared on the same public data\n\n{listed}" if listed else "",
    ]
    up = "../" * question_path(question["id"]).count("/")
    return "\n\n".join(
        [
            *(_from(up, part) for part in parts if part),
            f"## Example\n\n{example_slot(root, question['id'], tasks)}",
            *([_from(up, question["note"])] if question["note"] else []),
        ]
    )


def question_cards(document: Mapping[str, Any]) -> str:
    """Return a card per question: the question, linked to its page, and what senselab gives."""
    cards = "\n\n".join(
        f'-   <a id="{q["id"]}"></a>[**{q["question"]}**]({question_path(q["id"])})\n\n'
        f"    {_first_sentence(q['answer'])}"
        for q in document["questions"]
    )
    return f'<div class="grid cards" markdown="1">\n\n{cards}\n\n</div>'


def tasks_index(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return the tasks by modality, then every task by API name."""
    sections = []
    for modality in MODALITIES:
        rows = [
            (f"[`{e['name']}`](tasks/{e['name']}.html)", _first_sentence(gives(e)))
            for e in entries
            if e["modality"] == modality
        ]
        if rows:
            sections.append(f"### {modality.capitalize()}\n\n{table(['Task', 'What it gives'], rows)}")
    names = table(
        ["Task", "Function", "Class", "Backends"],
        [
            (
                f"[`{e['name']}`](tasks/{e['name']}.html)",
                f"`{e['function']}`",
                f"`{e['class']}`",
                ", ".join(b["name"] for b in e["backends"]),
            )
            for e in sorted(entries, key=lambda e: e["name"])
        ],
    )
    return "## By modality\n\n" + "\n\n".join(sections) + f"\n\n## By API name\n\n{names}"


def backends_by_device(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return every backend that is not plain CPU code in this Python: its env, devices and GPU memory."""
    rows = [
        (
            f"[`{e['name']}`](tasks/{e['name']}.html)",
            f"`{b['name']}`",
            _env(b["env"]),
            ", ".join(b["devices"]),
            _gb(b["device_memory_bytes"], b["devices"]),
        )
        for e in entries
        for b in e["backends"]
        if b["env"]["kind"] != "host" or b["devices"] != ["cpu"]
    ]
    return table(["Task", "Backend", "Runs in", "Devices", "GPU memory"], rows)


def first_example(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return the example of `audio.speech_to_text` on a public recording, with a line that prints the words."""
    [entry] = [e for e in entries if e["name"] == "audio.speech_to_text"]
    return _code(entry["example"]["python"] + "print(transcript.content)\n")


def pipelines_section(root: Path, document: Mapping[str, Any]) -> str:
    """Return a section per packaged pipeline: the need, its diagram, one run with its output, then what it gives.

    How to run it over a folder and its limits follow, and its exact graph is under a line that opens it.
    """
    tasks = {t["name"]: t for t in document["tasks"]}
    asked = {q["id"]: q["question"] for q in document["questions"]}
    sections = []
    for p in document["pipelines"]:
        outputs = table(
            ["Output", "What it measures", "Units"],
            [(f"`{port}` ({o['type']})", o["measures"], o["units"]) for port, o in p["outputs"].items()],
        )
        inputs = ", ".join(f"`{port}` ({t})" for port, t in p["inputs"].items())
        answers = ", ".join(f"[{asked[q]}]({question_path(q)})" for q in p["questions"])
        limits = "".join(f"\n- {limit}" for limit in p["limits"])
        used = ", ".join(f"[`{t}`](tasks/{t}.html)" for t in p["tasks"])
        sections.append(
            f"""<a id="{p["name"]}"></a>

## `{p["name"]}`

**Research need:** {p["need"]}

{p["steps"]}

{_plan_and_run(root, p)}

**Tasks it uses:** {used}

**Helps answer:** {answers}

### One run of `{p["name"]}`

{example_slot(root, f"{PIPELINE_EXAMPLE}{p['name']}", tasks, output_first=True)}

### What `{p["name"]}` gives

Input: {inputs}.

{outputs}

### Running `{p["name"]}` over a folder

{_code(_pipeline_example(p))}

{f"### Limits of `{p['name']}`{chr(10)}{limits}" if limits else ""}

{fold("For developers: the exact graph", _code(p["listing"], "text"))}"""
        )
    return "\n\n".join(sections)


def _plan_and_run(root: Path, pipeline: Mapping[str, Any]) -> str:
    """Return the diagram of `pipeline`, and beside it that of its recorded run, where a current one has provenance."""
    name = pipeline["name"]
    plan = _code(pipeline["diagram"], "mermaid")
    example = root / SOURCES / EXAMPLES / f"{PIPELINE_EXAMPLE}{name}.py"
    source = example.read_text("utf-8") if example.is_file() else ""
    path = record_path(root, example.stem, source)
    run = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    if not run.get("provenance") or run["returncode"] != 0 or _stale(run, source):
        return plan
    try:
        ran = _code(ran_flowchart(run["provenance"], DIAGRAMS[name], name), "mermaid")
    except ValueError:  # the run has a step the diagram does not name
        return plan
    return f"""<div class="side-by-side" markdown="1">
<div markdown="1">

**The plan**

{plan}

</div>
<div markdown="1">

**What ran**, from the provenance of the run below

{ran}

</div>
</div>"""


def _pipeline_example(pipeline: Mapping[str, Any]) -> str:
    """Return the packaged pipeline run over a folder of files: nested in a pipeline that maps the recordings.

    Audio recordings are first mixed to mono and resampled to 16 kHz, and videos reduced to fit 640 pixels.
    """
    name = pipeline["name"]
    example = getattr(importlib.import_module(f"senselab.pipelines.{name}"), "EXAMPLE", None)
    config = "" if example is None else f"sl.RunConfig(settings={example!r})"
    ((port, kind),) = pipeline["inputs"].items()
    folder, suffix = ("videos", "mp4") if kind == "Video" else ("recordings", "wav")
    mapped = f'batch.map(batch.input("{port}", "list[{kind}]"))'
    converted = ""
    if kind == "Audio":
        converted = (
            f'mono = batch.add(sl.signal.Channels(op="mean"), series={mapped})\n'
            "rated = batch.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)\n"
        )
        mapped = "rated.out.series"
    else:
        converted = f'small = batch.add(sl.video.Standardize(profile="transient", resolution=640), video={mapped})\n'
        mapped = "small.out.video"
    outputs = ", ".join(f"{out}=found.out.{out}" for out in pipeline["outputs"])
    first = next(iter(pipeline["outputs"]))
    return Template(CODE_EXAMPLES["packaged_pipeline"]).substitute(
        name=name,
        converted=converted,
        config=config,
        port=port,
        mapped=mapped,
        outputs=outputs,
        folder=folder,
        suffix=suffix,
        first=first,
    )


def from_1x(root: Path, entries: Sequence[Mapping[str, Any]]) -> str:
    """Return the 1.x-to-2.x mapping of `SOURCES/FROM_1X` as a table, a 2.x task linked to its page.

    Raises:
        ValueError: a row has an unknown key or status, names a 2.x task that is not declared, or names a declared one
            in `in_2x`.
    """
    document = load_yaml(root / SOURCES / FROM_1X, "1.x mapping")
    declared = {e["name"] for e in entries}
    areas: dict[str, list[tuple[str, ...]]] = {}
    counts: dict[str, int] = {}
    for row in document["rows"]:
        if set(row) - _FROM_1X_KEYS or row["status"] not in FROM_1X_STATUSES:
            raise ValueError(f"{FROM_1X} row {row} has a key outside {sorted(_FROM_1X_KEYS)} or an unknown status")
        worded = sorted(
            t for t in declared if re.search(rf"(?<![\w.]){re.escape(t)}(?![\w.]*\w)", row.get("in_2x", ""))
        )
        if worded:
            raise ValueError(f"{FROM_1X} names declared 2.x tasks {worded} in `in_2x`; put them in `tasks`")
        unknown = [t for t in row["tasks"] if t not in declared]
        if unknown:
            raise ValueError(f"{FROM_1X} names undeclared 2.x tasks {unknown}")
        tasks = ", ".join(f"[`{t}`](tasks/{t}.html)" for t in row["tasks"])
        counterpart = "; ".join(p for p in (row.get("in_2x", ""), tasks) if p) or "-"
        areas.setdefault(row.get("area", ""), []).append((row["1x"], counterpart, row["status"], row.get("note", "")))
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    summary = table(["Status", "1.x capabilities"], counts.items())
    sections = [f"### {area}\n\n{table(['1.x', '2.x', 'Status', 'Note'], rows)}" for area, rows in areas.items()]
    return summary + "\n\n" + "\n\n".join(sections)


def pages(root: Path, document: Mapping[str, Any] | None = None) -> list[Page]:
    """Return every page: those written by hand under `root / SOURCES`, includes expanded, then each question and task.

    Raises:
        FileNotFoundError: a hand-written page is missing.
        KeyError: a page names an unknown include.
        ValueError: a committed record is not of a GPU example (`check_records`).
    """
    check_records(root)
    found_document = document if document is not None else catalogue()
    entries = found_document["tasks"]
    source = root / SOURCES
    includes: dict[str, Callable[[], str]] = {
        "quickstart": lambda: _code((source / "quickstart.py").read_text("utf-8")),
        "question_cards": lambda: question_cards(found_document),
        "models": lambda: f"```text\n{models('audio.speech_to_text')}\n```",
        "first_example": lambda: first_example(entries),
        "tasks": lambda: tasks_index(entries),
        "backends": lambda: backends_by_device(entries),
        "pipelines": lambda: pipelines_section(root, found_document),
        "runs_on": lambda: _robustness.runs_on(root),
        "runs_on_counts": lambda: _robustness.counts(root),
        "comparisons": lambda: _comparisons.comparisons(root),
        "from_1x": lambda: from_1x(root, entries),
    }
    asked = {q["id"]: q["question"] for q in found_document["questions"]}
    found = []
    for stem in HAND_WRITTEN:
        text = expand((source / f"{stem}.md").read_text("utf-8"), includes)
        found.append(Page(f"{stem}.html", _title(text), text, _summary(text)))
    compared = _comparisons.links(root)
    for question in found_document["questions"]:
        text = question_page(question, found_document, root, compared)
        found.append(Page(question_path(question["id"]), question["question"], text, _summary(text)))
    for entry in entries:
        text = task_page(entry, asked, compared.get(entry["name"], ()))
        found.append(Page(entry["page"], entry["name"], text, gives(entry)))
    return found


Nav = list[tuple[str, "str | Nav"]]
"""A menu: each entry's title, with the path of its page or the menu under it."""

_START = ("index", "install", "quickstart", "concepts", "network", "sharing_errors", "from_1x")
_MEASURED = ("comparisons", "runs_on")


def navigation(found: Sequence[Page], document: Mapping[str, Any]) -> Nav:
    """Return the menu of the pages of `pages`: each page once, a task under the first question it answers."""
    titles = {p.path: p.title for p in found}

    def guide(*stems: str) -> Nav:
        return [(titles[f"{stem}.html"], f"{stem}.html") for stem in stems]

    order = {name: n for n, name in enumerate(MODALITIES)}
    tasks: Nav = guide("tasks")
    for question in document["questions"]:
        answering = [t for t in document["tasks"] if t["questions"][0] == question["id"]]
        listed: Nav = [(t["name"], t["page"]) for t in sorted(answering, key=lambda t: order[t["modality"]])]
        tasks.append((question["question"], [("Overview", question_path(question["id"])), *listed]))
    return [
        ("Start", guide(*_START)),
        ("Tasks", tasks),
        *guide("pipelines"),
        ("Comparisons", guide(*_MEASURED)),
    ]


_MACHINE = (
    (
        "tasks.json",
        "every question, task and pipeline: what each output measures with its units, the backends with "
        "licenses and hardware, params with defaults, models and example calls",
    ),
    ("llms-full.txt", "every page below in one plain-text file"),
)
_REFERENCE = (
    ("api/senselab.html", "API reference: the public `senselab` package"),
    ("dev/index.html", "Developer reference: `senselab_core`, `senselab_worker` and their internals"),
)


def llms_txt(found: Sequence[Page], document: Mapping[str, Any], base: str = "") -> str:
    """Return `llms.txt`: the summary, the questions with their tasks, the guide pages and each task page's markdown."""
    guides = [p for p in found if not p.path.startswith(("tasks/", "questions/"))]
    questions = {p.path: p for p in found if p.path.startswith("questions/")}
    tasks = {p.path: p for p in found if p.path.startswith("tasks/")}
    units = {
        t["page"]: "; ".join(f"{port}: {o['units']}" for port, o in t["outputs"].items()) for t in document["tasks"]
    }

    def link(p: Page, extra: str = "") -> str:
        return f"- [{p.title}]({base}{p.markdown_path}): {p.summary}{extra}"

    by_question = "\n\n".join(
        f"### {q['question']}\n\n{_from(base, q['answer'])}\n\n"
        f"[This question's page]({base}{questions[question_path(q['id'])].markdown_path})\n\n"
        + "\n".join(link(tasks[f"tasks/{t}.html"], f" Units: {units[f'tasks/{t}.html']}") for t in q["tasks"])
        for q in document["questions"]
    )
    plain = "\n".join(f"- [{path}]({base}{path}): {what}" for path, what in (*_MACHINE, *_REFERENCE))
    return f"""# senselab

> {guides[0].summary}

## Tasks by the question they answer

{by_question}

## Docs

{chr(10).join(link(p) for p in guides)}

## Machine-readable and reference

{plain}
"""


def llms_full(found: Sequence[Page]) -> str:
    """Return `llms-full.txt`: every page's markdown, each under a line naming its path."""
    return "\n\n".join(f"<!-- page: {p.markdown_path} -->\n\n{p.markdown.strip()}" for p in found) + "\n"
