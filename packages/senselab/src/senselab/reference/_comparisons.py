"""The "Comparisons" page: how tools did on the same public recordings, from the committed comparisons.

`scripts/record_comparison.py` writes `<name>.json`, the numbers; `<name>.yaml` beside it says what no program knows of
the data and the tools.
"""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    JsonValue,
    PlainSerializer,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticUndefined, to_jsonable_python
from senselab_core.kernel._base import Frozen, FrozenMapping
from senselab_core.kernel.declare import REGISTRY, BackendSpec, TaskSpec
from senselab_core.runtime.catalogue import CatalogueEntry
from senselab_core.runtime.config import ConfigError, load_yaml
from senselab_core.runtime.licenses import derive_flags

from senselab._api.packaged import CATALOGUE
from senselab.reference._catalog import catalogue
from senselab.reference._render import table
from senselab.reference._robustness import Public, refuse_private
from senselab.reference._robustness_tools import manifest

RECORDS = "docs_site/comparison_records"
"""The checkout directory of the comparisons, a `<name>.json` and a `<name>.yaml` for each."""
UNKNOWN = "not known"
OUTDATED = "of another version than the one in senselab now"
"""What the page says beside a tool that changed since."""
BY_SCRIPT = "Scored by a script of our own, not by `senselab.evaluation.compare`."
"""What the page says of a comparison whose numbers `compare` did not make."""

Better = Literal["lower", "higher"]
Counts = Annotated[Mapping[Public, int], AfterValidator(FrozenMapping), PlainSerializer(dict)]


def _public_settings(given: Mapping[str, Any]) -> FrozenMapping[str, Any]:
    refuse_private(json.dumps(to_jsonable_python(given)))
    return FrozenMapping(given)


def _worded(answer: object) -> object:
    """Return a `yes` or `no` of YAML, which is read as true or false, as the word."""
    return {True: "yes", False: "no"}[answer] if isinstance(answer, bool) else answer


def _public_license(expression: str) -> str:
    """Return `expression`, a license that is known to be one.

    Raises:
        ValueError: no published license is named, or one whose terms nobody can read.
    """
    if derive_flags(expression).commercial_use == "unknown":
        raise ValueError(f"{expression} is no public license")
    return expression


Link = Annotated[Public, Field(pattern=r"^https://[\w.-]+\.[a-z]{2,}(/[\w./#%=?&-]*)?$")]
License = Annotated[str, AfterValidator(_public_license)]


class Value(Frozen):
    """A number and its 95 % interval, or the `reason` there is none."""

    value: float | None
    low: float | None = None
    high: float | None = None
    reason: Public | None = None


class Measure(Frozen):
    """What a column holds, and which way is better, None for one that is only counted."""

    name: Public
    better: Better | None = None


class Scores(Frozen):
    """One tool on one set of recordings: a value per measure, and how many recordings ended in each way.

    `ended` counts the recordings by `ItemRow.outcome`, `faults` those without a value by the type of the error.
    `compute_s` is over `computed` recordings.
    """

    tool: Public
    values: tuple[Value, ...]
    ended: Counts
    faults: Counts = FrozenMapping({})
    compute_s: float | None = None
    computed: int = 0
    gpu_bytes: int | None = None


class Difference(Value):
    """The first tool's value minus the second's, on the `recordings` both have one for."""

    first: Public
    second: Public
    recordings: int
    p_value: float | None = None


class Table(Frozen):
    """The tools on one set of recordings, `data` of the facts. `people` is None where the comparison did not say."""

    data: Public
    recordings: Annotated[int, Field(gt=0)]
    people: int | None = None
    measures: Annotated[tuple[Measure, ...], Field(min_length=1)]
    scores: Annotated[tuple[Scores, ...], Field(min_length=1)]
    differences: tuple[Difference, ...] = ()
    notes: tuple[Public, ...] = ()

    @model_validator(mode="after")
    def _whole(self) -> Self:
        if any(len(row.values) != len(self.measures) for row in self.scores):
            raise ValueError("each tool has a value for each measure")
        return self


class Ran(Frozen):
    """How a tool was run: `task` and the rest for one of senselab's, the name alone for another.

    `settings` are the params that differ from their defaults, or that a script set.
    """

    tool: Public
    task: Public | None = None
    task_version: Public | None = None
    backend: Public | None = None
    backend_version: Public | None = None
    model: Public | None = None
    revision: Public | None = None
    settings: Annotated[Mapping[str, JsonValue], AfterValidator(_public_settings), PlainSerializer(dict)] = (
        FrozenMapping({})
    )

    @model_validator(mode="after")
    def _whose(self) -> Self:
        if self.task and not (self.task_version and self.backend and self.backend_version):
            raise ValueError(f"{self.tool} is a task of senselab without its versions")
        return self


class Record(Frozen):
    """The numbers of a comparison, a table for each set of recordings, and how each tool was run."""

    format: Literal["comparison-record@1.0"]
    scored_by: Literal["compare", "script"]
    senselab: Public
    tools: Annotated[tuple[Ran, ...], Field(min_length=1)]
    tables: Annotated[tuple[Table, ...], Field(min_length=1)]


class Outside(Frozen):
    """A tool that is not of senselab. `weights` is the license of its model, `none` for one without."""

    version: Public
    link: Link
    license: License
    weights: License | Literal["none"]


class ToolFacts(Frozen):
    """What no program knows of a tool: whether it was trained on the data, with the source of a yes or a no."""

    trained_on_data: Annotated[Literal["yes", "no", "not known"], BeforeValidator(_worded)]
    trained_source: Public | None = None
    note: Public | None = None
    outside: Outside | None = None

    @model_validator(mode="after")
    def _sourced(self) -> Self:
        if (self.trained_on_data == UNKNOWN) != (self.trained_source is None):
            raise ValueError("a yes or a no of `trained_on_data` has its source, and nothing else has one")
        return self


class DataFacts(Frozen):
    """A set of recordings: one of `benchmarks/manifests`, or its name, version, link and license by hand.

    `terms` says what the license does not, such as that it is of the labels alone.
    """

    manifest: Public | None = None
    name: Public | None = None
    version: Public | None = None
    link: Link | None = None
    license: License | None = None
    terms: Public | None = None
    part: Public | None = None
    people: Public | None = None
    language: Public = UNKNOWN
    age: Public = UNKNOWN
    conditions: Public = UNKNOWN

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        given = [v is not None for v in (self.name, self.version, self.link, self.license)]
        if any(given) if self.manifest else not all(given):
            raise ValueError("data has a manifest, or else a name, version, link, and public license")
        return self


class Facts(Frozen):
    """What is written by hand beside the numbers. `again` is the script that makes the comparison again."""

    format: Literal["comparison-facts@1.0"]
    task: Public
    title: Public
    date: Annotated[str, BeforeValidator(str), Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    question: Public
    computer: Public
    data: Mapping[Public, DataFacts]
    tools: Mapping[Public, ToolFacts]
    limits: Annotated[tuple[Public, ...], Field(min_length=1)]
    again: Annotated[Public, Field(pattern=r"^[\w-]+(/[\w.-]+)+$")]
    discussion: Link | None = None


class BadComparison(ValueError):
    """A comparison that cannot be shown: a file is damaged, says something private, or lacks a fact."""


def _task(name: str) -> TaskSpec:
    return next(s for s in REGISTRY.tasks() if s.name == name)


def _backend(task: str, name: str) -> BackendSpec:
    return next(b for b in REGISTRY.backends(task) if b.name == name)


def _model(name: str) -> CatalogueEntry:
    return next(m for m in CATALOGUE.entries if m.id == name)


def version_now(task: str, backend: str, model: str | None) -> dict[str, str]:
    """Return the versions of the task, the backend and the model in this senselab, by the field of `Ran`."""
    held = {"task_version": _task(task).version, "backend_version": _backend(task, backend).version}
    return held if model is None else {**held, "revision": _model(model).revision}


def read_facts(root: Path, name: str) -> Facts:
    """Return what is written by hand of the comparison `name` of the checkout at `root`.

    Raises:
        BadComparison: the file is damaged, names what there is none of, or data without a public license.
    """
    try:
        facts = Facts.model_validate(load_yaml(root / RECORDS / f"{name}.yaml", name))
        _task(facts.task)
        for data in facts.data.values():
            if data.manifest:
                manifest(root, data.manifest)
        if not (root / facts.again).is_file():
            raise ValueError(f"there is no {facts.again}")
    except (ConfigError, ValueError, StopIteration) as error:
        raise BadComparison(f"{name}.yaml: {error or 'its task is not declared'}") from error
    return facts


def check(name: str, record: Record, facts: Facts) -> None:
    """Refuse a record whose tools and data are not those of the facts, or that lacks a fact.

    Raises:
        BadComparison: naming the first thing that is wrong.
    """
    ran, scored = {t.tool: t for t in record.tools}, {row.tool for held in record.tables for row in held.scores}
    wrong = [
        (set(facts.data) != {held.data for held in record.tables}, "the data of the facts are not those of the record"),
        (not set(ran) == scored == set(facts.tools), "the tools of the facts are not those of the record"),
        *(
            (
                held.people is not None and facts.data[held.data].people is not None,
                "the record has the number of people",
            )
            for held in record.tables
            if held.data in facts.data
        ),
        *(
            ((tool.task is None) != (facts.tools[n].outside is not None), f"{n} is of senselab, or else has `outside`")
            for n, tool in ran.items()
            if n in facts.tools
        ),
    ]
    if said := next((what for fails, what in wrong if fails), None):
        raise BadComparison(f"{name}: {said}")
    for tool in record.tools:
        if tool.task and tool.backend:
            try:
                version_now(tool.task, tool.backend, tool.model)
            except StopIteration:
                raise BadComparison(f"{name}: senselab no longer has what {tool.tool} ran") from None


def read(root: Path, name: str) -> tuple[Record, Facts]:
    """Return the comparison `name` of the checkout at `root`, and what is written by hand of it.

    Raises:
        BadComparison: one of the files is damaged, or they do not fit together.
    """
    facts = read_facts(root, name)
    try:
        record = Record.model_validate(json.loads((root / RECORDS / f"{name}.json").read_bytes()))
    except (OSError, ValueError) as error:
        why = "; ".join(e["msg"] for e in error.errors()) if isinstance(error, ValidationError) else error
        raise BadComparison(f"{name}.json: {why}") from error
    check(name, record, facts)
    return record, facts


def names(root: Path) -> list[str]:
    """Return the names of the comparisons of the checkout at `root`."""
    return sorted(path.stem for path in (root / RECORDS).glob("*.json"))


def ran_of(row: Mapping[str, Any]) -> Ran:
    """Return how a tool was run, from a row of `tools` of `Comparison.to_dict()`."""
    if row["kind"] != "task":
        return Ran(tool=row["tool"])
    task, _, version = row["what"].rpartition("@")
    backend, _, backend_version = (row["backend"] or "").rpartition("@")
    model, _, revision = (row["model"] or "").partition("@")
    usual = {
        name: to_jsonable_python(field.get_default(call_default_factory=True), fallback=str)
        for name, field in _task(task).params.model_fields.items()
        if field.get_default(call_default_factory=True) is not PydanticUndefined
    }
    return Ran(
        tool=row["tool"],
        task=task,
        task_version=version,
        backend=backend,
        backend_version=backend_version,
        model=model or None,
        revision=(row["weights"] or revision) if model else None,
        settings={k: v for k, v in row["params"].items() if k not in usual or usual[k] != v},
    )


def table_of(compared: Mapping[str, Any], data: str) -> Table:
    """Return the numbers of `Comparison.to_dict()` over `data`: no recording, person or message is in it.

    Raises:
        ValueError: the comparison has no scores, as none has without references.
    """
    if not compared["scores"]:
        raise ValueError("the comparison has no scores: it was made without references")
    rows = {row["tool"]: row for row in compared["tools"]}
    alike = all(row["shared"]["items"] == row["own"]["items"] for row in compared["scores"])
    parts = (
        {"own": ""} if alike else {"shared": ", on the recordings that every tool scored", "own": ", on all it scored"}
    )
    name, _, version = compared["metric"].partition("@")
    params = [f"{key}={json.dumps(value)}" for key, value in compared["metric_params"].items()]
    metric = ", ".join([name, *([f"version {version}"] if version else []), *params])

    def scores(row: Mapping[str, Any]) -> Scores:
        items = [i for i in compared["items"] if i["tool"] == row["tool"]]
        tool = rows[row["tool"]]
        return Scores(
            tool=row["tool"],
            values=tuple(_value(row[part]) for part in parts),
            ended=Counter(i["outcome"] for i in items),
            faults=Counter(i["fault_type"] for i in items if i["fault_type"]),
            compute_s=tool["compute_s"],
            computed=tool["computed"],
            gpu_bytes=tool["device_peak_bytes"],
        )

    people = {i["group"] for i in compared["items"]} if compared["settings"].get("group") else None
    return Table(
        data=data,
        recordings=len({i["item"] for i in compared["items"]}),
        people=None if people is None else len(people),
        measures=tuple(Measure(name=f"{metric}{said}", better=compared["better"]) for said in parts.values()),
        scores=tuple(scores(row) for row in compared["scores"]),
        differences=tuple(
            Difference(
                **_value(d).model_dump(),
                first=d["first"],
                second=d["second"],
                recordings=d["items"],
                p_value=d["p_value"],
            )
            for d in compared["differences"]
        ),
        notes=compared["notes"],
    )


def _value(estimate: Mapping[str, Any]) -> Value:
    return Value(**{key: estimate[key] for key in ("value", "low", "high", "reason")})


def comparisons(root: Path) -> str:
    """Return the sections of the page: for each task its comparisons, the table of each first."""
    by_task: dict[str, list[str]] = {}
    for name in names(root):
        record, facts = read(root, name)
        by_task.setdefault(facts.task, []).append(_section(root, name, record, facts))
    return "\n\n".join(
        "\n\n".join([f"## [`{task}`](tasks/{task}.html)", *held]) for task, held in sorted(by_task.items())
    )


def links(root: Path) -> dict[str, list[tuple[str, str]]]:
    """Return the name and title of the comparisons each task is in."""
    found: dict[str, list[tuple[str, str]]] = {}
    for name in names(root):
        record, facts = read(root, name)
        for task in sorted({facts.task, *(tool.task for tool in record.tools if tool.task)}):
            found.setdefault(task, []).append((name, facts.title))
    return found


def _section(root: Path, name: str, record: Record, facts: Facts) -> str:
    made = f"{facts.date}, senselab {record.senselab}, on {facts.computer}."
    parts = [
        f'<a id="{name}"></a>\n\n### {facts.title}',
        facts.question,
        *(_table(held, facts.data[held.data], root) for held in record.tables),
        *([f"**{BY_SCRIPT}**"] if record.scored_by == "script" else []),
        "**What this does not show:**\n\n" + "\n".join(f"- {limit}" for limit in facts.limits),
        _fold("Data", table(*_data(root, record, facts))),
        _fold("Tools and models", table(*_tools(record, facts))),
        *([_fold("Differences between two tools", said)] if (said := _differences(record, facts, root)) else []),
        _fold("Time, memory, and how to make it again", _again(record, facts, root, made)),
    ]
    return "\n\n".join(parts)


def _fold(title: str, body: str) -> str:
    return f"<details>\n<summary>{title}</summary>\n\n{body}\n\n</details>"


def _named(data: DataFacts, root: Path) -> str:
    named = manifest(root, data.manifest).name if data.manifest else str(data.name)
    return f"{named}, {data.part}" if data.part else named


def _table(held: Table, data: DataFacts, root: Path) -> str:
    header = [f"{m.name} ({m.better} is better)" if m.better else m.name for m in held.measures]
    rows = [
        (
            row.tool,
            *(_estimate(v) for v in row.values),
            f"{row.ended.get('scored', 0):,} of {held.recordings:,}",
            _no_result(row),
        )
        for row in held.scores
    ]
    why: dict[str, list[str]] = {}
    for row in held.scores:
        for reason in dict.fromkeys(v.reason for v in row.values if v.low is None):
            why.setdefault(reason or "none was computed", []).append(row.tool)
    said = [
        f"No interval: {reason}" + ("" if len(tools) == len(held.scores) else f" ({', '.join(tools)})") + "."
        for reason, tools in why.items()
    ]
    shown = table(["Tool", *header, "Recordings scored", "No result"], rows)
    intervals = (
        ["In brackets: the 95 % interval."] if any(v.low is not None for r in held.scores for v in r.values) else []
    )
    return f"**{_named(data, root)}**, {held.recordings:,} recordings\n\n{shown}\n\n{' '.join([*intervals, *said])}"


def _number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.0f}" if value == int(value) or abs(value) >= 1000 else f"{value:.3g}"  # noqa: PLR2004 - 3 digits


def _estimate(value: Value) -> str:
    return _number(value.value) + (f" ({_number(value.low)} to {_number(value.high)})" if value.low is not None else "")


def _no_result(row: Scores) -> str:
    ended = [f"{n:,} {how.replace('_', ' ')}" for how, n in row.ended.items() if how != "scored" and n]
    faults = ", ".join(f"{kind}: {n:,}" for kind, n in row.faults.items())
    return (", ".join(ended) or "-") + (f" ({faults})" if faults else "")


def _data(root: Path, record: Record, facts: Facts) -> tuple[list[str], list[tuple[str, ...]]]:
    header = ["Data", "Version", "License", "Recordings", "People", "Language", "Age", "Conditions"]
    rows: list[tuple[str, ...]] = []
    for held in record.tables:
        data = facts.data[held.data]
        version, link, license_ = data.version, data.link, data.license
        if data.manifest:
            source = manifest(root, data.manifest)
            version, link, license_ = source.version, source.license.source, source.license.expression
        rows.append(
            (
                f"[{_named(data, root)}]({link})",
                str(version),
                "; ".join([str(license_).removeprefix("LicenseRef-"), *([data.terms] if data.terms else [])]),
                f"{held.recordings:,}",
                f"{held.people:,}" if held.people is not None else data.people or UNKNOWN,
                data.language,
                data.age,
                data.conditions,
            )
        )
    return header, rows


def _tools(record: Record, facts: Facts) -> tuple[list[str], list[tuple[str, ...]]]:
    header = [
        "Tool",
        "Version",
        "Model",
        "License of the code",
        "License of the model",
        "Trained on this data",
        "Settings",
    ]
    rows: list[tuple[str, ...]] = []
    for ran in record.tools:
        said = facts.tools[ran.tool]
        trained = said.trained_on_data + (f": {said.trained_source}" if said.trained_source else "")
        settings = [f"`{key}={json.dumps(value)}`" for key, value in ran.settings.items()]
        settings = [*settings, *([said.note] if said.note else [])]
        rows.append((ran.tool, *_known(ran, said.outside), trained, "; ".join(settings) or "defaults"))
    return header, rows


def _known(ran: Ran, outside: Outside | None) -> tuple[str, str, str, str]:
    """Return the version, model, code license and model license of a tool."""
    if outside is not None:
        weights = "no model" if outside.weights == "none" else outside.weights
        return f"[{outside.version}]({outside.link})", "-", outside.license, weights
    assert ran.task is not None
    assert ran.backend is not None
    now = version_now(ran.task, ran.backend, ran.model)
    old = "" if all(getattr(ran, field) == value for field, value in now.items()) else f"; **{OUTDATED}**"
    version = f"[`{ran.task}`](tasks/{ran.task}.html) {ran.task_version}, `{ran.backend}` {ran.backend_version}{old}"
    code = _code_license(ran.task, ran.backend)
    if ran.model is None:
        return version, "-", code, "no model"
    entry = _model(ran.model)
    link = f"[`{entry.id}`](https://huggingface.co/{entry.id}/tree/{ran.revision}) at `{str(ran.revision)[:12]}`"
    return version, link, code, entry.license.expression.removeprefix("LicenseRef-") if entry.license else "none stated"


def _code_license(task: str, backend: str) -> str:
    """Return the terms of all packages of a backend together, whose names are on the page of the task."""
    entry = next(e for e in catalogue()["tasks"] if e["name"] == task)
    held = next(b for b in entry["backends"] if b["name"] == backend)["license"]
    if held is None:
        return "not recorded"
    uses = {"yes": "commercial use allowed", "no": "no commercial use", "unknown": "commercial use not clear"}
    return f"{uses[held['commercial_use']]}, copyleft: {held['copyleft']}"


def _differences(record: Record, facts: Facts, root: Path) -> str:
    parts = []
    for held in record.tables:
        rows = [
            (d.first, d.second, _estimate(d), "-" if d.p_value is None else f"{d.p_value:.3g}", f"{d.recordings:,}")
            for d in held.differences
        ]
        if rows:
            header = ["First", "Second", "First minus second", "p", "Recordings both scored"]
            parts.append(f"{_named(facts.data[held.data], root)}, `{held.measures[0].name}`:\n\n{table(header, rows)}")
    return "\n\n".join([*parts, "The p-values are not adjusted for the number of pairs."] if parts else [])


def _again(record: Record, facts: Facts, root: Path, made: str) -> str:
    rows = [
        (
            _named(facts.data[held.data], root),
            row.tool,
            "not measured" if row.compute_s is None else f"{row.compute_s:,.1f} s for {row.computed:,} recordings",
            "not measured" if row.gpu_bytes is None else f"{row.gpu_bytes / 1e9:.1f} GB",
        )
        for held in record.tables
        for row in held.scores
        if row.compute_s is not None or row.gpu_bytes is not None
    ]
    notes = dict.fromkeys(note for held in record.tables for note in held.notes)
    source = f"https://github.com/sensein/senselab/blob/2x/phase-4/{facts.again}"
    return "\n\n".join(
        [
            made,
            table(["Data", "Tool", "Computing time", "GPU memory, at most"], rows) if rows else "Time: not measured.",
            *(["\n".join(f"- {note}" for note in notes)] if notes else []),
            f"Made with [`{facts.again}`]({source})."
            + (f" [Discussion]({facts.discussion})." if facts.discussion else ""),
        ]
    )
