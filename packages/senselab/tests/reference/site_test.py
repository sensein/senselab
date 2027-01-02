"""The docs site's task catalogue and pages: generated from the registry and the catalogue, and nothing else."""

import ast
import hashlib
import importlib.util
import json
import operator
import os
import re
import subprocess
import sys
import tomllib
import typing
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter
from senselab._api.call import callable_names
from senselab._api.information import ABOUT, EXAMPLE_DATASET, PIPELINES, QUESTIONS, SAMPLES
from senselab._api.packaged import env_lock, packaged_registry
from senselab.metrics.tasks import _agreement
from senselab.reference import _catalog, _comparisons, _site, _specs
from senselab.reference._render import fold
from senselab.video.tasks.face_embeddings import sface
from senselab.video.tasks.face_landmarks import mediapipe
from senselab.video.tasks.facial_affect import emotieff, pyfeat
from senselab.video.tasks.frame_metrics import pyav as frame_metrics
from senselab.video.tasks.sample_frames import pyav as sample_frames
from senselab.video.tasks.tiles import opencv
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.schemas import json_schema
from senselab_core.runtime.call import input_binding, input_model
from senselab_core.runtime.envs import lock_file_sha

import senselab


@cache
def _entries() -> dict[str, dict[str, Any]]:
    return {e["name"]: e for e in _catalog.catalogue()["tasks"]}


PACKAGED_REGISTRY = packaged_registry()


def _root() -> Path:
    root = _specs.checkout_root()
    assert root is not None
    return root


@pytest.mark.contract
def test_the_catalogue_has_one_entry_per_declared_task_in_declaration_order() -> None:
    """`tasks.json` lists every declared task once, in the registry's order."""
    assert list(_entries()) == [s.name for s in PACKAGED_REGISTRY.tasks()]


@pytest.mark.contract
def test_each_entry_carries_the_declared_ports_backends_and_param_defaults() -> None:
    """Each entry's ports, backends and params are the declaration's, each param with its declared default."""
    for spec in PACKAGED_REGISTRY.tasks():
        entry = _entries()[spec.name]
        assert {p: v["type"] for p, v in entry["inputs"].items()} == dict(spec.inputs)
        assert {p: v["type"] for p, v in entry["outputs"].items()} == dict(spec.outputs)
        assert [b["name"] for b in entry["backends"]] == [b.name for b in PACKAGED_REGISTRY.backends(spec.name)]
        fields, required = spec.params.model_fields, json_schema(spec)["params"].get("required", ())
        assert list(entry["params"]) == list(fields)
        for name, field in fields.items():
            param = entry["params"][name]
            assert param["required"] is (name in required) and param["required"] >= field.is_required()
            default = field.get_default(call_default_factory=True)
            assert name in required or param["default"] == TypeAdapter(Any).dump_python(default, mode="json")


@pytest.mark.contract
def test_each_entry_names_its_modality_and_the_callables_it_generates() -> None:
    """The modality is the task's namespace, one of `MODALITIES`; the function and class resolve under `senselab`."""
    for spec in PACKAGED_REGISTRY.tasks():
        entry = _entries()[spec.name]
        assert entry["modality"] == spec.name.split(".")[0] and entry["modality"] in _catalog.MODALITIES
        for path in callable_names(spec):
            node: object = senselab
            for part in path.split("."):
                node = getattr(node, part)
        assert entry["function"] == f"senselab.{callable_names(spec)[1]}"


@pytest.mark.contract
def test_each_backend_states_its_licence_devices_and_env_and_each_model_its_licence() -> None:
    """A backend's devices, env and license flags and a model's license come from the declarations and catalogue."""
    for spec in PACKAGED_REGISTRY.tasks():
        entry = _entries()[spec.name]
        for declared, backend in zip(PACKAGED_REGISTRY.backends(spec.name), entry["backends"], strict=True):
            assert backend["devices"] == list(declared.devices)
            assert backend["env"] == {"kind": declared.env.kind, "name": declared.env.name}
            assert backend["device_memory_bytes"] == declared.device_memory_bytes
            assert backend["license"] is None or {"expression", "commercial_use", "copyleft"} <= set(backend["license"])
        assert [m["id"] for m in entry["models"]] == [m["id"] for m in senselab.models(spec.name)]
        described = senselab.describe(spec.name)
        default = described["default_model"]
        assert entry["default_model"] == default
        assert [m["default"] for m in entry["models"]] == [
            ref == default for ref in described["call"]["model"]["allowed"]
        ]


@pytest.mark.contract
def test_the_example_calls_the_generated_function_with_each_required_param() -> None:
    """The generated example calls `sl.<function>` with every required param, valued by its schema example.

    A task whose `About` gives its own example is planned by `site_snippets_test`.
    """
    for spec in PACKAGED_REGISTRY.tasks():
        if ABOUT[spec.name].example:
            continue
        entry = _entries()[spec.name]
        code = entry["example"]["python"]
        assert f"sl.{callable_names(spec)[1]}(" in code
        for name, param in entry["params"].items():
            assert (f"{name}=" in code) is param["required"]
        assert entry["example"]["call"] == senselab.describe(spec.name)["call"]["example"]


@cache
def _document() -> dict[str, Any]:
    return _catalog.catalogue()


@cache
def _pages() -> dict[str, _site.Page]:
    return {p.path: p for p in _site.pages(_root(), _document())}


def _question(name: str) -> str:
    return _pages()[_site.question_path(name)].markdown


@pytest.mark.contract
def test_every_task_and_pipeline_says_what_its_ports_hold_and_when_to_pick_each_backend() -> None:
    """`ABOUT` covers exactly the declared tasks, each one's ports and backends; `PIPELINES` the pipelines."""
    assert set(ABOUT) == {s.name for s in PACKAGED_REGISTRY.tasks()}
    for spec in PACKAGED_REGISTRY.tasks():
        about = ABOUT[spec.name]
        assert set(about.inputs) == set(spec.inputs) and set(about.outputs) == set(spec.outputs), spec.name
        assert set(about.backends) == {b.name for b in PACKAGED_REGISTRY.backends(spec.name)}, spec.name
        for port in spec.optional:
            assert about.inputs[port].startswith("Without it, "), (
                f"{spec.name} does not say what it does without {port}"
            )
            assert _entries()[spec.name]["inputs"][port]["given_as"].startswith("May be left out. Without it, ")
    for pipeline in senselab.packaged_pipelines():
        assert set(PIPELINES[pipeline["name"]].outputs) == set(pipeline["outputs"])
    assert set(PIPELINES) == {p["name"] for p in senselab.packaged_pipelines()}


@pytest.mark.contract
@pytest.mark.parametrize("name", [s.name for s in PACKAGED_REGISTRY.tasks()])
def test_describe_and_help_say_what_a_task_does_takes_gives_and_where_it_fails(name: str) -> None:
    """`describe` gives the description, the limits and each port's meaning; `help` its short form, of the same text."""
    described, about = senselab.describe(name), ABOUT[name]
    assert described["description"] and about.limits and all(about.limits)
    varying = {(b.name, v.on): v.measured for b in PACKAGED_REGISTRY.backends(name) for v in b.varies}
    own, added = described["limits"][: len(about.limits)], described["limits"][len(about.limits) :]
    spec = PACKAGED_REGISTRY.spec(name)
    kinds = bool(spec.reply_changes) + bool(spec.other_counts)
    counts, added = added[len(added) - kinds :], added[: len(added) - kinds]
    assert own == list(about.limits) and bool(added) == bool(varying)
    assert all(any(f"`{count}`, " in line for line in counts) for count in {**spec.reply_changes, **spec.other_counts})
    for (backend, kind), measured in varying.items():
        [line] = [t for t in added if t.startswith(f"On {kind}, ") and f"`{backend}`" in t]
        assert ("may not be reproducible" if measured is None else f"is not reproducible: {measured}") in line
    function = operator.attrgetter(described["callable"]["function"])(senselab)
    shown = " ".join(str(function.__doc__).split())
    limits = " ".join(["Limits:", *(f"- {limit}" for limit in described["limits"])])
    assert shown.startswith(" ".join([*described["description"].split("\n\n")[0].split(), limits]))
    for port, meaning in about.inputs.items():
        said = f"{'May be left out. ' if port in PACKAGED_REGISTRY.spec(name).optional else ''}{meaning}"
        assert meaning and described["inputs"]["properties"][port]["description"].startswith(said)
        assert f"{port}: {said}" in shown
    for port, output in about.outputs.items():
        said = described["outputs"]["properties"][port]["description"]
        assert output.measures in said and output.units in said and output.resolution in said
        assert f"{port}: {output.measures}" in shown


@pytest.mark.contract
@pytest.mark.parametrize("name", [s.name for s in PACKAGED_REGISTRY.tasks()])
def test_describe_says_what_each_setting_does_and_its_default(name: str) -> None:
    """Every param of a task and of its backends has a text, and a default unless it must be given."""
    described = senselab.describe(name)
    for schema in (described["params"], *described["backend_params"].values()):
        for setting, stated in schema.get("properties", {}).items():
            assert stated.get("description"), setting
            assert "default" in stated or setting in schema.get("required", ()), setting


@pytest.mark.contract
def test_every_question_is_answered_and_every_task_answers_a_known_question() -> None:
    """Each task and pipeline names known questions, and each question has at least one task."""
    known = [q.id for q in QUESTIONS]
    assert len(set(known)) == len(known)
    named = [a.questions for a in ABOUT.values()] + [p.questions for p in PIPELINES.values()]
    for questions in named:
        assert questions and set(questions) <= set(known)
    for question in _document()["questions"]:
        assert question["tasks"], question["id"]


@pytest.mark.contract
def test_declared_columns_resolve_to_a_unit_per_column() -> None:
    """A `columns` path names a mapping of column to unit in code, read into the catalogue entry."""
    for entry in _entries().values():
        for out in entry["outputs"].values():
            for backend, cols in out["columns"].items():
                assert backend in {b["name"] for b in entry["backends"]}
                assert cols and all(isinstance(u, str) and u for u in cols.values())


@pytest.mark.contract
def test_columns_a_task_declares_in_code_are_the_tables_of_its_outputs() -> None:
    """An output whose columns code declares as names with units shows them from that declaration."""
    declared: dict[tuple[str, str, str], Any] = {
        ("video.sample_frames", "frames", "pyav"): sample_frames.COLUMNS,
        ("video.frame_metrics", "measures", "pyav"): frame_metrics.COLUMNS,
        ("video.frame_metrics", "tiles", "pyav"): frame_metrics.TILE_COLUMNS,
        ("video.tiles", "tiles", "opencv"): opencv.TILE_COLUMNS,
        ("video.tiles", "layout", "opencv"): opencv.LAYOUT_COLUMNS,
        ("video.face_embeddings", "faces", "sface"): sface.COLUMNS,
        ("video.face_landmarks", "faces", "mediapipe"): mediapipe.COLUMNS,
        ("video.facial_affect", "affect", "emotieff"): emotieff.COLUMNS,
        ("video.facial_affect", "affect", "pyfeat"): pyfeat.COLUMNS,
        ("metrics.asr_agreement", "recording", "numpy-asr-agreement"): _agreement.MEASURES,
        ("metrics.asr_agreement", "by_span", "numpy-asr-agreement"): _agreement.MEASURES,
    }
    tables: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for (task, port, backend), columns in declared.items():
        tables.setdefault((task, port), {})[backend] = dict(columns)
    for (task, port), expected in tables.items():
        assert _entries()[task]["outputs"][port]["columns"] == expected, (task, port)


@pytest.mark.contract
def test_the_catalogue_is_json_and_points_each_task_at_its_page_and_schema() -> None:
    """The catalogue serialises as JSON; each entry points at its page and its full schema."""
    document = json.loads(json.dumps(_document()))
    assert document["format"] == _catalog.FORMAT
    for entry in document["tasks"]:
        assert entry["page"] == f"tasks/{entry['name']}.html"
        assert entry["schema"] == f"tasks/{entry['name']}.json"


@pytest.mark.contract
def test_a_task_page_leads_with_what_it_answers_and_gives_and_ends_with_the_programming_details() -> None:
    """Sections run: questions, use, facts at a glance, what you get, example, limits, choice of a model, settings."""
    for name, entry in _entries().items():
        page = _pages()[f"tasks/{name}.html"].markdown
        order = (
            "**Helps answer:**",
            f"**Used for:** {entry['research_use']}",
            "**Runs on:**",
            "\n## What you get",
            "\n## Example",
            "\n## Limits and accuracy",
            "\n## Choosing a model" if entry["models"] else "\n## How it is computed",
            "\n## Settings and programming details",
        )
        positions = [page.index(heading) for heading in order]
        assert positions == sorted(positions), name
        assert all(f"- {limit}" in page for limit in entry["limits"])
        for out in entry["outputs"].values():
            assert out["units"] in page and out["measures"] in page


@pytest.mark.contract
def test_every_task_page_names_each_backend_with_its_commercial_use_and_the_default_model() -> None:
    """Each task's page names each backend with when to pick it and its commercial use, and its default model."""
    for name, entry in _entries().items():
        page = _pages()[f"tasks/{name}.html"].markdown
        for backend in entry["backends"]:
            row = [line for line in page.splitlines() if line.startswith(f"| `{backend['name']}` ")][0]
            assert row.split(" | ")[-2] == (backend["license"] or {}).get("commercial_use", "unknown")
        assert entry["default_model"] is None or entry["default_model"].split("@")[0] in page
        assert f"({name}.json)" in page


@pytest.mark.contract
def test_the_home_page_leads_to_each_question_and_its_page_to_each_task() -> None:
    """The home page has every question under its id, linked to a page that links each task that answers it."""
    home = _pages()["index.html"].markdown
    for question in _document()["questions"]:
        section = home.split(f'<a id="{question["id"]}"></a>', 1)[1].split("<a id=", 1)[0]
        assert question["question"] in section and f"({question['page']})" in section
        page = _question(question["id"])
        for task in question["tasks"]:
            assert f"(../../tasks/{task}.html)" in page
        for pipeline in question["pipelines"]:
            assert f"(../../pipelines.html#{pipeline})" in page


@pytest.mark.contract
def test_the_home_page_leads_to_install_and_the_comparisons_before_the_questions() -> None:
    """Install, the quick start and the comparisons are linked above the first question, and so is a first example."""
    home = _pages()["index.html"].markdown.split("## What do you want to know")[0]
    assert all(f"({page}.html)" in home for page in ("install", "quickstart", "tasks", "comparisons"))
    assert "sl.audio.speech_to_text(" in home and "uv pip install" in home


@pytest.mark.contract
def test_a_task_in_a_comparison_links_it_and_so_do_its_questions() -> None:
    """A task page names each comparison the task is in, at a glance and beside its limits; so does a question page."""
    compared = _comparisons.links(_root())
    assert compared
    for task, found in compared.items():
        page = _pages()[f"tasks/{task}.html"].markdown
        for name, title in found:
            assert page.count(f"[{title}](../comparisons.html#{name})") == 2, (task, name)  # noqa: PLR2004
            for question in _entries()[task]["questions"]:
                assert f"[{title}](../../comparisons.html#{name})" in _question(question), (question, name)


@pytest.mark.contract
def test_a_task_page_says_at_a_glance_what_is_refused_and_each_model_whether_it_runs() -> None:
    """What a run refuses by default is above the first section, and each model's row says yes or refused."""
    for name, entry in _entries().items():
        page = _pages()[f"tasks/{name}.html"].markdown
        glance = page.split("## What you get")[0]
        assert ("**Refused until you allow it:**" in glance) is bool(entry["refused_by_default"]), name
        assert all(f"`{refused}`" in glance for refused in entry["refused_by_default"])
        for model in entry["models"]:
            refused = bool(model["refused"])
            assert set(model["refused"]) <= set(entry["refused_by_default"]) and (
                refused or model["id"] not in entry["refused_by_default"]
            )
            assert ("refused until you allow it" in _row(page, f"`{model['name']}`")) is refused, (name, model["ref"])


def _listed(menu: _site.Nav) -> list[str]:
    return [path for _, under in menu for path in ([under] if isinstance(under, str) else _listed(under))]


@pytest.mark.contract
def test_the_menu_has_each_page_once_and_no_list_of_all_tasks() -> None:
    """Every page is in the menu once, and the tasks are under the question each answers first."""
    menu = _site.navigation(list(_pages().values()), _document())
    assert sorted(_listed(menu)) == sorted(_pages())
    tasks = dict(menu)["Tasks"]
    assert isinstance(tasks, list)
    groups = {title: _listed(under) for title, under in tasks if isinstance(under, list)}
    for question in _document()["questions"]:
        first = {e["page"] for e in _entries().values() if e["questions"][0] == question["id"]}
        assert set(groups[question["question"]]) == {question["page"], *first}


@pytest.mark.contract
def test_llms_txt_links_every_page_by_question_with_units_and_llms_full_holds_every_page() -> None:
    """`llms.txt` lists tasks under their questions with units and links every page; `llms-full.txt` holds them."""
    pages = list(_pages().values())
    index, full = _site.llms_txt(pages, _document(), "https://example.org/docs/"), _site.llms_full(pages)
    assert index.startswith("# senselab\n\n> ")
    for page in pages:
        assert f"](https://example.org/docs/{page.markdown_path})" in index
        assert page.markdown in full
    for question in _document()["questions"]:
        assert f"### {question['question']}" in index
    assert "Units: " in index and "](https://example.org/docs/tasks.json)" in index


@pytest.mark.contract
def test_the_quick_start_page_shows_the_file_ci_runs() -> None:
    """The quick start page embeds `docs_site/quickstart.py` verbatim, so the page shows what CI executes."""
    source = (_root() / _site.SOURCES / "quickstart.py").read_text("utf-8")
    assert source.strip() in _pages()["quickstart.html"].markdown


@pytest.mark.logic
def test_a_1x_mapping_naming_an_undeclared_task_is_refused(tmp_path: Path) -> None:
    """The 1.x page refuses a row whose 2.x task is not declared, naming it."""
    (tmp_path / _site.SOURCES).mkdir()
    (tmp_path / _site.SOURCES / _site.FROM_1X).write_text(
        "rows:\n- {1x: transcribe_audios, tasks: [audio.nonsense], status: same}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="audio.nonsense"):
        _site.from_1x(tmp_path, [{"name": "audio.speech_to_text"}])


@pytest.mark.logic
@pytest.mark.parametrize(
    "row",
    [
        "{1x: 'WER, MER', tasks: [], status: same, MER: null}",
        "{1x: resample_audios, tasks: [], status: ported}",
    ],
    ids=["stray-key", "unknown-status"],
)
def test_a_1x_row_with_a_stray_key_or_unknown_status_is_refused(tmp_path: Path, row: str) -> None:
    """A row split by an unquoted comma (a stray key) or with a status outside the list fails the build."""
    (tmp_path / _site.SOURCES).mkdir()
    (tmp_path / _site.SOURCES / _site.FROM_1X).write_text(f"rows:\n- {row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown status"):
        _site.from_1x(tmp_path, [])


@pytest.mark.contract
def test_each_question_example_names_a_question_says_where_it_runs_and_is_on_its_page() -> None:
    """An example is `<question id>.py` or `pipeline_<name>.py`, states where it runs, and is on that page."""
    examples = sorted((_root() / _site.SOURCES / _site.EXAMPLES).glob("[!_]*.py"))
    assert examples
    known = {q.id for q in QUESTIONS} | {f"{_site.PIPELINE_EXAMPLE}{name}" for name in PIPELINES}
    assert {f"{_site.PIPELINE_EXAMPLE}{name}" for name in PIPELINES} <= {path.stem for path in examples}
    for path in examples:
        text = path.read_text("utf-8")
        assert path.stem in known
        assert re.search(r"^# runs-on: (cpu|gpu)\b", text, re.MULTILINE), path.name
        ours = path.stem.startswith(_site.PIPELINE_EXAMPLE)
        assert text.strip() in (_pages()["pipelines.html"].markdown if ours else _question(path.stem))


@pytest.mark.contract
def test_a_questions_note_is_under_its_example() -> None:
    """The private-information example says why its two lists name and split the spans differently."""
    (question,) = [q for q in QUESTIONS if q.id == "private-information"]
    assert "reference annotation" in question.note
    assert "leaves out the state, `MA`" in question.note
    section = _question(question.id)
    assert section.index("Example (`docs_site/examples/") < section.index(question.note)


@pytest.mark.contract
def test_the_video_pipeline_example_reduces_the_frames_first() -> None:
    """The `localize_events` example reduces each video, as its limits say, and gives the pipeline the reduced one."""
    page = _pages()["pipelines.html"].markdown.split("## `localize_events`")[1].split("\n## ")[0]
    assert 'sl.video.Standardize(profile="transient", resolution=640), video=' in page
    assert "video=small.out.video" in page


@pytest.mark.contract
def test_a_task_the_user_declares_is_not_in_the_catalogue() -> None:
    """The pages are of the packaged tasks, whatever else the process has declared."""
    code = (
        "from senselab_core.kernel.declare import REGISTRY\n"
        "from senselab.reference import _catalog\n"
        "spec = next(s for s in REGISTRY.tasks() if s.name == 'signal.resample')\n"
        "REGISTRY.add_task(spec.model_copy(update={'name': 'mine.resample'}), (), __name__)\n"
        "assert 'mine.resample' not in [t['name'] for t in _catalog.catalogue()['tasks']]\n"
    )
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert ran.returncode == 0, ran.stderr[-2000:]


@pytest.mark.contract
def test_the_evaluation_question_links_to_the_evaluation_reference() -> None:
    """A reader asking how well a model does finds `senselab.evaluation` and its reference page."""
    section = _question("evaluating-models")
    assert "`sl.evaluation`" in section
    assert "`classification_report`" in section and "`compare`" in section and "sl.evaluation.compare(" in section
    assert "`check_robustness`" in section and "sl.evaluation.check_robustness(" in section
    assert "(../../api/senselab/reference/evaluation.html)" in section
    assert importlib.util.find_spec("senselab.reference.evaluation") is not None


@pytest.mark.contract
def test_samples_name_path_inputs_and_every_example_pins_the_one_dataset_commit() -> None:
    """A sample feeds a declared path input; every docs example downloads `EXAMPLE_DATASET` at its revision only."""
    for task, ports in SAMPLES.items():
        (spec,) = [s for s in PACKAGED_REGISTRY.tasks() if s.name == task]
        for port, path in ports.items():
            assert input_binding(spec.inputs[port]) == "path", (task, port)
            assert f'"{path}"' in _entries()[task]["example"]["python"]
    repo, revision = EXAMPLE_DATASET
    sources = [e["example"]["python"] for e in _entries().values()]
    sources += [p.read_text("utf-8") for p in (_root() / _site.SOURCES / _site.EXAMPLES).glob("*.py")]
    for source in sources:
        if "hf_hub_download" in source:
            assert set(re.findall(r'revision="([^"]*)"', source)) == {revision}
            assert set(re.findall(r'hf_hub_download\(\s*"([^"]*)"', source)) == {repo}


@pytest.mark.contract
def test_each_question_example_runs_on_its_own() -> None:
    """A question example imports only `senselab`, `huggingface_hub` and the standard library: it runs as shown."""
    allowed = {"senselab", "huggingface_hub", *sys.stdlib_module_names}
    for path in (_root() / _site.SOURCES / _site.EXAMPLES).glob("*.py"):
        assert not path.name.startswith("_"), path.name
        tree = ast.parse(path.read_text("utf-8"))
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert {m.split(".")[0] for m in imported} <= allowed, path.name


SUFFIXES = {"_ns": "ns", "_ppm": "ppm", "_hz": "Hz", "_db": "dB"}
"""Field and column name suffixes that state a unit, and that unit."""


def _suffixed_fields(model: object, seen: set[object] | None = None) -> set[str]:
    """Return the field names, at any depth of a kernel model, that end in a unit suffix."""
    seen = set() if seen is None else seen
    if not isinstance(model, type) or not issubclass(model, BaseModel) or model in seen:
        return set()
    seen.add(model)
    found = {n for n in model.model_fields if n.endswith(tuple(SUFFIXES))}
    for field in model.model_fields.values():
        stack = [field.annotation]
        while stack:
            annotation = stack.pop()
            stack.extend(typing.get_args(annotation))
            found |= _suffixed_fields(annotation, seen)
    return found


@pytest.mark.contract
def test_every_unit_named_by_a_field_or_column_suffix_is_the_unit_declared() -> None:
    """A stored field or a value column ending `_ns`, `_ppm`, `_hz` or `_db` is declared in that unit.

    Each such field of an output's kernel type is listed in the output's `fields` with its suffix's unit, the output's
    `units` never call a time stored in nanoseconds seconds, and each such column's declared unit is the suffix's.
    """
    disagree = {}
    for entry in _entries().values():
        for port, out in entry["outputs"].items():
            fields = _suffixed_fields(input_model(out["type"].removeprefix("list[").removesuffix("]")))
            for name in fields:
                assert out["fields"].get(name) == SUFFIXES["_" + name.rsplit("_", 1)[1]], (entry["name"], port, name)
            if any(n.endswith("_ns") for n in fields):
                assert not re.search(r"\bseconds?\b", out["units"], re.IGNORECASE), (entry["name"], port)
            for backend, cols in out["columns"].items():
                for column, unit in cols.items():
                    suffix = "_" + column.rsplit("_", 1)[-1].lower()
                    if suffix in SUFFIXES and unit != SUFFIXES[suffix]:
                        disagree[(entry["name"], backend, column)] = unit
    assert disagree == {}


@pytest.mark.contract
def test_no_output_carries_an_example_value_until_one_is_recorded_from_a_run() -> None:
    """Outputs describe what they measure; their declared keys hold no example value."""
    for entry in _entries().values():
        for out in entry["outputs"].values():
            assert set(out) == {"type", "measures", "units", "resolution", "columns", "fields"}


def _current_call(task: str, backend: str) -> dict[str, Any]:
    """Return the record of a call of `task` on `backend` with its default model, as this build would make it."""
    entry = _entries()[task]
    (spec,) = [b for b in PACKAGED_REGISTRY.backends(task) if b.name == backend]
    return {
        "task": task,
        "version": entry["version"],
        "backend": backend,
        "backend_version": spec.version,
        "device": "cpu",
        "env_lock": lock_file_sha(env_lock(spec)),
        "model": entry["default_model"],
        "model_given": False,
    }


def _shown(path: Path, source: str = "src") -> str:
    return _site.recorded_output(path, source, _entries())


def _record(tmp_path: Path, source: str, **changes: Any) -> Path:  # noqa: ANN401 - record fields of any JSON type
    run: dict[str, Any] = {
        "returncode": 0,
        "stdout": "SPEAKER_00: 0.00-4.21 s",
        "started": "2026-12-26T12:00:00+00:00",
        "senselab_commit": "c" * 40,
        "source_commit": "a" * 40,
        "dirty": False,
        "example_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "dataset": {"repo": EXAMPLE_DATASET[0], "revision": EXAMPLE_DATASET[1]},
        "calls": [_current_call("audio.diarize", "pyannote")],
        "platform": {"system": "Linux"},
        "ci_run": "https://example.org/run/1",
        **changes,
    }
    path = tmp_path / "q.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


@pytest.mark.logic
def test_a_current_record_shows_its_output_with_what_ran_and_no_note(tmp_path: Path) -> None:
    """A record of this example and dataset, made with the current declarations, shows its stdout and each call.

    The commit it was made at does not matter.
    """
    shown = _shown(_record(tmp_path, "src"))
    call = _current_call("audio.diarize", "pyannote")
    for part in ("SPEAKER_00: 0.00-4.21 s", "c" * 12, "a" * 12, "`audio.diarize`", "`pyannote`", call["model"]):
        assert part in shown
    assert "Note:" not in shown


@pytest.mark.logic
@pytest.mark.parametrize(
    ("key", "value", "said"),
    [
        ("version", "0", "`audio.diarize` v`0`; this build has v`"),
        ("backend_version", "0", "backend `pyannote` v`0`; this build has v`"),
        ("env_lock", "0" * 64, "another `pyannote` environment lock"),
        ("model", "m@" + "d" * 40, "this build's default is `"),
    ],
)
def test_a_record_made_with_other_declarations_says_which(tmp_path: Path, key: str, value: str, said: str) -> None:
    """A call recorded with another task version, backend version, env lock or default model is noted as such."""
    call = {**_current_call("audio.diarize", "pyannote"), key: value}
    shown = _shown(_record(tmp_path, "src", calls=[call]))
    assert "Note:" in shown and said in shown and "SPEAKER_00" in shown


@pytest.mark.logic
def test_a_model_the_example_names_is_not_compared_with_the_default(tmp_path: Path) -> None:
    """A call given its model is current whatever the default is."""
    call = {**_current_call("audio.diarize", "pyannote"), "model": "m@" + "d" * 40, "model_given": True}
    assert "Note:" not in _shown(_record(tmp_path, "src", calls=[call]))


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes", [{"example_sha256": "0" * 64}, {"dataset": {"repo": "r", "revision": "e" * 40}}], ids=["example", "data"]
)
def test_a_record_of_another_example_or_dataset_revision_is_stale_and_hidden(tmp_path: Path, changes: Any) -> None:  # noqa: ANN401
    """A record of another example source or dataset revision than this build's is stale, its output hidden."""
    shown = _shown(_record(tmp_path, "src", **changes))
    assert "stale" in shown and "SPEAKER_00" not in shown


@pytest.mark.logic
def test_a_record_from_a_modified_checkout_says_so(tmp_path: Path) -> None:
    """A record made from a checkout with local changes is never shown as current."""
    assert "local modifications" in _shown(_record(tmp_path, "src", dirty=True))


@pytest.mark.logic
def test_a_failed_or_missing_record_shows_no_output(tmp_path: Path) -> None:
    """A failed run shows that it failed and no output; a missing record says it is not recorded."""
    failed = _shown(_record(tmp_path, "src", returncode=1))
    assert "failed" in failed and "SPEAKER_00" not in failed
    assert "not been recorded" in _shown(tmp_path / "absent.json")


REQUIRE_RENDERER = "SENSELAB_REQUIRE_DOCS_RENDERER"
"""Set by the docs preview job, where the render tests must run: without Zensical they fail instead of skipping."""


def _render(markdown: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Return `markdown` as HTML, made by Python-Markdown with the extensions the docs site has."""
    if os.environ.get(REQUIRE_RENDERER):
        assert importlib.util.find_spec("zensical") is not None, "the docs preview job renders with Zensical"
    python_markdown = pytest.importorskip("markdown")
    pytest.importorskip("pymdownx")
    monkeypatch.syspath_prepend(str(_root() / "scripts"))
    project = tomllib.loads((_root() / "docs_style" / "zensical.toml").read_text("utf-8"))["project"]
    given = dict(project["markdown_extensions"])
    given |= {f"pymdownx.{name}": settings for name, settings in given.pop("pymdownx").items()}
    return str(python_markdown.markdown(markdown, extensions=["tables", *given], extension_configs=given))


@pytest.mark.logic
def test_a_table_names_the_column_of_each_cell_and_marks_the_license_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A phone shows a row as a card, so each cell has its column's name; an answer keeps its words."""
    table = (
        "| Model | Commercial use | Runs by default |\n|---|---|---|\n"
        "| `a` | yes, no | refused until you allow it |\n| `b` | unknown | no: non-commercial |\n"
    )
    html = _render(table, monkeypatch)
    assert all(f'data-label="{name}"' in html for name in ("Model", "Commercial use", "Runs by default"))
    assert '<span class="answer answer-yes">yes</span> <span class="answer answer-no">no</span>' in html
    assert '<span class="answer answer-no">refused until you allow it</span>' in html
    assert '<span class="answer answer-unknown">unknown</span>' in html
    assert '<span class="answer answer-no">no: non-commercial</span>' in html
    assert "data-cards" in html and "data-cards" not in _render("| a | b |\n|---|---|\n| c | d |\n", monkeypatch)


@pytest.mark.logic
def test_a_list_after_text_and_markdown_under_a_fold_are_rendered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A docstring's list needs no empty line before it, and a table under a fold is a table."""
    assert _render("These:\n- one\n- two\n", monkeypatch).count("<li>") == 2  # noqa: PLR2004
    assert "<li>" not in _render("```text\nThese:\n- one\n```\n", monkeypatch)
    assert "<table" in _render(fold("Columns", "| a | b |\n|---|---|\n| c | d |"), monkeypatch)


HOSTILE = "[y](javascript:alert(2)) ![i](http://e.x/a.png) *z* <script>alert(1)</script> <img src=x onerror=1> ``"
"""Markdown and HTML that must stay text wherever a record field is shown."""


@pytest.mark.logic
def test_markup_in_any_record_field_renders_inert_through_the_docs_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every record field, rendered as the docs render it, gives no link, image, emphasis or script.

    The page's markdown is also the `.md` copy and part of `llms-full.txt`, so it is checked rendered as well; it holds
    the text itself, not HTML entities.
    """
    path = _record(
        tmp_path,
        "src",
        stdout="don't ``` " + HOSTILE,
        started=HOSTILE,
        ci_run="javascript:alert(1)",
        platform={"system": HOSTILE},
        calls=[
            {
                "task": HOSTILE,
                "version": HOSTILE,
                "backend": HOSTILE,
                "backend_version": HOSTILE,
                "device": HOSTILE,
                "model": HOSTILE,
                "model_given": True,
            }
        ],
    )
    markdown = _shown(path)
    assert "don't" in markdown and "&#x27;" not in markdown and "&lt;" not in markdown
    rendered = _render(markdown, monkeypatch)
    for live in ("<a ", "<img", "<em", "<script"):
        assert live not in rendered, live
    assert "<pre>" in rendered and "&lt;script&gt;" in rendered


def _example(root: Path, name: str, runs_on: str) -> str:
    source = f'"""An example."""\n# runs-on: {runs_on}\n'
    (root / _site.SOURCES / _site.EXAMPLES).mkdir(parents=True, exist_ok=True)
    (root / _site.SOURCES / _site.EXAMPLES / f"{name}.py").write_text(source, encoding="utf-8")
    return source


@pytest.mark.logic
def test_a_gpu_example_shows_its_committed_record_and_a_cpu_example_its_ci_record(tmp_path: Path) -> None:
    """A GPU example reads `RECORDS` (committed, from the cluster); a CPU example reads `OUTPUTS` (CI artifacts)."""
    for name, runs_on, folder in (("g", "gpu", _site.RECORDS), ("c", "cpu", _site.OUTPUTS)):
        source = _example(tmp_path, name, runs_on)
        (tmp_path / _site.SOURCES / folder).mkdir(parents=True, exist_ok=True)
        _record(tmp_path / _site.SOURCES / folder, source).rename(tmp_path / _site.SOURCES / folder / f"{name}.json")
        assert "SPEAKER_00" in _site.example_slot(tmp_path, name, _entries())


@pytest.mark.logic
def test_a_committed_record_of_a_cpu_example_is_refused(tmp_path: Path) -> None:
    """Only a GPU example may have a committed record; one for a CPU example fails the build, naming it."""
    source = _example(tmp_path, "c", "cpu")
    (tmp_path / _site.SOURCES / _site.RECORDS).mkdir(parents=True)
    _record(tmp_path / _site.SOURCES / _site.RECORDS, source).rename(
        tmp_path / _site.SOURCES / _site.RECORDS / "c.json"
    )
    with pytest.raises(ValueError, match="c.json"):
        _site.check_records(tmp_path)


@pytest.mark.contract
def test_merge_windows_states_both_kinds_of_time_it_returns() -> None:
    """`signal.merge_windows` returns `Intervals` or `Events` (a Protocol port the field walk cannot read)."""
    out = _entries()["signal.merge_windows"]["outputs"]["merged"]
    assert all(f"`{f}`" in out["units"] for f in ("start_ns", "end_ns", "time_ns"))
    assert "time step" in out["resolution"] and "Sample-exact" not in out["resolution"]


@pytest.mark.logic
def test_an_unknown_include_is_refused_naming_the_known_ones() -> None:
    """A page naming an include the generator does not know fails the build with the known names."""
    with pytest.raises(KeyError, match="quickstart"):
        _site.expand("<!-- generated: nonsense -->", {"quickstart": lambda: ""})


def _row(page: str, first_cell: str) -> list[str]:
    """Return the cells of the table row of `page` that starts with `first_cell`."""
    (line,) = [ln for ln in page.splitlines() if ln.startswith(f"| {first_cell}")][:1]
    return [c.strip() for c in line.strip("|").split("|")]


@pytest.mark.contract
def test_each_backend_row_says_whether_its_code_and_its_models_allow_commercial_use() -> None:
    """A backend's env license says nothing of its models, so the table carries both."""
    for entry in _entries().values():
        page = _site.task_page(entry)
        assert "| Code: commercial use | Models: commercial use |" in page
        for backend in entry["backends"]:
            uses = {m["license"]["commercial_use"] for m in entry["models"] if backend["name"] in m["backends"]}
            uses |= {
                "unknown" if (c["license"] is None) else c["license"]["commercial_use"] for c in backend["companions"]
            }
            row = _row(page, f"`{backend['name']}`")
            assert row[-1] == (", ".join(sorted(uses)) or "-"), (entry["name"], backend["name"])


@pytest.mark.contract
def test_each_model_is_listed_as_model_takes_it() -> None:
    """The models table shows each model in the form that `model=` reads, also one at a URL or in a package."""
    for entry in _entries().values():
        page = _site.task_page(entry)
        for model in entry["models"]:
            assert f"| `{model['ref']}` |" in page, entry["name"]
            read = ModelRef.parse(model["ref"])
            assert (read.id, read.ref) == (model["id"], model["revision"]), entry["name"]


@pytest.mark.contract
def test_gpu_memory_a_cuda_backend_does_not_declare_is_said_to_be_undeclared() -> None:
    """A backend that runs on CUDA with no declared memory reads `not declared`, a CPU backend `-`."""
    for entry in _entries().values():
        page = _site.task_page(entry)
        for backend in entry["backends"]:
            if backend["device_memory_bytes"] is None:
                expected = "not declared" if "cuda" in backend["devices"] else "-"
                assert _row(page, f"`{backend['name']}`")[4] == expected, (entry["name"], backend["name"])


@pytest.mark.contract
def test_no_two_embedding_tasks_give_the_same_description() -> None:
    """Each task that returns an embedding says what its own vector is."""
    tasks = ("audio.embeddings", "audio.speaker_enrollment", "audio.embedding_mean", "audio.embedding_centre")
    said = [_site.gives(_entries()[t]) for t in tasks]
    assert len(set(said)) == len(said), said


@pytest.mark.logic
def test_a_1x_counterpart_given_in_words_may_not_name_a_declared_task(tmp_path: Path) -> None:
    """`in_2x` is for what has no page; a declared task belongs in `tasks`, so that it links."""
    (tmp_path / _site.SOURCES).mkdir()
    (tmp_path / _site.SOURCES / _site.FROM_1X).write_text(
        "rows:\n- {1x: f, tasks: [], in_2x: audio.speech_to_text and more, status: planned}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="audio.speech_to_text"):
        _site.from_1x(tmp_path, [{"name": "audio.speech_to_text"}])


def _figures(text: str, unit: str) -> list[int]:
    return [int(n.replace(",", "")) for n in re.findall(rf"(?<![\w.])(\d[\d,]*) {unit}\b", text)]


@pytest.mark.contract
def test_each_figure_in_the_prose_that_copies_a_declaration_matches_it() -> None:
    """Memory, input length, language count and default claims in `choose_when` and limits are the declared ones."""
    for entry in _entries().values():
        longest = {round(m["max_input_s"]) for m in entry["models"] if m["max_input_s"] is not None}
        default = [m for m in entry["models"] if m["default"]]
        for backend in entry["backends"]:
            said = backend["choose_when"]
            own = {
                round(m["max_input_s"])
                for m in entry["models"]
                if backend["name"] in m["backends"] and m["max_input_s"] is not None
            }
            assert set(_figures(said, "s")) <= own, (entry["name"], backend["name"])
            languages = len([v for v in backend["supports"].get("language", []) if v is not None])
            assert set(_figures(said, "languages")) <= {languages}, (entry["name"], backend["name"])
            if "the default" in said:
                serving = default[0]["backends"] if default else [entry["backends"][0]["name"]]
                assert backend["name"] in serving, (entry["name"], backend["name"])
        limits = " ".join(entry["limits"])
        memory = {round(b["device_memory_bytes"] / 1e9) for b in entry["backends"] if b["device_memory_bytes"]}
        assert set(_figures(limits, "GB")) <= memory, entry["name"]
        assert set(_figures(limits, "s")) <= longest, entry["name"]


@pytest.mark.contract
def test_the_counts_in_a_record_are_with_the_programming_details() -> None:
    """What a result's record counts is under the settings, once, and not among the limits of the tool."""
    page = _pages()["tasks/audio.diarize.html"].markdown
    limits, rest = page.split("## Limits and accuracy", 1)[1].split("## Choosing a model", 1)
    assert "`senselab:validation`, counts" not in limits
    assert rest.count("### What the record of a result counts") == 1


@pytest.mark.contract
def test_a_pipeline_shows_its_diagram_and_a_run_before_its_graph() -> None:
    """Each pipeline's section has its diagram, then a run, and its exact graph last, under a line that opens it."""
    page = _pages()["pipelines.html"].markdown
    for name in PIPELINES:
        section = page.split(f'<a id="{name}"></a>', 1)[1].split('<a id="', 1)[0]
        places = [
            section.index(said)
            for said in (
                "```mermaid",
                f"### One run of `{name}`",
                "The code of this run",
                "For developers: the exact graph",
                f"pipeline {name}",
            )
        ]
        assert places == sorted(places)
        assert section.count('<details markdown="1">') == 2


@pytest.mark.logic
def test_the_run_of_a_pipeline_is_drawn_beside_its_plan_while_its_record_is_current(tmp_path: Path) -> None:
    """A current record with provenance is drawn; without one, from another source, or failed, the plan is alone."""
    source = "# runs-on: gpu\n"
    example = tmp_path / _site.SOURCES / _site.EXAMPLES / "pipeline_voice_activity.py"
    example.parent.mkdir(parents=True)
    example.write_text(source, encoding="utf-8")
    path = _site.record_path(tmp_path, example.stem, source)
    path.parent.mkdir(parents=True)
    step = {"task": "audio.diarize", "model": None, "runs": 1}
    ran = {"steps": {"diarize": step}, "arrows": []}
    record = {
        "example_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "dataset": {"revision": EXAMPLE_DATASET[1]},
        "returncode": 0,
        "provenance": ran,
    }
    pipeline = {"name": "voice_activity", "diagram": "flowchart TB"}

    def drawn(**changed: Any) -> str:  # noqa: ANN401 - fields of a record
        path.write_text(json.dumps({**record, **changed}), encoding="utf-8")
        return _site._plan_and_run(tmp_path, pipeline)  # noqa: SLF001

    assert _site._plan_and_run(tmp_path, pipeline).count("```mermaid") == 1  # noqa: SLF001
    assert drawn().count("```mermaid") == 2 and "audio.diarize" in drawn()
    gone = {"steps": {"gone": step}, "arrows": []}
    for changed in ({"provenance": None}, {"example_sha256": "0"}, {"returncode": 1}, {"provenance": gone}):
        assert drawn(**changed).count("```mermaid") == 1
