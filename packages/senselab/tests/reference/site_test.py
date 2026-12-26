"""The docs site's task catalogue and pages: generated from the registry and the catalogue, and nothing else."""

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic_core import to_jsonable_python
from senselab._api.call import callable_names
from senselab._api.information import ABOUT, EXAMPLE_DATASET, PIPELINES, QUESTIONS, SAMPLES
from senselab.reference import _catalog, _site, _specs
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import input_binding

import senselab


@cache
def _entries() -> dict[str, dict[str, Any]]:
    return {e["name"]: e for e in _catalog.catalogue()["tasks"]}


def _root() -> Path:
    root = _specs.checkout_root()
    assert root is not None
    return root


@pytest.mark.contract
def test_the_catalogue_has_one_entry_per_declared_task_in_declaration_order() -> None:
    """`tasks.json` lists every declared task once, in the registry's order."""
    assert list(_entries()) == [s.name for s in REGISTRY.tasks()]


@pytest.mark.contract
def test_each_entry_carries_the_declared_ports_backends_and_param_defaults() -> None:
    """Each entry's ports, backends and params are the declaration's, each param with its declared default."""
    for spec in REGISTRY.tasks():
        entry = _entries()[spec.name]
        assert {p: v["type"] for p, v in entry["inputs"].items()} == dict(spec.inputs)
        assert {p: v["type"] for p, v in entry["outputs"].items()} == dict(spec.outputs)
        assert [b["name"] for b in entry["backends"]] == [b.name for b in REGISTRY.backends(spec.name)]
        fields = spec.params.model_fields
        assert list(entry["params"]) == list(fields)
        for name, field in fields.items():
            param = entry["params"][name]
            assert param["required"] is field.is_required()
            default = field.get_default(call_default_factory=True)
            assert field.is_required() or param["default"] == to_jsonable_python(default)


@pytest.mark.contract
def test_each_entry_names_its_modality_and_the_callables_it_generates() -> None:
    """The modality is the task's namespace, one of `MODALITIES`; the function and class resolve under `senselab`."""
    for spec in REGISTRY.tasks():
        entry = _entries()[spec.name]
        assert entry["modality"] == spec.name.split(".")[0] and entry["modality"] in _catalog.MODALITIES
        for path in callable_names(spec):
            node: object = senselab
            for part in path.split("."):
                node = getattr(node, part)
        assert entry["function"] == f"senselab.{callable_names(spec)[1]}"


@pytest.mark.contract
def test_each_backend_states_its_licence_devices_and_env_and_each_model_its_licence() -> None:
    """A backend's devices, env and licence flags and a model's licence come from the declarations and catalogue."""
    for spec in REGISTRY.tasks():
        entry = _entries()[spec.name]
        for declared, backend in zip(REGISTRY.backends(spec.name), entry["backends"], strict=True):
            assert backend["devices"] == list(declared.devices)
            assert backend["env"] == {"kind": declared.env.kind, "name": declared.env.name}
            assert backend["device_memory_bytes"] == declared.device_memory_bytes
            assert backend["license"] is None or {"expression", "commercial_use", "copyleft"} <= set(backend["license"])
        assert [m["id"] for m in entry["models"]] == [m["id"] for m in senselab.models(spec.name)]
        default = senselab.describe(spec.name)["default_model"]
        assert entry["default_model"] == default
        assert [m["default"] for m in entry["models"]] == [
            f"{m['id']}@{m['revision']}" == default for m in entry["models"]
        ]


@pytest.mark.contract
def test_the_example_calls_the_generated_function_with_each_required_param() -> None:
    """The example calls `sl.<function>` with every required param, valued by its schema example."""
    for spec in REGISTRY.tasks():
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


@pytest.mark.contract
def test_every_task_and_pipeline_says_what_each_output_measures_and_when_to_pick_each_backend() -> None:
    """`ABOUT` covers exactly the declared tasks, each one's output ports and backends; `PIPELINES` the pipelines."""
    assert set(ABOUT) == {s.name for s in REGISTRY.tasks()}
    for spec in REGISTRY.tasks():
        about = ABOUT[spec.name]
        assert set(about.outputs) == set(spec.outputs), spec.name
        assert set(about.backends) == {b.name for b in REGISTRY.backends(spec.name)}, spec.name
    for pipeline in senselab.packaged_pipelines():
        assert set(PIPELINES[pipeline["name"]].outputs) == set(pipeline["outputs"])
    assert set(PIPELINES) == {p["name"] for p in senselab.packaged_pipelines()}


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
def test_the_catalogue_is_json_and_points_each_task_at_its_page_and_schema() -> None:
    """The catalogue serialises as JSON; each entry points at its page and its full schema."""
    document = json.loads(json.dumps(_document()))
    assert document["format"] == _catalog.FORMAT
    for entry in document["tasks"]:
        assert entry["page"] == f"tasks/{entry['name']}.html"
        assert entry["schema"] == f"tasks/{entry['name']}.json"


@pytest.mark.contract
def test_a_task_page_leads_with_what_you_get_and_ends_with_the_api() -> None:
    """Sections run: what you get, use, limits, choosing a backend, example, API details."""
    order = (
        "## What you get",
        "## What it is used for",
        "## Limits",
        "## Choosing a backend",
        "## Example",
        "## API details",
    )
    for name, entry in _entries().items():
        page = _pages()[f"tasks/{name}.html"].markdown
        positions = [page.index(heading) for heading in order]
        assert positions == sorted(positions), name
        for out in entry["outputs"].values():
            assert out["units"] in page and out["measures"] in page


@pytest.mark.contract
def test_every_task_page_names_each_backend_with_its_commercial_use_and_the_default_model() -> None:
    """Each task's page names each backend with when to pick it and its commercial use, and its default model."""
    for name, entry in _entries().items():
        page = _pages()[f"tasks/{name}.html"].markdown
        for backend in entry["backends"]:
            row = [line for line in page.splitlines() if line.startswith(f"| `{backend['name']}` ")][0]
            assert row.endswith(f"| {(backend['license'] or {}).get('commercial_use', 'unknown')} |")
        assert entry["default_model"] is None or entry["default_model"].split("@")[0] in page
        assert f"({name}.json)" in page


@pytest.mark.contract
def test_the_home_page_lists_each_question_with_its_tasks() -> None:
    """The home page holds every question, linked to each task that answers it."""
    home = _pages()["index.html"].markdown
    for question in _document()["questions"]:
        section = home.split(f'<a id="{question["id"]}"></a>', 1)[1].split("<a id=", 1)[0]
        assert question["question"] in section
        for task in question["tasks"]:
            assert f"(tasks/{task}.html)" in section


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
    """An example file is `<question id>.py`, states `# runs-on: cpu` or `gpu`, and the home page embeds it."""
    examples = sorted((_root() / _site.SOURCES / _site.EXAMPLES).glob("[!_]*.py"))
    assert examples
    known = {q.id for q in QUESTIONS}
    for path in examples:
        text = path.read_text("utf-8")
        assert path.stem in known
        assert re.search(r"^# runs-on: (cpu|gpu)\b", text, re.MULTILINE), path.name
        assert text.strip() in _pages()["index.html"].markdown


@pytest.mark.contract
def test_samples_name_path_inputs_and_the_docs_examples_pin_the_same_dataset_commit() -> None:
    """A sample feeds a declared input port read from a path; `docs_site/examples` reads `EXAMPLE_DATASET` too."""
    for task, ports in SAMPLES.items():
        (spec,) = [s for s in REGISTRY.tasks() if s.name == task]
        for port, path in ports.items():
            assert input_binding(spec.inputs[port]) == "path", (task, port)
            assert f'"{path}"' in _entries()[task]["example"]["python"]
    helper = (_root() / _site.SOURCES / _site.EXAMPLES / "_dataset.py").read_text("utf-8")
    repo, revision = EXAMPLE_DATASET
    assert f'REPO = "{repo}"' in helper and f'REVISION = "{revision}"' in helper


@pytest.mark.contract
def test_no_output_carries_an_example_value_until_one_is_recorded_from_a_run() -> None:
    """Outputs describe what they measure; no hand-written example value reaches the pages or `tasks.json`."""
    for entry in _entries().values():
        for out in entry["outputs"].values():
            assert "example" not in out
        assert "Looks like" not in _pages()[entry["page"]].markdown


@pytest.mark.logic
def test_a_recorded_output_shows_its_provenance_and_a_failed_or_missing_one_says_so(tmp_path: Path) -> None:
    """A recorded run shows its stdout with the commit, dataset revision and task versions; a failure shows none."""
    run: dict[str, Any] = {
        "returncode": 0,
        "stdout": "SPEAKER_00: 0.00-4.21 s",
        "started": "2026-12-26T12:00:00+00:00",
        "senselab_commit": "c" * 40,
        "source_commit": "a" * 40,
        "dataset": {"repo": "r", "revision": "b" * 40},
        "tasks": {"audio.diarize": {"version": "2", "default_model": "m@c"}},
        "platform": {"system": "Linux"},
        "ci_run": "https://example.org/run/1",
    }
    path = tmp_path / "q.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    shown = _site.recorded_output(path)
    assert run["stdout"] in shown and "a" * 12 in shown and "b" * 12 in shown and "`audio.diarize` v2 (m@c)" in shown
    path.write_text(json.dumps({**run, "returncode": 1}), encoding="utf-8")
    assert run["stdout"] not in _site.recorded_output(path) and "failed" in _site.recorded_output(path)
    assert "not been recorded" in _site.recorded_output(tmp_path / "absent.json")


@pytest.mark.logic
def test_an_unknown_include_is_refused_naming_the_known_ones() -> None:
    """A page naming an include the generator does not know fails the build with the known names."""
    with pytest.raises(KeyError, match="quickstart"):
        _site.expand("<!-- generated: nonsense -->", {"quickstart": lambda: ""})
