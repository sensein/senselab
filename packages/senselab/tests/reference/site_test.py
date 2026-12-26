"""The docs site's task catalogue and pages: generated from the registry and the catalogue, and nothing else."""

import ast
import hashlib
import json
import os
import re
import sys
import typing
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_core import to_jsonable_python
from senselab._api.call import callable_names
from senselab._api.information import ABOUT, EXAMPLE_DATASET, PIPELINES, QUESTIONS, SAMPLES
from senselab.metrics.tasks import _agreement
from senselab.reference import _catalog, _site, _specs
from senselab.video.tasks.frame_metrics import pyav as frame_metrics
from senselab.video.tasks.sample_frames import pyav as sample_frames
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import input_binding, input_model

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
def test_columns_a_task_declares_in_code_are_the_tables_of_its_outputs() -> None:
    """An output whose columns code declares as names with units shows them from that declaration."""
    declared = {
        ("video.sample_frames", "frames", "pyav"): sample_frames.COLUMNS,
        ("video.frame_metrics", "measures", "pyav"): frame_metrics.COLUMNS,
        ("video.frame_metrics", "tiles", "pyav"): frame_metrics.TILE_COLUMNS,
        ("metrics.asr_agreement", "recording", "numpy-asr-agreement"): _agreement.MEASURES,
        ("metrics.asr_agreement", "by_span", "numpy-asr-agreement"): _agreement.MEASURES,
    }
    for (task, port, backend), columns in declared.items():
        assert _entries()[task]["outputs"][port]["columns"] == {backend: dict(columns)}, (task, port)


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
def test_samples_name_path_inputs_and_every_example_pins_the_one_dataset_commit() -> None:
    """A sample feeds a declared path input; every docs example downloads `EXAMPLE_DATASET` at its revision only."""
    for task, ports in SAMPLES.items():
        (spec,) = [s for s in REGISTRY.tasks() if s.name == task]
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
    assert disagree == MISNAMED_COLUMNS


MISNAMED_COLUMNS = {("audio.voice_features", "praat", "range_ratio_intensity_db"): "1"}
"""Columns whose name states one unit while the code declares another, each a known defect of the column's name.

`range_ratio_intensity_db` is the ratio of two intensities in dB, so it has no unit; the name came from 1.x. Renaming
it changes the task's output and is tracked separately; this entry is removed when it is renamed.
"""


@pytest.mark.contract
def test_no_output_carries_an_example_value_until_one_is_recorded_from_a_run() -> None:
    """Outputs describe what they measure; their declared keys hold no example value."""
    for entry in _entries().values():
        for out in entry["outputs"].values():
            assert set(out) == {"type", "measures", "units", "resolution", "columns", "fields"}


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
        "calls": [
            {
                "task": "audio.diarize",
                "version": "2",
                "backend": "pyannote",
                "backend_version": "1",
                "device": "cpu",
                "model": "m@" + "d" * 40,
            }
        ],
        "platform": {"system": "Linux"},
        "ci_run": "https://example.org/run/1",
        **changes,
    }
    path = tmp_path / "q.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    return path


@pytest.mark.logic
def test_a_current_record_shows_its_output_with_what_ran(tmp_path: Path) -> None:
    """A record of this example, dataset and commit shows its stdout, the merge and head commits, and each call."""
    shown = _site.recorded_output(_record(tmp_path, "src"), "src", "a" * 40)
    for part in (
        "SPEAKER_00: 0.00-4.21 s",
        "c" * 12,
        "a" * 12,
        "`audio.diarize` v`2`",
        "`pyannote`",
        "cpu",
        "m@ddd",
    ):
        assert part in shown
    assert "another commit" not in shown


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes", [{"example_sha256": "0" * 64}, {"dataset": {"repo": "r", "revision": "e" * 40}}], ids=["example", "data"]
)
def test_a_record_of_another_example_or_dataset_revision_is_stale_and_hidden(tmp_path: Path, changes: Any) -> None:  # noqa: ANN401
    """A record of another example source or dataset revision than this build's is stale, its output hidden."""
    shown = _site.recorded_output(_record(tmp_path, "src", **changes), "src", "a" * 40)
    assert "stale" in shown and "SPEAKER_00" not in shown


@pytest.mark.logic
def test_a_record_from_an_earlier_commit_or_a_modified_checkout_says_so(tmp_path: Path) -> None:
    """A record made at another commit, or from a checkout with local changes, is never shown as current."""
    assert "another commit" in _site.recorded_output(_record(tmp_path, "src"), "src", "f" * 40)
    assert "local modifications" in _site.recorded_output(_record(tmp_path, "src", dirty=True), "src", "a" * 40)


@pytest.mark.logic
def test_a_failed_or_missing_record_shows_no_output(tmp_path: Path) -> None:
    """A failed run shows that it failed and no output; a missing record says it is not recorded."""
    failed = _site.recorded_output(_record(tmp_path, "src", returncode=1), "src", "a" * 40)
    assert "failed" in failed and "SPEAKER_00" not in failed
    assert "not been recorded" in _site.recorded_output(tmp_path / "absent.json", "src", "a" * 40)


REQUIRE_RENDERER = "SENSELAB_REQUIRE_DOCS_RENDERER"
"""Set by the docs preview job, where the render test must run: without pdoc it fails instead of skipping."""

HOSTILE = "[y](javascript:alert(2)) ![i](http://e.x/a.png) *z* <script>alert(1)</script> <img src=x onerror=1> ``"
"""Markdown and HTML that must stay text wherever a record field is shown."""


@pytest.mark.logic
def test_markup_in_any_record_field_renders_inert_through_the_docs_renderer(tmp_path: Path) -> None:
    """Every record field, rendered as the docs render it, gives no link, image, emphasis or script.

    The page's markdown is also the `.md` copy and part of `llms-full.txt`, so it is checked rendered as well; it holds
    the text itself, not HTML entities.
    """
    if os.environ.get(REQUIRE_RENDERER):
        import pdoc.render_helpers as pdoc_html  # noqa: PLC0415 - required where the docs build runs
    else:
        pdoc_html = pytest.importorskip("pdoc.render_helpers")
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
    markdown = _site.recorded_output(path, "src", "f" * 40)
    assert "don't" in markdown and "&#x27;" not in markdown and "&lt;" not in markdown
    rendered = str(pdoc_html.to_html(markdown))
    for live in ("<a ", "<img", "<em", "<script"):
        assert live not in rendered, live
    assert "<pre>" in rendered


def _example(root: Path, name: str, runs_on: str) -> str:
    source = f'"""An example."""\n# runs-on: {runs_on}\n'
    (root / _site.SOURCES / _site.EXAMPLES).mkdir(parents=True, exist_ok=True)
    (root / _site.SOURCES / _site.EXAMPLES / f"{name}.py").write_text(source, encoding="utf-8")
    return source


@pytest.mark.logic
@pytest.mark.logic
def test_a_gpu_example_shows_its_committed_record_and_a_cpu_example_its_ci_record(tmp_path: Path) -> None:
    """A GPU example reads `RECORDS` (committed, from the cluster); a CPU example reads `OUTPUTS` (CI artifacts)."""
    for name, runs_on, folder in (("g", "gpu", _site.RECORDS), ("c", "cpu", _site.OUTPUTS)):
        source = _example(tmp_path, name, runs_on)
        (tmp_path / _site.SOURCES / folder).mkdir(parents=True, exist_ok=True)
        _record(tmp_path / _site.SOURCES / folder, source).rename(tmp_path / _site.SOURCES / folder / f"{name}.json")
        assert "SPEAKER_00" in _site.example_slot(tmp_path, name, "a" * 40)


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
