"""The docs site's task catalogue and pages: generated from the registry and the catalogue, and nothing else."""

import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic_core import to_jsonable_python
from senselab._api.call import callable_names
from senselab.reference import _catalog, _site, _specs
from senselab_core.kernel.declare import REGISTRY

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


@pytest.mark.contract
def test_the_catalogue_is_json_and_points_each_task_at_its_page_and_schema() -> None:
    """The catalogue serialises as JSON; each entry points at its page and its full schema."""
    document = json.loads(json.dumps(_catalog.catalogue()))
    assert document["format"] == _catalog.FORMAT
    for entry in document["tasks"]:
        assert entry["page"] == f"tasks/{entry['name']}.html"
        assert entry["schema"] == f"tasks/{entry['name']}.json"


@pytest.mark.contract
def test_every_task_has_a_page_with_its_backend_licences_and_default_model() -> None:
    """Each task's page names each backend with its commercial use, and its default model."""
    pages = {p.path: p for p in _site.pages(_root())}
    for name, entry in _entries().items():
        page = pages[f"tasks/{name}.html"].markdown
        for backend in entry["backends"]:
            (row,) = [line for line in page.splitlines() if line.startswith(f"| `{backend['name']}` ")]
            assert backend["license"] is None or f"| {backend['license']['commercial_use']} |" in row
        assert entry["default_model"] is None or entry["default_model"].split("@")[0] in page
        assert f"({name}.json)" in page


@pytest.mark.contract
def test_llms_txt_links_every_page_and_llms_full_holds_every_page() -> None:
    """`llms.txt` links each page's markdown; `llms-full.txt` holds each page's markdown in full."""
    pages = _site.pages(_root())
    index, full = _site.llms_txt(pages, "https://example.org/docs/"), _site.llms_full(pages)
    assert index.startswith("# senselab\n\n> ")
    for page in pages:
        assert f"](https://example.org/docs/{page.markdown_path})" in index
        assert page.markdown in full
    assert "](https://example.org/docs/tasks.json)" in index


@pytest.mark.contract
def test_the_quick_start_page_shows_the_file_ci_runs() -> None:
    """The quick start page embeds `docs_site/quickstart.py` verbatim, so the page shows what CI executes."""
    pages = {p.path: p for p in _site.pages(_root())}
    source = (_root() / _site.SOURCES / "quickstart.py").read_text("utf-8")
    assert source.strip() in pages["quickstart.html"].markdown


@pytest.mark.logic
def test_an_unknown_include_is_refused_naming_the_known_ones() -> None:
    """A page naming an include the generator does not know fails the build with the known names."""
    with pytest.raises(KeyError, match="quickstart"):
        _site.expand("<!-- generated: nonsense -->", {"quickstart": lambda: ""})
