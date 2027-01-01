"""The check of a built docs site: a broken link and a load from another host are each found, and a good site passes."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from senselab.reference import _specs

pytestmark = pytest.mark.logic


def _load() -> ModuleType:
    root = _specs.checkout_root()
    assert root is not None
    spec = importlib.util.spec_from_file_location("docs_check", root / "scripts" / "docs_check.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["docs_check"] = module
    spec.loader.exec_module(module)
    return module


docs_check = _load()

GOOD = """<!doctype html><head><link rel="stylesheet" href="../look.css"><link rel="canonical" href="https://e.org/a">
<script src="../run.js"></script></head><h1 id="top">A</h1><a name="old"></a>
<a href="#top">up</a> <a href="../index.html#here%20it%20is">home</a> <a href="../">home</a>
<a href="/docs/index.html">x</a> <a href="https://example.org/elsewhere">out</a> <a href="mailto:a@example.org">mail</a>
<a href="../data.json">data</a>
<svg><use href="../icons.svg#one"></use></svg><img srcset="../a.png 1x, ../a.png 2x"><code>url(https://e.org/x)</code>"""


def _site(root: Path, body: str = GOOD, css: str = "a { background: url('a.png') }") -> Path:
    (root / "tasks").mkdir(parents=True)
    (root / "index.html").write_text(
        '<h1 id="here it is">Home</h1><a href="tasks/a.b.html#old">a</a>', encoding="utf-8"
    )
    (root / "tasks" / "a.b.html").write_text(body, encoding="utf-8")
    (root / "look.css").write_text(css, encoding="utf-8")
    for name in ("run.js", "data.json", "icons.svg", "a.png"):
        (root / name).write_text("", encoding="utf-8")
    return root


def test_a_site_whose_links_all_lead_somewhere_has_no_problem(tmp_path: Path) -> None:
    """Links to places, files, folders and other hosts pass, and so does an address that is only text."""
    assert docs_check.problems(_site(tmp_path), "/docs/") == []
    assert docs_check.main([str(tmp_path), "--base-path", "/docs/"]) == 0


@pytest.mark.parametrize(
    "link",
    ["missing.html", "#nowhere", "../index.html#nowhere", "../../above.html", "/other/index.html", "../tasks/"],
)
def test_a_link_that_leads_nowhere_is_named_with_its_page(tmp_path: Path, link: str) -> None:
    """A missing file, a missing place, and a link out of the site are each reported, and the check fails."""
    site = _site(tmp_path / "site", f'{GOOD}<a href="{link}">x</a>')
    (tmp_path / "above.html").write_text("", encoding="utf-8")
    [found] = docs_check.broken_links(site, "/docs/")
    assert found.startswith(f"tasks/a.b.html: {link} names no ")
    assert docs_check.main([str(site), "--base-path", "/docs/"]) == 1


@pytest.mark.parametrize(
    "markup",
    [
        '<link rel="stylesheet" href="https://fonts.example.org/css">',
        '<link rel="shortcut icon" href="//example.org/i.ico">',
        '<link rel="preconnect" href="https://fonts.example.org">',
        '<script src="https://cdn.example.org/x.js"></script>',
        '<img src="https://example.org/pixel.gif">',
        '<img srcset="../a.png 1x, https://example.org/a.png 2x">',
        '<iframe src="https://example.org/"></iframe>',
        "<style>@import url('https://fonts.example.org/css');</style>",
        '<p style="background: url(https://example.org/a.png)">x</p>',
    ],
)
def test_a_page_that_loads_from_another_host_is_named(tmp_path: Path, markup: str) -> None:
    """Each way a page can make a browser contact another host is reported with the page."""
    [found] = docs_check.outside_loads(_site(tmp_path, GOOD + markup))
    assert found.startswith("tasks/a.b.html: loads ") and "example.org" in found


def test_a_style_sheet_that_loads_from_another_host_is_named(tmp_path: Path) -> None:
    """A font or picture that a style sheet takes from another host is reported."""
    css = '@import "https://fonts.example.org/css";'
    assert docs_check.outside_loads(_site(tmp_path, css=css)) == ["look.css: loads https://fonts.example.org/css"]
