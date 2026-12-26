"""Build the 2.x docs site into a directory: the guide and task pages, the machine-readable files and the references.

Writes, under ``OUT``: each page of ``senselab.reference._site.pages`` as HTML with its markdown beside it,
``tasks.json`` and ``tasks/<task>.json`` (``senselab.describe``), ``llms.txt`` and ``llms-full.txt``, the API
reference of the public ``senselab`` package under ``api/`` and the developer reference of ``senselab_core`` and
``senselab_worker`` under ``dev/``. Needs the ``docs`` dependency group (pdoc).

Usage::

    uv run python scripts/build_docs.py OUT [--base-url URL]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pdoc
import pdoc.render
import pdoc.render_helpers
from senselab.reference import _site
from senselab.reference._catalog import MODALITIES, catalogue
from senselab.reference._render import UNAVAILABLE

import senselab

ROOT = Path(__file__).resolve().parents[1]
THEME = ROOT / "docs_style" / "pdoc-theme"
FAVICON = "https://readthedocs.org/favicon.ico"
API = ("senselab", "senselab.pipelines", "senselab.reference")
API_EXCLUDED = (
    *(f"!senselab.{m}" for m in MODALITIES),
    *(f"!senselab.reference.{m}" for m in ("_api", "_catalog", "_code_pages", "_render", "_site", "_specs")),
)
"""The task namespaces, documented by the task pages, and the private page generators."""
DEV = ("senselab_core", "senselab_worker")
NAV_REFERENCES = (("API reference", "api/senselab.html"), ("Developer reference", "dev/index.html"))
NAV_MACHINE = (("llms.txt", "llms.txt"), ("tasks.json", "tasks.json"))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _render_page(page: _site.Page, pages: list[_site.Page]) -> str:
    up = "../" * page.path.count("/")
    guides = [(p.title, p.path) for p in pages if not p.path.startswith("tasks/")]
    html = pdoc.render_helpers.to_html(page.markdown)
    return pdoc.render.env.get_template("site.html.jinja2").render(
        title=page.title,
        body=html,
        toc=getattr(html, "toc_html", "") or "",
        up=up,
        current=page.path,
        guides=guides,
        references=NAV_REFERENCES,
        machine=NAV_MACHINE,
        markdown=page.markdown_path.rsplit("/", 1)[-1],
    )


def _pdoc(modules: tuple[str, ...], out: Path) -> None:
    pdoc.pdoc(*modules, output_directory=out)


def main(argv: list[str] | None = None) -> int:
    """Build the site into the directory named on the command line; return 1 when a reference page has no sources."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-url", default="", help="prefix of the links in llms.txt, ending in /")
    args = parser.parse_args(argv)
    out: Path = args.out

    pdoc.render.configure(docformat="google", favicon=FAVICON, template_directory=THEME)
    tasks = catalogue()
    pages = _site.pages(ROOT, tasks, _site.source_commit(ROOT))
    _write(out / "tasks.json", json.dumps(tasks, indent=2) + "\n")
    for entry in tasks["tasks"]:
        _write(out / entry["schema"], json.dumps(senselab.describe(entry["name"]), indent=2) + "\n")
    for page in pages:
        _write(out / page.path, _render_page(page, pages))
        _write(out / page.markdown_path, page.markdown)
    _write(out / "llms.txt", _site.llms_txt(pages, tasks, args.base_url))
    _write(out / "llms-full.txt", _site.llms_full(pages))
    _pdoc((*API, *API_EXCLUDED), out / "api")
    _pdoc(DEV, out / "dev")
    _write(out / ".nojekyll", "")

    unavailable = [p for p in (out / "api").rglob("*.html") if UNAVAILABLE in p.read_text("utf-8")]
    for path in unavailable:
        print(f"{path.relative_to(out)}: a reference page has no sources", file=sys.stderr)
    return 1 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
