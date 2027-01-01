"""Build the 2.x docs site into a directory: the guide and task pages, the machine-readable files and the references.

Writes, under ``OUT``: each page of ``senselab.reference._site.pages`` as HTML with its markdown beside it,
``tasks.json`` and ``tasks/<task>.json`` (``senselab.describe``), ``llms.txt`` and ``llms-full.txt``, the API
reference of the public ``senselab`` package under ``api/`` and the developer reference of ``senselab_core`` and
``senselab_worker`` under ``dev/``. Zensical makes the site, with the look in ``docs_style/``; pdoc reads the
references from the code. Needs the ``docs`` dependency group.

Usage::

    uv run python scripts/build_docs.py OUT [--base-url URL]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

import docs_check
import pdoc.doc
import pdoc.extract
import pdoc.render
from senselab.reference import _site
from senselab.reference._catalog import MODALITIES, catalogue
from senselab.reference._render import UNAVAILABLE

import senselab

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs_style"
REPOSITORY = "https://github.com/sensein/senselab"
GUIDES = "senselab.reference"
"""The package whose modules are pages of text, named in the menu by what they are about."""
UNSEARCHED = {"search": {"exclude": True}}
"""The front matter that keeps a page out of the search."""
PRIVATE = sorted(p.stem for p in (ROOT / "packages/senselab/src/senselab/reference").glob("_[!_]*.py"))
API = (
    *("senselab", "senselab.pipelines", GUIDES),
    *(f"!senselab.{m}" for m in MODALITIES),
    *(f"!{GUIDES}.{m}" for m in PRIVATE),
)
"""The public package, without the task namespaces, documented by the task pages, and the page generators."""
DEV = ("senselab_core", "senselab_worker")
MERMAID_AT = "https://cdn.jsdelivr.net/npm/mermaid@12.4.1"
MERMAID = {
    "mermaid.min.js": ("dist/mermaid.min.js", "9b5293fd4b93ee841010d1089147c585d2a29a7f9605070d2a0d8d3c32f90820"),
    "mermaid.LICENSE.txt": ("LICENSE", "ec9fb67dcb25eccc416ed56e1aab819222c805a2a4bfe4cb19e7556bf2ffde80"),
}
"""The files the site serves itself, so that a page loads nothing from another host: path at `MERMAID_AT` and sha256."""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _front(text: str, meta: Mapping[str, object]) -> str:
    """Return `text` under the front matter `meta`."""
    return "---\n" + "".join(f"{key}: {json.dumps(value)}\n" for key, value in meta.items()) + f"---\n\n{text}"


def _source_url(commit: str, doc: pdoc.doc.Doc[object]) -> str:
    """Return where the source of `doc` is on GitHub, or nothing when it is not a file of this repository."""
    if doc.source_file is None or doc.source_lines is None or not doc.source_file.is_relative_to(ROOT):
        return ""
    first, last = doc.source_lines
    return f"{REPOSITORY}/blob/{commit}/{doc.source_file.relative_to(ROOT).as_posix()}#L{first}-L{last}"


def _module_path(module: str) -> str:
    return f"{module.replace('.', '/')}.html"


def _title(module: str) -> str:
    """Return the title of a module's page: for a page of text what it is about, else the module's name."""
    if module.startswith(f"{GUIDES}."):
        return module.rsplit(".", 1)[-1].replace("_", " ").capitalize()
    return f"`{module}`"


_ANCHOR = re.compile(r'^<h[23] id="(\S+)" markdown="1">', re.MULTILINE)
_LINK = re.compile(r'<a href="(?P<page>[^"#]*)#(?P<name>[^"]+)">(?P<text>.*?)</a>')


def _reference(modules: tuple[str, ...], out: Path) -> list[str]:
    """Write a markdown page for each module of `modules` and return the modules' names.

    A link to an object that no page shows, such as a private base class, is written as its text. The search finds the pages of text and
    not those of code, whose field names would come before the task pages.
    """
    held = {name: pdoc.doc.Module.from_name(name) for name in pdoc.extract.walk_specs(modules)}
    texts = {_module_path(name): pdoc.render.html_module(module, held).strip() for name, module in held.items()}
    shown = {path: set(_ANCHOR.findall(text)) for path, text in texts.items()}
    for name in held:
        path = _module_path(name)

        def linked(found: re.Match[str], page: str = path) -> str:
            target = (
                posixpath.normpath(posixpath.join(posixpath.dirname(page), found["page"])) if found["page"] else page
            )
            return found[0] if found["name"] in shown.get(target, ()) else found["text"]

        text = f"# {_title(name)}\n\n{_LINK.sub(linked, texts[path])}\n"
        _write(
            out / f"{path.removesuffix('.html')}.md", _front(text, {} if name.startswith(f"{GUIDES}.") else UNSEARCHED)
        )
    return list(held)


def _menu_of_modules(modules: list[str]) -> _site.Nav:
    """Return the menu entries of the API reference: the package, its text pages, then its other modules."""
    entries = [(_title(m).strip("`").removeprefix("senselab."), f"api/{_module_path(m)}") for m in modules]
    texts = [e for e, m in zip(entries, modules, strict=True) if m.startswith(f"{GUIDES}.")]
    code = [e for e, m in zip(entries, modules, strict=True) if not m.startswith(f"{GUIDES}.")]
    return [*texts, ("Python modules", code)]


def _toml(value: object) -> str:
    """Return a menu, or a string, as a TOML value."""
    if isinstance(value, list):
        return "[" + ", ".join(f"{{{_toml(title)} = {_toml(under)}}}" for title, under in value) + "]"
    text = str(value)
    return json.dumps(f"{text.removesuffix('.html')}.md" if text.endswith(".html") else text, ensure_ascii=False)


def _diagram_code(assets: Path) -> None:
    """Write Mermaid, which draws the diagrams in the browser, and its license into `assets`.

    Raises:
        ValueError: a download is not the file pinned in `MERMAID`.
    """
    for name, (path, digest) in MERMAID.items():
        with urllib.request.urlopen(f"{MERMAID_AT}/{path}", timeout=120) as answer:  # noqa: S310 - a fixed https address
            content = answer.read()
        if (found := hashlib.sha256(content).hexdigest()) != digest:
            raise ValueError(f"{MERMAID_AT}/{path} has sha256 {found}, not {digest}")
        (assets / name).write_bytes(content)


def _dev_index(modules: list[str]) -> str:
    listed = "\n".join(f"- [`{m}`]({_module_path(m)})" for m in modules)
    return (
        "# Developer reference\n\nThe modules of `senselab_core` and `senselab_worker`, for work on senselab itself. "
        f"To use senselab, read the [API reference](../api/senselab.html).\n\n{listed}\n"
    )


def _sources(docs: Path, pages: list[_site.Page], commit: str) -> _site.Nav:
    """Write the markdown of every page under `docs` and return the menu of the reference."""
    for page in pages:
        meta = {"description": page.summary, "markdown": page.markdown_path.rsplit("/", 1)[-1]}
        hidden = {"hide": ["navigation", "toc", "path"]} if page.path == "index.html" else {}
        drawn = {"diagrams": True} if "\n```mermaid\n" in page.markdown else {}
        _write(docs / page.markdown_path, _front(page.markdown, meta | hidden | drawn))
    pdoc.render.configure(docformat="google", search=False, show_source=False, template_directory=STYLE / "reference")
    pdoc.render.env.globals["source_url"] = lambda doc: _source_url(commit, doc)
    api = _reference(API, docs / "api")
    dev = _reference(DEV, docs / "dev")
    _write(docs / "dev/index.md", _front(_dev_index(dev), UNSEARCHED))
    shutil.copytree(STYLE / "assets", docs / "assets")
    _diagram_code(docs / "assets")
    return [*_menu_of_modules(api), ("Developer reference", "dev/index.html")]


def _zensical(work: Path, base_url: str, menu: _site.Nav) -> None:
    """Build the site of `work/docs` into `work/site`."""
    shutil.copytree(STYLE / "theme", work / "theme")
    style = (STYLE / "zensical.toml").read_text("utf-8")
    added = f"[project]\nnav = {_toml(menu)}\n" + (f"site_url = {_toml(base_url)}\n" if base_url else "")
    _write(work / "zensical.toml", style.replace("[project]\n", added, 1))
    path = os.pathsep.join(filter(None, (str(ROOT / "scripts"), os.environ.get("PYTHONPATH"))))
    subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--clean", "--strict", "-f", str(work / "zensical.toml")],
        env={**os.environ, "PYTHONPATH": path},
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Build the site into the directory named on the command line; return 1 when a page is wrong.

    A page is wrong when it is a reference page with no sources, has a link that leads nowhere, or loads something
    from another host.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-url", default="", help="where the site is served, ending in /")
    args = parser.parse_args(argv)
    out: Path = args.out

    tasks = catalogue()
    pages = _site.pages(ROOT, tasks)
    with tempfile.TemporaryDirectory() as held:
        work = Path(held).resolve()
        reference = _sources(work / "docs", pages, _site.git(ROOT, "rev-parse", "HEAD"))
        _zensical(work, args.base_url, [*_site.navigation(pages, tasks), ("Reference", reference)])
        shutil.copytree(work / "site", out, dirs_exist_ok=True)
    _write(out / "tasks.json", json.dumps(tasks, indent=2) + "\n")
    for entry in tasks["tasks"]:
        _write(out / entry["schema"], json.dumps(senselab.describe(entry["name"]), indent=2) + "\n")
    for page in pages:
        _write(out / page.markdown_path, page.markdown)
    _write(out / "llms.txt", _site.llms_txt(pages, tasks, args.base_url))
    _write(out / "llms-full.txt", _site.llms_full(pages))
    _write(out / "api/index.html", '<!doctype html><meta http-equiv="refresh" content="0; url=senselab.html">\n')
    _write(out / ".nojekyll", "")

    wrong = [
        f"{path.relative_to(out)}: a reference page has no sources"
        for path in (out / "api").rglob("*.html")
        if UNAVAILABLE in path.read_text("utf-8")
    ]
    wrong += docs_check.problems(out, urlsplit(args.base_url).path or "/")
    print("\n".join(wrong), file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
