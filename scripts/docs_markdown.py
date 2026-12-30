"""Python-Markdown extension of the docs site: tables that a phone can show, license answers, and lists after text.

Loaded by name, as `docs_markdown`, from `docs_style/zensical.toml`.
"""

from __future__ import annotations

import re
from xml.etree.ElementTree import Element, SubElement

from markdown import Extension, Markdown
from markdown.preprocessors import Preprocessor
from markdown.treeprocessors import Treeprocessor

AFTER_FENCES = 24
"""The place among the preprocessors after fenced code (25) and before raw HTML (20)."""
AFTER_INLINE = 15
"""The place among the treeprocessors after inline markup (20), so that a header has its final text."""

_ITEM = re.compile(r" {0,3}[-*+] ")
_ANSWERS = re.compile(r"(?:yes|no|unknown)(?:, (?:yes|no|unknown))*")
_ANSWERED = ("commercial use", "runs by default")
_REFUSED = ("refused until you allow it", "no: ")
"""How a cell starts that says why a model does not run."""


class _ListsAfterText(Preprocessor):
    """Put an empty line before a list that follows a line of text, which Python-Markdown needs to see a list."""

    def run(self, lines: list[str]) -> list[str]:
        out: list[str] = []
        for line in lines:
            if _ITEM.match(line) and out and out[-1].strip() and not _ITEM.match(out[-1]) and out[-1][0] != " ":
                out.append("")
            out.append(line)
        return out


def _text(element: Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _mark(cell: Element) -> None:
    """Put each answer of `cell` in a span that says which it is."""
    said = _text(cell)
    if len(cell) == 0 and said.startswith(_REFUSED):
        kinds = {said: "no"}
    elif len(cell) == 0 and _ANSWERS.fullmatch(said):
        kinds = {answer: answer for answer in said.split(", ")}
    else:
        return
    cell.text = None
    for answer, kind in kinds.items():
        if len(cell):
            cell[-1].tail = " "
        SubElement(cell, "span", {"class": f"answer answer-{kind}"}).text = answer


class _Tables(Treeprocessor):
    """Give each cell the name of its column, and the license answers a mark."""

    def run(self, root: Element) -> None:
        for table in root.iter("table"):
            names = [_text(cell) for cell in table.iter("th")]
            table.set("role", "table")
            if len(names) > 2:  # noqa: PLR2004 - two columns fit a phone as they are
                table.set("data-cards", "")
            for row in table.iter("tr"):
                row.set("role", "row")
                for name, cell in zip(names, row.findall("td"), strict=False):
                    cell.set("role", "cell")
                    cell.set("data-label", name)
                    if any(answered in name.lower() for answered in _ANSWERED):
                        _mark(cell)


class DocsExtension(Extension):
    """The extension `makeExtension` returns."""

    def extendMarkdown(self, md: Markdown) -> None:  # noqa: N802 - Python-Markdown's name
        """Register the preprocessor and the treeprocessor."""
        md.preprocessors.register(_ListsAfterText(md), "lists_after_text", AFTER_FENCES)
        md.treeprocessors.register(_Tables(md), "docs_tables", AFTER_INLINE)


def makeExtension(**settings: object) -> DocsExtension:  # noqa: N802 - Python-Markdown's name
    """Return the extension; Python-Markdown calls this."""
    return DocsExtension(**settings)
