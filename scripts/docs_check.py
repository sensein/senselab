"""Check a built docs site: every link inside it leads somewhere, and no page loads anything from another host.

Usage::

    uv run python scripts/docs_check.py SITE [--base-path /senselab/2x/]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

LOADED_LINKS = frozenset(
    {"stylesheet", "icon", "preload", "modulepreload", "prefetch", "preconnect", "dns-prefetch", "manifest"}
)
"""The `rel` values of a `link` element that make a browser contact its address."""
LOADING = {
    "script": ("src",),
    "img": ("src", "srcset"),
    "source": ("src", "srcset"),
    "video": ("src", "poster"),
    "audio": ("src",),
    "track": ("src",),
    "iframe": ("src",),
    "embed": ("src",),
    "object": ("data",),
    "use": ("href", "xlink:href"),
    "image": ("href", "xlink:href"),
}
"""The attributes of each element that name something a browser loads with the page."""

_CSS_LOAD = re.compile(r"""(?:url\(\s*|@import\s+)["']?((?:https?:)?//[^"')\s]+)""")


@dataclass
class _Page(HTMLParser):
    """The ids, links and loaded addresses of one HTML page."""

    ids: set[str] = field(default_factory=set)
    links: list[str] = field(default_factory=list)
    loads: list[str] = field(default_factory=list)
    _style: bool = False

    def __post_init__(self) -> None:
        super().__init__(convert_charrefs=True)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        given = {name: value or "" for name, value in attrs}
        self._style = tag == "style"
        self.ids |= {given[name] for name in ("id", "name") if given.get(name)}
        self.loads += _CSS_LOAD.findall(given.get("style", ""))
        if tag == "link":
            self.links.append(given.get("href", ""))
            if LOADED_LINKS & set(given.get("rel", "").split()):
                self.loads.append(given.get("href", ""))
        elif tag in ("a", "area") and "href" in given:
            self.links.append(given["href"])
        for name in LOADING.get(tag, ()):
            if name in given:
                named = given[name].split(",") if name == "srcset" else [given[name]]
                self.loads += [address.split()[0] for address in named if address.strip()]

    def handle_endtag(self, tag: str) -> None:
        self._style = self._style and tag != "style"

    def handle_data(self, data: str) -> None:
        if self._style:
            self.loads += _CSS_LOAD.findall(data)


def _read(path: Path) -> _Page:
    page = _Page()
    page.feed(path.read_text("utf-8"))
    page.close()
    return page


def _target(site: Path, page: Path, link: str, base_path: str) -> Path | None:
    """Return the file `link` on `page` names, or None when it leaves the site."""
    parts = urlsplit(link)
    if parts.scheme or parts.netloc:
        return None
    path = unquote(parts.path)
    if not path:
        return page
    if path.startswith("/"):
        inside = path.startswith(base_path)
        found = site / path.removeprefix(base_path) if inside else site / "outside-the-site" / path.lstrip("/")
    else:
        found = page.parent / path
    found = found.resolve()
    return found / "index.html" if path.endswith("/") or found.is_dir() else found


def broken_links(site: Path, base_path: str = "/") -> list[str]:
    """Return each link or loaded file of the pages under `site` that names no file, or no id, of the site.

    `base_path` is where the site is served from; a link that starts with it is read from the site's root.
    """
    site = site.resolve()
    pages = {path: _read(path) for path in sorted(site.rglob("*.html"))}
    found = []
    for path, page in pages.items():
        for link in dict.fromkeys([*page.links, *page.loads]):
            target = _target(site, path, link, base_path)
            if target is None:
                continue
            name = unquote(urlsplit(link).fragment)
            if not target.is_relative_to(site) or not target.is_file():
                found.append(f"{path.relative_to(site)}: {link} names no file of the site")
            elif name and target in pages and name not in pages[target].ids:
                found.append(f"{path.relative_to(site)}: {link} names no place on its page")
    return found


def _outside(addresses: list[str]) -> Iterator[str]:
    for address in addresses:
        parts = urlsplit(address)
        if parts.netloc or parts.scheme in ("http", "https"):
            yield address


def outside_loads(site: Path) -> list[str]:
    """Return each address on another host that a page or style sheet under `site` makes a browser load."""
    held = [(path, _read(path).loads) for path in sorted(site.rglob("*.html"))]
    held += [(path, _CSS_LOAD.findall(path.read_text("utf-8"))) for path in sorted(site.rglob("*.css"))]
    return [
        f"{path.relative_to(site)}: loads {address}"
        for path, loads in held
        for address in dict.fromkeys(_outside(loads))
    ]


def problems(site: Path, base_path: str = "/") -> list[str]:
    """Return what `broken_links` and `outside_loads` find."""
    return [*broken_links(site, base_path), *outside_loads(site)]


def main(argv: list[str] | None = None) -> int:
    """Print each problem of the site named on the command line; return 1 when there is one."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("site", type=Path)
    parser.add_argument("--base-path", default="/", help="the path the site is served from, ending in /")
    args = parser.parse_args(argv)
    found = problems(args.site, args.base_path)
    print("\n".join(found), file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
