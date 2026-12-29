"""Which names of code are of senselab, of a package its locks name, or of Python: `shipped`.

A name of code is a class (`<distribution>/<module>.<class>`) or a place (`<distribution>/<module>:<function>:<line>`)
of `senselab_worker.raised`. It is shipped when a file the distribution was released with is that module, and each part
of the class or the function is a word of that file or, for a package, of a file beside it or of a package in it.
"""

import base64
import builtins
import functools
import hashlib
import importlib
import re
import sys
import sysconfig
from collections.abc import Iterable, Iterator, Sequence
from importlib import metadata, resources, util
from pathlib import Path, PurePosixPath

from senselab_core.runtime.env_builds import prefix_of
from senselab_core.runtime.envs import lock_pins
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.raised import normalized, source_url

from senselab._api.facade import session

SENSELAB = {"senselab": "senselab", "senselab_core": "senselab-core", "senselab_worker": "senselab-worker"}
"""The distribution of each of senselab's packages."""
FAULTS = "senselab_core.runtime.execution"
"""The package that gives a fault without an exception its name (`senselab/<name>`)."""
UNNAMED = frozenset({"<module>", "<lambda>", "<genexpr>", "<listcomp>", "<dictcomp>", "<setcomp>"})
"""The names Python gives code that has none."""
_CODE = (".py", ".pyi", ".so", ".pyd")
_DATA = resources.files("senselab").joinpath("data")


@functools.cache
def _locks() -> tuple[str, ...]:
    return tuple(lock.read_text("utf-8") for lock in _DATA.joinpath("env_locks").iterdir())


@functools.cache
def packages() -> frozenset[str]:
    """Return the distributions whose code is named: senselab's, those it requires and those of its env locks."""
    pins = {name for lock in _locks() for name in lock_pins(lock)}
    required = [r for dist in SENSELAB.values() for r in metadata.requires(dist) or ()]
    names = {normalized(re.split(r"[^A-Za-z0-9_.-]", r, maxsplit=1)[0]) for r in required}
    return frozenset({"python", "senselab"} | pins | names)


def source_modules() -> list[str]:
    """Return the modules of senselab's packages by the files they are in here, sorted."""
    found = []
    for top in SENSELAB:
        for path in _root(top).rglob("*.py"):
            found.append(_module(PurePosixPath(path.relative_to(_root(top).parent).as_posix())))
    return sorted(found)


def _module(path: PurePosixPath) -> str:
    return ".".join(path.with_suffix("").parts).removesuffix(".__init__")


@functools.cache
def _listed() -> frozenset[str]:
    return frozenset(_DATA.joinpath("modules.txt").read_text("utf-8").split())


def _root(top: str) -> Path:
    spec = util.find_spec(top)
    assert spec is not None and spec.submodule_search_locations
    return Path(next(iter(spec.submodule_search_locations)))


@functools.cache
def shipped(name: str) -> str | None:
    """Return `name`, or its distribution alone where that is not installed here to compare it with, or None.

    None is for a name that is not shipped. Installed is in this interpreter or in an env senselab built.
    """
    distribution, _, code = name.partition("/")
    if distribution not in packages():
        return None
    module, _, place = code.partition(":")
    parts = module.split(".")
    if place:
        names, splits = [place.rpartition(":")[0]], [len(parts)]
    else:
        names, splits = [], list(range(len(parts) - 1, 0, -1))
    if distribution == "senselab" and not place and len(parts) == 1:
        return name if _names(_senselab(FAULTS), parts) else None
    for n in splits:
        of_module = ".".join(parts[:n])
        for files in _files(distribution, of_module):
            if _names(files, [*parts[n:], *names]):
                return name
        if distribution == "python" and of_module == "builtins" and hasattr(builtins, parts[-1]):
            return name
    return None if distribution in ("python", "senselab") or any(_sites_of(distribution)) else distribution


def _names(files: Iterable[bytes], names: Sequence[str]) -> bool:
    """Return whether one of `files` has each of `names` as a word."""
    words = [re.compile(rb"(?<!\w)" + re.escape(n.encode()) + rb"(?!\w)") for n in names if n not in UNNAMED]
    return any(all(word.search(text) for word in words) for text in files)


def _files(distribution: str, module: str) -> Iterator[Iterator[bytes]]:
    """Yield the files of `module`, its own first, for each place `distribution` is installed that has it."""
    if distribution == "senselab":
        if module in _listed():
            yield _senselab(module)
    elif distribution == "python":
        if module.partition(".")[0] in sys.stdlib_module_names:
            yield from _of_python(module)
            yield from _of_python(f"_{module}")  # the part in C, such as `_socket`
    else:
        for site in _sites_of(distribution):
            hashes = _released(site, distribution)
            if found := _of_module(module, hashes):
                yield (text for f in found if (text := _unchanged(Path(site) / f, hashes[f])) is not None)


def _of_python(module: str) -> Iterator[Iterator[bytes]]:
    folders = {Path(sysconfig.get_path(kind)) for kind in ("stdlib", "platstdlib")}
    for root in sorted({*folders, *(f / "lib-dynload" for f in folders)}):
        if found := _of_module(module, _beside(root, module)):
            yield ((root / f).read_bytes() for f in found)
    if module in sys.builtin_module_names:
        yield iter(["\n".join(dir(importlib.import_module(module))).encode()])


def _senselab(module: str) -> Iterator[bytes]:
    """Yield the files of `module` of senselab: those of its wheel, unchanged, or those of the checkout."""
    root = _root(module.partition(".")[0]).parent
    hashes = _released(str(root), SENSELAB[module.partition(".")[0]])
    listed = (f for f in _beside(root, module) if _module(PurePosixPath(f)) in _listed())
    for f in _of_module(module, hashes or listed):
        text = _unchanged(root / f, hashes[f]) if hashes else (root / f).read_bytes()
        if text is not None:
            yield text


def _beside(root: Path, module: str) -> list[str]:
    """Return the files under `root` that `module` can be: those of its folder and, for a package, those in it."""
    at = root.joinpath(*module.split("."))
    return [str(p.relative_to(root)) for folder in (at.parent, at) if folder.is_dir() for p in folder.iterdir()]


def _of_module(module: str, files: Iterable[str]) -> list[str]:
    """Return those of `files` that are `module`: its own file, then for a package those in it, and its packages'."""
    at = PurePosixPath(*module.split("."))
    code = [p for p in map(PurePosixPath, files) if p.suffix in _CODE]
    own = [p for p in code if p == at / "__init__.py" or (p.parent == at.parent and p.name.split(".")[0] == at.name)]
    if at / "__init__.py" not in own:
        return [str(p) for p in own]
    inner = [p for p in code if p.parent.parent == at and p.stem == "__init__"]
    return [str(p) for p in dict.fromkeys([*own, *(p for p in code if p.parent == at), *inner])]


def _unchanged(path: Path, digest: str) -> bytes | None:
    """Return the bytes of `path` when they are of the sha256 `digest` its distribution was released with."""
    try:
        text = path.read_bytes()
    except OSError:
        return None
    return text if base64.urlsafe_b64encode(hashlib.sha256(text).digest()).rstrip(b"=").decode() == digest else None


@functools.cache
def _released(site: str, distribution: str) -> dict[str, str]:
    """Return the sha256 of each code file `distribution` released into `site`, by its path.

    An index released it, or the URL that an env lock names.
    """
    found = {}
    for dist in metadata.distributions(name=distribution, path=[site]):
        url = source_url(dist)
        if url is None or any(url in lock for lock in _locks()):
            for f in dist.files or ():
                if f.suffix in _CODE and f.hash is not None:
                    found[f.as_posix()] = f.hash.value
    return found


def _sites_of(distribution: str) -> Iterator[str]:
    """Yield a folder of packages for each version of `distribution` released there, this interpreter's first."""
    versions = set[str]()
    for site in [*filter(None, sys.path), *_env_sites()]:
        for dist in metadata.distributions(name=distribution, path=[site]):
            if dist.version not in versions and _released(site, distribution):
                versions.add(dist.version)
                yield site


def _env_sites() -> Iterator[str]:
    profile = session().execution or ExecutionProfile.load("laptop")
    for kind in profile.env_roots:
        root = profile.env_root(kind)
        for built in sorted(root.iterdir()) if root.is_dir() else ():
            yield from (str(site) for site in prefix_of(built).glob("lib/python*/site-packages"))
