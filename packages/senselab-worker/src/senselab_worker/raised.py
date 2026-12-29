"""The class of an exception and the code that raised it, by the names of installed code alone.

A name is `<distribution>/<module>...`: `python` for the standard library, `senselab` for the packages of senselab, else
the distribution that was released with the file of the module. Code and classes of no distribution, such as a user's
script or a class made while the code runs, are `OWN`, without their name. No message, path or value of an exception is
read.
"""

import builtins
import functools
import json
import os
import re
import sys
import sysconfig
from importlib import metadata
from pathlib import Path
from typing import Any

OWN = "own"
"""Stands for code or a class of no installed distribution."""
PLACES = 4
"""How many places of a traceback are named, the innermost first."""
SENSELAB = frozenset({"senselab", "senselab_core", "senselab_worker"})
"""The modules that are senselab's own."""


def normalized(name: str) -> str:
    """Return the distribution name `name` as package indexes compare it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def source_url(distribution: metadata.Distribution) -> str | None:
    """Return the URL `distribution` was installed from, `file:` for a folder; None when an index gave it."""
    stated = distribution.read_text("direct_url.json")
    return None if stated is None else str(json.loads(stated)["url"])


_packages = functools.cache(metadata.packages_distributions)


@functools.cache
def _files(top: str) -> dict[str, str]:
    """Return each file of the distributions with the top-level module `top`, by its distribution; no local build's."""
    found = [metadata.distribution(name) for name in dict.fromkeys(_packages().get(top, ()))]
    given = [dist for dist in found if not (source_url(dist) or "").startswith("file:")]
    named = [(dist, normalized(dist.metadata["Name"])) for dist in given]
    return {os.path.abspath(str(dist.locate_file(f))): name for dist, name in named for f in dist.files or ()}


@functools.cache
def _of_python(file: str) -> bool:
    """Return whether `file` is in the standard library of this interpreter, and not in a folder of packages there."""
    path = Path(file).resolve()
    roots = {Path(sysconfig.get_path(kind)).resolve() for kind in ("stdlib", "platstdlib")}
    return any(path.is_relative_to(r) and "site-packages" not in path.relative_to(r).parts for r in roots)


@functools.cache
def _distribution(module: str, file: str | None) -> str | None:
    """Return the distribution of `module`, whose code is in `file` (None for a built-in one); None for no known one.

    A module under one of senselab's packages is `senselab`: that senselab ships it is for the reader to check.
    """
    top = module.partition(".")[0]
    if top in SENSELAB:
        return "senselab"
    if file is None:
        return "python" if top in sys.builtin_module_names else None
    if top in sys.stdlib_module_names:
        return "python" if _of_python(file) else None
    return _files(top).get(os.path.abspath(file))


def _class_name(kind: type[BaseException]) -> str:
    """Return the name of class `kind`, `OWN` unless its module defines it under that name."""
    module = builtins if kind.__module__ == "builtins" else sys.modules.get(kind.__module__)
    found: Any = module
    for part in kind.__qualname__.split("."):
        found = getattr(found, part, None)
    named = None if found is not kind else _distribution(kind.__module__, getattr(module, "__file__", None))
    return OWN if named is None else f"{named}/{kind.__module__}.{kind.__qualname__}"


def raised(exc: BaseException) -> dict[str, Any]:
    """Return `error`, the class of `exc`, and `at`, up to `PLACES` places its traceback ends in, innermost first.

    A place is `<distribution>/<module>:<function>:<line>`; neighboring places of code without a distribution are one
    `OWN`. An exception that carries what another raised (`carried_raised`) gives that.
    """
    carried = getattr(exc, "carried_raised", None)
    if isinstance(carried, dict):
        return carried
    places: list[str] = []
    trace = exc.__traceback__
    while trace is not None:
        code, module = trace.tb_frame.f_code, trace.tb_frame.f_globals.get("__name__")
        named = _distribution(module, code.co_filename) if isinstance(module, str) else None
        place = OWN if named is None else f"{named}/{module}:{code.co_name}:{trace.tb_lineno}"
        if place != OWN or places[-1:] != [OWN]:
            places.append(place)
        trace = trace.tb_next
    return {"error": _class_name(type(exc)), "at": places[: -PLACES - 1 : -1]}
