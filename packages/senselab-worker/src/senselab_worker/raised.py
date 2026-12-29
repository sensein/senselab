"""The class of an exception and the code that raised it, by the names of installed code alone.

A name is `<distribution>/<module>...`: `python` for the standard library, `senselab` for the packages of senselab, else
the distribution a module was installed with. Code and classes of no distribution, such as a user's script or a class
made while the code runs, are `OWN`, without their name. No message, path or value of an exception is read.
"""

import builtins
import functools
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


@functools.cache
def _distributions() -> dict[str, str]:
    """Return the distribution each top-level module was installed with, its name normalized."""
    return {top: re.sub(r"[-_.]+", "-", names[0]).lower() for top, names in metadata.packages_distributions().items()}


@functools.cache
def _within(file: str, *kinds: str) -> bool:
    """Return whether `file` is in one of this interpreter's folders `kinds` (`sysconfig`)."""
    path = Path(file).resolve()
    return any(path.is_relative_to(Path(sysconfig.get_path(kind)).resolve()) for kind in kinds)


@functools.cache
def _distribution(module: str, file: str | None) -> str | None:
    """Return the distribution of `module`, whose code is in `file` (None for a built-in one); None for no known one."""
    top = module.partition(".")[0]
    if top in SENSELAB:
        return "senselab"
    if file is None:
        return "python" if top in sys.builtin_module_names else None
    if _within(file, "purelib", "platlib"):
        return _distributions().get(top)
    return "python" if top in sys.stdlib_module_names and _within(file, "stdlib", "platstdlib") else None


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
