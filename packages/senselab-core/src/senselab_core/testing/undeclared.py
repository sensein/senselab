"""Tasks taken out of the registry, as where the module that declares them is not imported or a release renamed them."""

import contextlib
from collections.abc import Iterator

from senselab_core.runtime.call import packaged


@contextlib.contextmanager
def without_tasks(*names: str, renamed: str | None = None) -> Iterator[None]:
    """Within it no task of `names` is declared, and task `renamed` replaced each when it is given."""
    registry = packaged().registry
    before = tasks, backends, retired, modules = registry.snapshot()
    left = {name: spec for name, spec in tasks.items() if name not in names}
    replaced = {} if renamed is None else dict.fromkeys(names, renamed)
    registry.restore((left, {n: b for n, b in backends.items() if n in left}, {**retired, **replaced}, modules))
    try:
        yield
    finally:
        registry.restore(before)
