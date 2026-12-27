"""Empty modules in the place of packages that a worker's env leaves out; the standard library only."""

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any


def stand_in(name: str, **names: Any) -> None:  # noqa: ANN401 - whatever the importer takes from the module
    """Let `import name` give an empty module that holds `names`, unless one of that name is loaded already."""
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, None)
    module.__dict__.update(names)
    sys.modules.setdefault(name, module)
