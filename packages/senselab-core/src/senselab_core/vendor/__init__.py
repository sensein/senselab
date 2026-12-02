"""Third-party code vendored into senselab-core: `senselab_core.vendor.pydra`, written by ``scripts/vendor_pydra.py``.

The copy is imported only by that name, so a user's own ``pydra`` is never touched.
"""

import functools
import json
from importlib import metadata, resources

from packaging.requirements import Requirement


@functools.cache
def pydra_installed() -> bool:
    """Whether the ``pydra`` extra is installed: each dependency the copy's ``SOURCE.json`` names, at its version."""
    record = json.loads((resources.files(__name__) / "pydra" / "SOURCE.json").read_text())
    for spec in record["dependencies"]:
        requirement = Requirement(spec)
        try:
            version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            return False
        if not requirement.specifier.contains(version, prereleases=True):
            return False
    return True
