"""The testing harness's tests."""

from senselab_core.vendor import pydra_installed

collect_ignore = [] if pydra_installed() else ["contracts_test.py", "workers_test.py"]
"""The modules that start workers in a pydra process group, not collected where the pydra extra is not installed (the
core-only job)."""
