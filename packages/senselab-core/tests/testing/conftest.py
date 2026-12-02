"""The testing harness's tests."""

import importlib.util

collect_ignore = [] if importlib.util.find_spec("pydra") is not None else ["contracts_test.py", "workers_test.py"]
"""The modules that start workers in a pydra process group, not collected where pydra is not installed (the
core-only job)."""
