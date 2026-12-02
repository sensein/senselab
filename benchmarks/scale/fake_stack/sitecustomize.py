"""Makes every interpreter with this directory on PYTHONPATH read the fake stack: the ladder and its pool workers.

The stack is `fake.echo` with its host backend `fake` and its isolated backend `hold` (stack `bench`), run by
`lost_claim_worker` (this directory); every backend's env is this interpreter.
"""

import platform

from senselab_core.kernel.declare import REGISTRY, BackendParams, BackendSpec, Env
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.fake_backend import ECHO, FAKE  # noqa: F401 - declares the stack in REGISTRY
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records


class HoldParams(BackendParams):
    """Params of backend `hold`: a request's seconds, the device MiB a worker holds, where each worker marks its pid."""

    hold_s: float = 0.0
    held_mib: int = 0
    pid_dir: str = ""


HOLD = FAKE.model_copy(
    update={
        "name": "hold",
        "stack": "bench",
        "env": Env.isolated("bench"),
        "devices": ("cpu", "cuda"),
        "worker": "lost_claim_worker",
        "params": HoldParams,
    }
)
REGISTRY.add_backend(HOLD)


def _host(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    """Return this interpreter as the backend's env, under a fixed lock."""
    return EnvHandle(source_tree_python(), platform.python_version(), "3" * 64, "4" * 64, None)


use_packaged(Packaged(Catalogue(entries=()), _host, REGISTRY, mit_lock_records))
