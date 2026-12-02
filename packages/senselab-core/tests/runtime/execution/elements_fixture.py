"""The tasks of the element tests, on the host backend `backends.elements_backend_fixture`, and their registry.

`SPLIT` gives a list of recordings and `CUT` a list of its input recording; `HEAR` reads one, and `HEAR_BUCKETED` too
on a backend whose job's length picks its formation; `GATE` gives a `bool`. `packaged_here()` makes the runtime read
this registry and open every env as this interpreter, MIT-locked.
"""

import contextlib
import platform
from collections.abc import Iterator, Mapping

from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python


def _spec(name: str, inputs: Mapping[str, str], outputs: Mapping[str, str]) -> TaskSpec:
    return TaskSpec(
        name=f"elements_test.{name}", version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams
    )


SPLIT = _spec("split", {"spans": "json"}, {"segments": "list[Audio]"})
HEAR = _spec("hear", {"audio": "Audio"}, {"value": "json"})
GATE = _spec("gate", {"answer": "json"}, {"ok": "bool"})
CUT = _spec("cut", {"recording": "Audio"}, {"segments": "list[Audio]"})
HEAR_BUCKETED = _spec("hear_bucketed", {"clip": "Audio"}, {"value": "json"})
REGISTRY = Registry()
for _task in (SPLIT, HEAR, GATE, CUT, HEAR_BUCKETED):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(
        BackendSpec(
            task=_task.name,
            name=_task.name.split(".")[1],
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=_task is not HEAR_BUCKETED,
            output_affecting=("batch_formation",) if _task is HEAR_BUCKETED else (),
            worker="backends.elements_backend_fixture",
            load_stub={},
        )
    )


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


@contextlib.contextmanager
def packaged_here() -> Iterator[None]:
    """Read `REGISTRY` and open every env as this interpreter, MIT-locked, while the context is open."""
    verified = {"date": "2026-11-02", "how": "pep639"}
    records = {"pkg": license_record("MIT", source="lock", verified=verified, gated=False)}
    catalogue = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    previous = use_packaged(Packaged(catalogue, _this_interpreter, REGISTRY, lambda _: records))
    try:
        yield
    finally:
        use_packaged(previous)
