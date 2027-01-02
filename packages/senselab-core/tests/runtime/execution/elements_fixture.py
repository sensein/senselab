"""The tasks of the element tests, on the host backend `backends.elements_backend_fixture`, and their registry.

`SPLIT` gives a list of recordings, `COUNTED` that and its length, and `CUT` a list of its input recording; `HEAR` reads
one recording, and `HEAR_ALONE` too on a backend that takes one item a request and whose env is locked under
`OTHER_LICENSE`; `FRAGILE` fails the recording of letter `a` and reads any other; `GATE` gives a `bool` and `PARTS` a
list of answers for it. `TITLE`, `TAG`, `BOTH`, `JOIN` and `LISTED` combine what they read into a string; `NESTED` takes
a list of lists and `FLAGS` names each of its flags, accepting an absent one. `FILMED` reads a video and a value about
it, and gives as `BOTH` does. `MAYBE` gives a value or an absence, `SOME` a list holding an absence; `HEAR_ON` reads a
recording that is on the clock of another; `QUIET` gives one segment of the same samples for every recording, on its
clock; `ECHO` gives its recording back and `FIRST` the first of its list, which `FIRST_ADMITTED` does while it accepts
absent members; `KEPT` accepts an absent input, `ADMITTED` absent members of its list and `ADMITTED_LISTS` those of a
list of lists, `DROPPED` drops the absent members of its list and `FILLED` fills one. `STEP` is a loop round: the next
value and whether it is the last. `NOTED` reads a value and `HEARD` a recording, each with a `note` that may be left
out. `THRESHOLDED` reads the fitted value `threshold`.
`packaged_here()` makes the runtime read this registry and open and read every env as this interpreter, MIT-locked.
"""

import contextlib
import platform
from collections.abc import Iterator, Mapping, Sequence

from senselab_core.kernel.absent import AbsentMode
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, InputsAgree, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.license import License
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python


class FillParams(TaskParams):
    """The params of `FILLED`: the value an absent `filled` is filled with."""

    fill_filled: str = ""


def _spec(
    name: str,
    inputs: Mapping[str, str],
    outputs: Mapping[str, str],
    absent: Mapping[str, AbsentMode] | None = None,
    optional: tuple[str, ...] = (),
) -> TaskSpec:
    return TaskSpec(
        name=f"elements_test.{name}",
        version="1",
        kind="transform",
        inputs=inputs,
        outputs=outputs,
        params=FillParams if "fill" in (absent or {}).values() else TaskParams,
        absent=absent or {},
        optional=optional,
    )


SPLIT = _spec("split", {"spans": "json"}, {"segments": "list[Audio]"})
HEAR = _spec("hear", {"audio": "Audio"}, {"value": "json"})
COUNTED = _spec("counted", {"counted": "json"}, {"segments": "list[Audio]", "value": "json"})
COUNTED_BESIDE = _spec("counted_beside", dict(COUNTED.inputs) | {"beside": "json"}, COUNTED.outputs)
PARTS = _spec("parts", {"parts": "json"}, {"answers": "list[json]"})
GATE = _spec("gate", {"answer": "json"}, {"ok": "bool"})
CUT = _spec("cut", {"recording": "Audio"}, {"segments": "list[Audio]"})
HEAR_ALONE = _spec("hear_alone", {"clip": "Audio"}, {"value": "json"})
FRAGILE = _spec("fragile", {"fragile": "Audio"}, {"value": "json"})
TITLE = _spec("title", {"title": "json"}, {"value": "json"})
TAG = _spec("tag", {"segment": "Audio", "label": "json"}, {"value": "json"})
BOTH = _spec("both", {"left": "json", "right": "json"}, {"value": "json"})
JOIN = _spec("join", {"values": "list[json]"}, {"value": "json"})
LISTED = _spec("listed", {"values": "list[json]", "label": "json"}, {"value": "json"})
NESTED = _spec("nested", {"lists": "list[list[json]]"}, {"value": "json"})
FLAGS = _spec("flags", {"flags": "list[bool]"}, {"value": "json"}, {"flags": "accept"})
FILMED = _spec("filmed", {"film": "Video", "about": "json"}, {"value": "json"})
MAYBE = _spec("maybe", {"maybe": "json"}, {"value": "json"})
SOME = _spec("some", {"some": "json"}, {"values": "list[json]"})
ADMITTED = _spec("admitted", {"admitted": "list[json]"}, {"value": "json"}, {"admitted": "accept"})
ADMITTED_LISTS = _spec("admitted_lists", {"admitted": "list[list[json]]"}, {"value": "json"}, {"admitted": "accept"})
ECHO = _spec("echo", {"echo": "Audio"}, {"audio": "Audio"})
QUIET = _spec("quiet", {"quiet": "Audio"}, {"segments": "list[Audio]"})
FIRST = _spec("first", {"first": "list[Audio]"}, {"audio": "Audio"})
FIRST_ADMITTED = _spec("first_admitted", {"first": "list[Audio]"}, {"audio": "Audio"}, {"first": "accept"})
KEPT = _spec("kept", {"kept": "json"}, {"value": "json"}, {"kept": "accept"})
DROPPED = _spec("dropped", {"items": "list[json]"}, {"value": "json"}, {"items": "drop"})
FILLED = _spec("filled", {"filled": "json"}, {"value": "json"}, {"filled": "fill"})
STEP = _spec("step", {"step": "json"}, {"value": "json", "done": "bool"})
NOTED = _spec("noted", {"noted": "json", "note": "json"}, {"value": "json"}, optional=("note",))
HEARD = _spec("heard", {"heard": "Audio", "note": "json"}, {"value": "json"}, optional=("note",))
_FITTED = {"profile_slices": ("dataset.fitted.threshold",)}
HEAR_ON = TaskSpec.model_validate(
    {
        **dict(_spec("hear_on", {"audio": "Audio", "on": "Audio"}, {"value": "json"})),
        "constraints": (InputsAgree(ports=("audio", "on"), property="clock_id"),),
    }
)
THRESHOLDED = TaskSpec.model_validate({**dict(_spec("thresholded", {"level": "json"}, {"value": "json"})), **_FITTED})
OTHER_LICENSE = "Apache-2.0"
REGISTRY = Registry()
TASKS = (SPLIT, HEAR, GATE, CUT, HEAR_ALONE, FRAGILE, TITLE, TAG, BOTH, JOIN, LISTED, NESTED, FLAGS)
for _task in (
    *TASKS,
    ADMITTED,
    ADMITTED_LISTS,
    COUNTED,
    COUNTED_BESIDE,
    ECHO,
    FIRST,
    QUIET,
    HEAR_ON,
    FIRST_ADMITTED,
    MAYBE,
    FILMED,
    PARTS,
    SOME,
    KEPT,
    DROPPED,
    FILLED,
    STEP,
    NOTED,
    HEARD,
    THRESHOLDED,
):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(
        BackendSpec(
            task=_task.name,
            name=_task.name.split(".")[1],
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=_task is not HEAR_ALONE,
            output_affecting=("batch_formation",) if _task is HEAR_ALONE else (),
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
def packaged_here(registry: Registry = REGISTRY) -> Iterator[None]:
    """Read `registry` and open every env as this interpreter, locked as the module says, while the context is open."""
    verified = {"date": "2026-11-02", "how": "pep639"}
    records = {
        spdx: {"pkg": license_record(spdx, source="lock", verified=verified, gated=False)}
        for spdx in ("MIT", OTHER_LICENSE)
    }

    def lock_records(backend: BackendSpec) -> Mapping[str, License | None]:
        return records[OTHER_LICENSE if backend.task == HEAR_ALONE.name else "MIT"]

    catalogue = Catalogue.load("format: catalogue@3.0\nentries: []\n")
    previous = use_packaged(Packaged(catalogue, _this_interpreter, registry, lock_records, env_read=_this_interpreter))
    try:
        yield
    finally:
        use_packaged(previous)


def split_and_hear(rows: Sequence[str], profile: ExecutionProfile) -> tuple[Plan, dict[str, object]]:
    """Return the plan splitting each row's spans and hearing each segment, placed under `profile`, and its values."""
    graph = Graph(
        inputs={"spans": "list[json]"},
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEAR.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.audio", kind="map"),
        ),
    )
    records = RecordSet([Record(id=f"r{i}", inputs={"spans": ValueInput(value=v)}) for i, v in enumerate(rows)])
    placed = plan(graph, records, config=RunConfig(), execution=profile)
    return placed, {bind_input("x", "json", v)[0]: v for v in rows}
