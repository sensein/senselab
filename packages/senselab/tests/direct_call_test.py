"""Every declared task called directly, over a dataset and in a pipeline, on a model-free stand-in backend.

The tasks are read from the packaged registry, so a new task is covered by being declared.
"""

import operator
import platform
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import pytest
import stand_in_backend_fixture as stand_in
from pydantic import create_model
from senselab._api.call import ApiError, callable_names
from senselab._api.packaged import register
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec, list_item
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import contract_items, probe_params
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

DECLARED = Registry()
register(DECLARED)
TASKS = DECLARED.tasks()
LISTED = [t for t in TASKS if any(list_item(kind) for kind in t.inputs.values())]
"""The tasks one of whose inputs is a list."""
PEOPLE = ("p01", "p02", "p03")
GIVE = "stand_in.give"
"""A task that gives its one member: what a pipeline gathers or collects into a list input."""

NO_PROFILE = pytest.mark.xfail(
    raises=ApiError, strict=True, reason="a direct call and .map take no dataset profile, whose slice the task reads"
)
by_task = pytest.mark.parametrize(
    "task",
    [
        pytest.param(
            t, id=t.name, marks=[NO_PROFILE] if any(s.startswith("dataset.") for s in t.profile_slices) else []
        )
        for t in TASKS
    ],
)
by_listed_task = pytest.mark.parametrize("task", LISTED, ids=lambda t: t.name)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


def _stand_ins() -> Registry:
    """Return the declared tasks, each on the stand-in backend alone, and one `GIVE` task per type a list holds."""
    registry = Registry()
    kinds = sorted({k for t in LISTED for kind in t.inputs.values() if (k := list_item(kind))})
    given = [
        TaskSpec(
            name=f"{GIVE}_{kind.lower()}",
            version="1",
            kind="transform",
            inputs={"member": kind},
            outputs={"member": kind},
            like={"member": "member"},
            params=TaskParams,
        )
        for kind in kinds
    ]
    for task in (*TASKS, *given):
        registry.add_task(task)
        registry.add_backend(
            BackendSpec(
                task=task.name,
                name="stand-in",
                version="1",
                stack="dsp",
                env=Env.host(),
                devices=("cpu",),
                batch_invariant=True,
                worker=stand_in.__name__,
                load_stub={},
                params=create_model("Params", __base__=stand_in.StandIn, task=(str, task.name)),
            )
        )
    return registry


@pytest.fixture(scope="module", autouse=True)
def stand_ins(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Registry]:
    """The runtime reads the stand-in registry, and calls run on a pool served in this process."""
    root = tmp_path_factory.mktemp("direct")
    registry = _stand_ins()
    catalogue = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    previous = use_packaged(Packaged(catalogue, _this_interpreter, registry, mit_lock_records))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("SENSELAB_CACHE", str(root / "cache"))
            with served(root / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
                yield registry
    finally:
        use_packaged(previous)


@dataclass(frozen=True)
class _Declared:
    """A pipeline node over a declaration of the stand-in registry."""

    spec: TaskSpec
    params: Mapping[str, Any]
    backend_params: Mapping[str, Any]
    model: str | None = None


def _configured(task: TaskSpec) -> Any:  # noqa: ANN401 - the configured class of any task
    found = operator.attrgetter(callable_names(task)[0])(sl)
    return found.from_mapping(params=probe_params(task).model_dump())


def _inputs(task: TaskSpec, item: str) -> dict[str, Any]:
    """Return a value of each declared input of `task`, differing by `item`."""
    [made] = contract_items(task, (item,))

    def held(value: Any) -> Any:  # noqa: ANN401 - a wire form or a list of them
        return [held(v) for v in value] if isinstance(value, list) else from_wire_form(value)

    return {port: held(value) for port, value in made["inputs"].items()}


def _present(task: TaskSpec, item: str) -> dict[str, Any]:
    """Return `_inputs` without the `Absent` members of a list: pydra keys a list that holds one anew on every run."""
    return {
        port: [v for v in value if not isinstance(v, Absent)] if isinstance(value, list) else value
        for port, value in _inputs(task, item).items()
    }


@pytest.mark.contract
@by_task
def test_every_declared_task_is_called_directly_with_inputs_of_its_declared_types(task: TaskSpec) -> None:
    """A direct call runs one item, which reads each input whole, and gives every declared output."""
    given = _inputs(task, "a")
    del stand_in.READ[:]
    result = _configured(task)(**given)
    assert set(result.outputs) == set(task.outputs)
    [(name, read)] = stand_in.READ
    assert name == task.name and set(read) == set(task.inputs)
    for port, kind in task.inputs.items():
        if list_item(kind):
            assert [type(v) for v in read[port]] == [type(v) for v in given[port]], port


@pytest.mark.contract
@by_listed_task
def test_map_gives_each_named_record_the_result_of_its_direct_call(task: TaskSpec) -> None:
    """Over records that each hold a list, `.map` gives one result per list, in order, under its record's name."""
    configured, given = _configured(task), {p: _present(task, p) for p in PEOPLE}
    mapped = configured.map(sl.Dataset.from_mapping(given))
    assert isinstance(mapped, ResultSet) and [r.id for r, _ in mapped] == list(PEOPLE)
    for record, output in mapped:
        assert isinstance(output, Output), output
        assert set(output.entries.values()) == {configured(**given[record.id]).entry}


@pytest.mark.contract
@by_listed_task
@pytest.mark.parametrize("wiring", ["gather", "collect", "input"])
def test_a_direct_call_is_keyed_as_the_task_is_in_a_pipeline(task: TaskSpec, wiring: str, stand_ins: Registry) -> None:
    """A list a pipeline gathers, collects or takes as its input is the key of a direct call on the same members."""
    configured = _configured(task)
    [port] = [p for p, kind in task.inputs.items() if list_item(kind)]
    given = _present(task, wiring)
    kind = str(list_item(task.inputs[port]))
    give = _Declared(stand_ins.spec(f"{GIVE}_{kind.lower()}"), {}, {})
    pipeline = sl.Pipeline("listed", registry=stand_ins)
    every = pipeline.input("every", f"list[{kind}]")
    others: dict[str, Any] = {p: pipeline.input(p, k) for p, k in task.inputs.items() if p != port}
    broadcast = {p: given[p] for p in others}
    if wiring == "gather":
        each = pipeline.add(give, id="each", member=pipeline.map(every))
        wired: Any = pipeline.gather(each.out.member)
    elif wiring == "collect":
        members = {f"member_{i}": v for i, v in enumerate(given[port])}
        broadcast |= members
        wired = [pipeline.add(give, id=f"n_{m}", member=pipeline.input(m, kind)).out.member for m in members]
        pipeline.add(give, id="each", member=pipeline.map(every))
    else:
        broadcast["whole"] = given[port]
        wired = pipeline.input("whole", f"list[{kind}]")
        pipeline.add(give, id="each", member=pipeline.map(every))
    pipeline.add(configured, id="task", **{port: wired}, **others)
    records = sl.Dataset.from_mapping({f"r{i}": {"every": v} for i, v in enumerate(given[port])})
    placed = sl.plan(pipeline, records, inputs=broadcast)
    session = sl._api.facade.session().pool  # noqa: SLF001
    run = placed.run(session)
    run.wait()
    [piped] = [e for e in run.events() if e.node == "task" and e.kind in ("finished", "cache_hit")]
    direct = configured(**given)
    assert piped.key == direct.checksum and direct.reused is not None


@pytest.mark.contract
@by_listed_task
def test_a_list_input_given_otherwise_is_refused_by_task_and_input(task: TaskSpec) -> None:
    """An empty list, one value and a member of another type each name the task, the input and what to give."""
    configured = _configured(task)
    [port] = [p for p, kind in task.inputs.items() if list_item(kind)]
    kind = list_item(task.inputs[port])
    given = _inputs(task, "a")
    one = given[port][0]
    for wrong, said in (
        ([], "an empty list"),
        (one, f"one {type(one).__name__}"),
        ([one, PlainText(content="x")], "PlainText"),
    ):
        with pytest.raises(ApiError) as refused:
            configured(**{**given, port: wrong})
        message = str(refused.value)
        assert task.name in message and repr(port) in message, message
        assert f"list of {kind}" in message and said in message, message
        rows = {"p01": given, "p02": {**given, port: wrong}}
        with pytest.raises(ApiError) as refused:
            configured.map(sl.Dataset.from_mapping(rows))
        message = str(refused.value)
        assert [s for s in (task.name, "p02", repr(port), said) if s not in message] == []
