"""Every packaged backend of senselab's own environment, called as a user calls it: the real worker on its stub model.

The backends are read from the packaged registry, so a new one is covered by being declared.
"""

import operator
from collections.abc import Iterator

import pytest
from packaged_stub_fixture import held, hosting
from senselab._api.call import callable_names
from senselab._api.packaged import register
from senselab_core.kernel.declare import BackendSpec, Registry, TaskSpec, backend_label
from senselab_core.runtime.execution.results import Output
from senselab_core.testing.contracts import contract_items, probe_params
from senselab_core.testing.pools import served

import senselab as sl

DECLARED = Registry()
register(DECLARED)
HOSTED = [(t, b) for t in DECLARED.tasks() for b in DECLARED.backends(t.name) if b.env.kind == "host"]
"""Each backend that runs in senselab's own environment, with its task."""


@pytest.fixture(scope="module", autouse=True)
def pool(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Calls and runs of this module go to one pool, served in this process."""
    root = tmp_path_factory.mktemp("hosted")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SENSELAB_CACHE", str(root / "cache"))
        with served(root / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            yield


@pytest.mark.contract
@pytest.mark.parametrize(("task", "backend"), HOSTED, ids=[backend_label(DECLARED, b) for _, b in HOSTED])
def test_a_host_backend_answers_a_direct_call_and_a_run(task: TaskSpec, backend: BackendSpec) -> None:
    """The backend's own worker reads what a user passes, directly and over a dataset, and gives every output."""
    params = probe_params(task)
    configured = operator.attrgetter(callable_names(task)[0])(sl).from_mapping(params=params.model_dump())
    direct, mapped = (
        {port: held(value) for port, value in item["inputs"].items()}
        for item in contract_items(task, ("a", "b"), backend)
    )
    first, *others = task.inputs
    with hosting(task, backend) as given:
        assert set(configured(**direct).outputs) == set(task.outputs)
        rows = sl.Dataset.from_mapping({"p01": {first: mapped[first]}})
        [(_, output)] = sl.run(configured, rows, inputs={p: mapped[p] for p in others})
    assert isinstance(output, Output), output
    assert set(output.outputs) == set(task.outputs)
    assert [{p: type(v) for p, v in read.items()} for read in given] == [
        {p: type(v) for p, v in inputs.items()} for inputs in (direct, mapped)
    ]
