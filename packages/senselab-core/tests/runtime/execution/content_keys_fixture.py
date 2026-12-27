"""The tasks, registry and run helpers of the content-key and checksum tests (`backends.content_keys_backend_fixture`).

`packaged` (autouse where imported) makes the runtime read `REGISTRY` and open every env as this interpreter, locked
at `LOCK` (`use_lock` changes it), MIT-licensed, with `FAKE_CLOSE` registered.
"""

import platform
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import Grid, IdentityPolicy, TypeHasher
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle, lock_file_sha
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events, run_dir_of
from senselab_core.runtime.identity_policies import register_identity_policy, unregister_identity_policy
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import POOL_PROFILE, served, session_root


def _spec(name: str, inputs: Mapping[str, str], outputs: Mapping[str, str], **extra: Any) -> TaskSpec:  # noqa: ANN401
    return TaskSpec(
        name=f"content_keys_test.{name}",
        version="1",
        kind="transform",
        inputs=inputs,
        outputs=outputs,
        params=TaskParams,
        **extra,
    )


STEM = _spec("stem", {"text": "json"}, {"value": "json"})
READ = _spec("read", {"value": "json"}, {"value": "json"})
EMBED = _spec("embed", {"number": "json"}, {"vector": "Embedding"})
USE = _spec("use", {"vector": "Embedding"}, {"value": "json"})
HEAR = _spec("hear", {"audio": "Audio"}, {"value": "json"})
LIKE = _spec("like", {"audio": "Audio"}, {"audio": "Audio"}, like={"audio": "audio"})
SPAN = _spec("span", {"audio": "Audio"}, {"spans": "Intervals"})
TWIN = _spec("twin", {"both": "json"}, {"x": "json", "y": "json"})
JOIN = _spec("join", {"left": "json", "right": "json"}, {"value": "json"})
TAGGED = _spec("tagged", {"vector": "Embedding", "tag": "json"}, {"value": "json"})
SPLIT = _spec("split", {"list": "json"}, {"numbers": "list[json]"})
EVERY = _spec("every", {"vectors": "list[Embedding]"}, {"value": "json"})
EVERY_ADMITTED = _spec(
    "every_admitted", {"vectors": "list[Embedding]"}, {"value": "json"}, absent={"vectors": "accept"}
)
NAMED = _spec("named", {"call": "json", "environment": "json"}, {"value": "json"})

REGISTRY = Registry()
for _task in (STEM, READ, EMBED, USE, HEAR, TWIN, JOIN, TAGGED, NAMED, SPLIT, EVERY, EVERY_ADMITTED):
    REGISTRY.add_task(_task)
    REGISTRY.add_backend(
        BackendSpec(
            task=_task.name,
            name=_task.name.split(".")[1],
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker="backends.content_keys_backend_fixture",
            load_stub={},
        )
    )
CATALOGUE = Catalogue.load("format: catalogue@2.0\nentries: []\n")
FAKE_CLOSE = IdentityPolicy(
    name="content-keys-close",
    types={"embedding@1": TypeHasher(canonical="quantised", precision={"vector": Grid(step=1.0, relative=0.0)})},
)
CHAIN = [("a", STEM), ("b", READ)]
CHAIN_EDGES = [("input.text", "a.text", "map"), ("a.value", "b.value", "plain")]
EMBEDDED = [("e", EMBED), ("u", USE)]
EMBEDDED_EDGES = [("input.number", "e.number", "map"), ("e.vector", "u.vector", "plain")]


LOCK: list[Path] = []
"""The lock file every env is built from; `use_lock` writes it."""
OPENED: list[str] = []
"""The backend of every env opened, in order."""
UNLOCKED: set[str] = set()
"""The backends whose env lock cannot be read."""
OPENED_LOCK: list[str] = []
"""The lock sha an opened env reports in place of its lock file's, when one is set."""


def use_lock(text: str) -> str:
    """Write `text` as the lock every env is built from; return its lock sha."""
    LOCK[0].write_text(text, encoding="utf-8")
    return lock_file_sha(LOCK[0])


def lock_of(backend: BackendSpec) -> Path:
    """Return the lock file every env is built from, unless the backend is in `UNLOCKED`.

    Raises:
        LookupError: the backend is in `UNLOCKED`.
    """
    if backend.name in UNLOCKED:
        raise LookupError(f"no lock is known for {backend.name!r}")
    return LOCK[0]


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    OPENED.append(backend.name)
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha=OPENED_LOCK[0] if OPENED_LOCK else lock_file_sha(LOCK[0]),
        wheel_set="2" * 64,
        torch_index=None,
    )


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads this module's registry and opens every env as this interpreter, MIT-locked; cache here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    verified = {"date": "2026-11-02", "how": "pep639"}
    records = {"pkg": license_record("MIT", source="lock", verified=verified, gated=False)}
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, REGISTRY, lambda _: records, env_lock=lock_of))
    register_identity_policy(FAKE_CLOSE)
    LOCK[:] = [tmp_path / "env.lock"]
    OPENED.clear()
    UNLOCKED.clear()
    OPENED_LOCK.clear()
    use_lock("lock one\n")
    yield
    unregister_identity_policy(FAKE_CLOSE.name)
    use_packaged(previous)


def config_of(policy: str) -> RunConfig:
    """Return the run config of identity policy `policy`."""
    return RunConfig(config=RunConfigFile.load({"identity": {"policy": policy}}))


def graph_of(nodes: Sequence[tuple[str, TaskSpec]], edges: Sequence[tuple[str, str, str]], **inputs: str) -> Graph:
    """Return the graph of `nodes` (id, task) and `edges` (source, target, kind) over graph `inputs`."""
    return Graph(
        inputs=inputs,
        nodes=tuple(TaskNode(id=n, task=t.name, task_version="1") for n, t in nodes),
        edges=tuple(Edge(source=s, target=t, kind=k) for s, t, k in edges),
    )


def planned(
    graph: Graph, rows: Sequence[Mapping[str, str]], config: RunConfig | None = None
) -> tuple[Plan, dict[str, object]]:
    """Return `graph` planned over records of `rows`, and the value of each input identity."""
    records = [Record(id=f"r{i}", inputs={k: ValueInput(value=v) for k, v in r.items()}) for i, r in enumerate(rows)]
    placed = plan(graph, RecordSet(records), config=config or RunConfig(), execution=POOL_PROFILE)
    return placed, {bind_input("x", "json", v)[0]: v for r in rows for v in r.values()}


def ran(
    placed: Plan,
    values: Mapping[str, object],
    root: Path,
    results: Path | None = None,
    here: bool = True,
    **kw: Any,  # noqa: ANN401
) -> tuple[Any, Any, list[Any]]:
    """Run `placed` on a pool served here, results in the store at `results`; return its outcome, store and events.

    With `here` False the coordinator leaves the lookup of each stored result to the pool workers.
    """
    with served(root / "pool", store=results, here=here) as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1), **kw
        )
        held = session.store
    return outcome, held, read_events(root / "run")


def run_dir(placed: Plan, root: Path) -> Path:
    """Return the run directory `ran(placed, _, root)` records its provenance in."""
    return run_dir_of(placed.hash, session_root(root / "pool"))


def terminal(events: Sequence[Any], node: str) -> list[tuple[str, str | None]]:
    """Return the kind and reuse of the terminal events of `node`'s jobs in element order."""
    ended = sorted((e for e in events if e.node == node and e.job and e.kind in TERMINAL), key=lambda e: e.job.element)
    return [(e.kind, e.reuse) for e in ended]


def keys_of(outcome: Any, node: str) -> list[str]:  # noqa: ANN401 - a RunOutcome
    """Return the checksum of each of `node`'s results, in element order."""
    return [r.key_digest for r in outcome.results[node]]
