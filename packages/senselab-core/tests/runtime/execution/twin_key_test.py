"""One key per job: a bucket-keyed backend's twins and events carry the digest its pool job is keyed by."""

import dataclasses
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import soundfile
from backends.elements_backend_fixture import RATE, samples
from elements_fixture import HEAR_BUCKETED, OTHER_LICENSE, SPLIT, packaged_here
from senselab_core.kernel.dataset import FileInput, Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog, read_events
from senselab_core.runtime.licenses import LicensePolicy
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

WarmPool = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool").WarmPool


@pytest.fixture(autouse=True)
def elements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of every job submitted to a pool, in order."""
    names: list[str] = []
    original = WarmPool.submit

    def recorded(pool: object, jobs: Sequence[Any]) -> object:  # noqa: ANN401 - pydra jobs
        names.extend(job.name for job in jobs)
        return original(pool, jobs)

    monkeypatch.setattr(WarmPool, "submit", recorded)
    return names


def _graph(edges: Sequence[tuple[str, str]], **inputs: str) -> Graph:
    used = {t.split(".")[0] for _, t in edges}
    tasks = {"split": SPLIT, "hear": HEAR_BUCKETED}
    return Graph(
        inputs=inputs,
        nodes=tuple(TaskNode(id=n, task=tasks[n].name, task_version="1") for n in ("split", "hear") if n in used),
        edges=tuple(Edge(source=s, target=t, kind="map") for s, t in edges),
    )


def _run(placed: Plan, values: dict[str, object], root: Path) -> tuple[runner.RunOutcome, list[Any]]:
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
    return outcome, list(read_events(root / "run"))


@pytest.mark.xfail(strict=True, reason="a bucket-keyed twin is looked up under another digest")
def test_bucket_keyed_twin_is_served_by_the_driver(tmp_path: Path, submitted: list[str]) -> None:
    """Elements `a` and `a` of one split are one job of a bucket-keyed backend: one runs, the driver serves the twin."""
    graph = _graph([("input.spans", "split.spans"), ("split.segments", "hear.clip")], spans="list[json]")
    placed = plan(
        graph,
        RecordSet([Record(id="r0", inputs={"spans": ValueInput(value="a,b,a")})]),
        config=RunConfig(),
        execution=POOL_PROFILE,
    )
    outcome, _ = _run(placed, {placed.manifest.rows[0].inputs["spans"]: "a,b,a"}, tmp_path)
    keys = {r.key_digest for r in outcome.results["hear"]}
    assert outcome.done and len(outcome.results["hear"]) == len("aba") and len(keys) == len("ab")
    assert len([n for n in submitted if n.startswith("hear-")]) == len(keys)


@pytest.mark.xfail(strict=True, reason="a job refused at formation is logged under the graph key")
def test_job_has_one_key_digest_in_its_events(tmp_path: Path) -> None:
    """A bucket-keyed job refused its license: each of its events carries a key, and every key is the same."""
    path = tmp_path / "clip.wav"
    soundfile.write(path, samples("a"), RATE, subtype="FLOAT")
    graph = _graph([("input.clip", "hear.clip")], clip="list[Audio]")
    placed = plan(
        graph,
        RecordSet([Record(id="r0", inputs={"clip": FileInput(path=str(path))})]),
        config=RunConfig(),
        execution=POOL_PROFILE,
    )
    refusing = dataclasses.replace(placed, config=RunConfig(licenses=LicensePolicy(refuse=frozenset({OTHER_LICENSE}))))
    values: dict[str, object] = {placed.manifest.rows[0].inputs["clip"]: Audio.from_array(samples("a"), RATE)}
    outcome, events = _run(refusing, values, tmp_path)
    [refused] = outcome.results["hear"]
    assert refused.failure is not None and refused.failure.type == "LicenseRefused"
    heard = [e for e in events if e.node == "hear"]
    assert {e.kind for e in heard} == {"queued", "failed"}
    assert None not in {e.key for e in heard} and len({e.key for e in heard}) == 1
