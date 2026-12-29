"""`check_provenance`: a run's committed keys each have an execution or a Reuse, and none has two executions."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from content_keys_fixture import run_dir
from elements_fixture import DROPPED, JOIN, KEPT, MAYBE, TITLE, packaged_here
from lineage_fixture import EQUAL, lineage_plan, run_plan
from pool_stack_fixture import packaged, planned, registry, scoring
from routes_fixture import ONE_CASE, edge, route_plan, task
from senselab_core.cli import main as cli_main
from senselab_core.kernel import prov
from senselab_core.runtime.execution.provenance_check import ProvenanceIncomplete, check_provenance, committed_keys
from senselab_core.runtime.execution.run import Run, bind_sources, start
from senselab_core.runtime.provenance import PROV_DIR
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_worker.canonical import jcs_dumps

pytestmark = pytest.mark.contract


TASK = scoring("provenance_check_test.score")


@pytest.fixture(autouse=True)
def stack(tmp_path: Path) -> Iterator[None]:
    """This module's registry, every env this interpreter under an MIT lock; the cache under `tmp_path`."""
    with packaged(registry(TASK), tmp_path / "cache"):
        yield


def _served(
    tmp_path: Path, name: str = "run", texts: tuple[str, ...] = ("a", "b", "c"), runs: Path | None = None
) -> Run:
    """Run one job per text on a pool served here; every run under `tmp_path` shares its store and run root.

    The run root is `runs`, by default `<tmp_path>/runs`.

    `name` is only distinguishing: a plan's run directory is named by its hash, so a plan repeated is a new attempt.
    """
    placed, values = planned(TASK, POOL_PROFILE, list(texts))
    shared = runs or tmp_path / "runs"
    with served(tmp_path / f"pool-{name}", store=tmp_path / "store", run_root=shared) as (session, _):
        run = start(placed, session, values=values)
        assert run.wait(timeout=120).done
    return run


def _documents(run: Run) -> list[Path]:
    """Return the documents holding an activity: with one-item claims, one item's each."""
    return [d for d in sorted((run.run_dir / PROV_DIR).iterdir()) if '"senselab:checksum"' in d.read_text()]


def test_a_run_whose_items_each_have_an_execution_is_complete(tmp_path: Path) -> None:
    """Three committed keys, three executions, no Reuse."""
    report = check_provenance(_served(tmp_path).run_dir, reuses=0)
    assert (report.committed, report.executions, report.reuses, report.problems) == (3, 3, 0, ())
    report.require()


def test_a_committed_key_whose_activity_was_never_written_is_named(tmp_path: Path) -> None:
    """An outcome on disk and its execution not, as T24-10 left a worker killed after its commit."""
    run = _served(tmp_path)
    _documents(run)[0].unlink()
    report = check_provenance(run.run_dir)
    assert report.executions == 2 and len(report.problems) == 2
    assert report.problems[0].endswith("has no execution and no Reuse")
    assert report.problems[1].endswith("has no document of its own")
    with pytest.raises(ProvenanceIncomplete, match="has no execution and no Reuse"):
        report.require()


def test_several_executions_of_one_key_are_allowed(tmp_path: Path) -> None:
    """ADR-010: one key can carry several executions: two attempts on two stores execute each key twice."""
    first, second = _served(tmp_path / "x", runs=tmp_path / "runs"), _served(tmp_path / "y", runs=tmp_path / "runs")
    assert first.run_dir == second.run_dir
    report = check_provenance(first.run_dir)
    assert report.executions == 6 and report.complete


def test_a_writer_records_at_most_one_reuse_per_item_per_attempt(tmp_path: Path) -> None:
    """A writer's document holding two Reuse of the one job with that key and node is named; one is not."""
    _served(tmp_path, "first", ("a", "b"))
    one = _served(tmp_path, "one", ("a",))
    assert check_provenance(one.run_dir, reuses=1).complete
    [reused] = [d for d in _documents(one) if "senselab:Reuse" in d.read_text()]
    merged = json.loads(reused.read_text())
    merged["@graph"] += [n for n in merged["@graph"] if "senselab:Reuse" in n["@type"]]
    reused.write_bytes(jcs_dumps(merged))
    report = check_provenance(one.run_dir)
    assert len(report.problems) == 1 and "records 2 Reuse of key" in report.problems[0]


def test_the_reuse_count_must_be_the_one_the_resume_reported(tmp_path: Path) -> None:
    """A rerun serves every item from the store: three Reuse; a count of two (or none) is a problem."""
    _served(tmp_path, "first")
    again = _served(tmp_path, "again")
    assert check_provenance(again.run_dir, reuses=3).complete
    assert check_provenance(again.run_dir, reuses=2).problems == ("3 Reuse activities, the resume reported 2",)
    assert check_provenance(again.run_dir).complete


def test_a_failed_job_is_not_a_committed_key(tmp_path: Path) -> None:
    """A job that failed stored nothing: it needs no activity."""
    run = _served(tmp_path, texts=("a", "b"))
    failing = _served(tmp_path, "failing", ("a", "fail"))
    assert committed_keys(failing.run_dir) <= committed_keys(run.run_dir) and len(committed_keys(failing.run_dir)) == 1


def test_status_check_provenance_exits_zero_for_a_complete_run_and_one_otherwise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`senselab status --check-provenance` prints the counts and the problems, and says so in its exit status."""
    run = _served(tmp_path)
    assert cli_main(["status", str(run.run_dir), "--check-provenance"]) == 0
    assert "provenance: 3 committed keys, 3 executions, 0 reuses: complete" in capsys.readouterr().out
    _documents(run)[0].unlink()
    assert cli_main(["status", str(run.run_dir), "--check-provenance"]) == 1
    out = capsys.readouterr().out
    assert "INCOMPLETE" in out and "has no execution and no Reuse" in out


def test_a_read_entry_no_activity_made_or_served_is_named(tmp_path: Path) -> None:
    """Each entry in `senselab:reads` is one an execution made or a Reuse served in the run; another is a problem."""
    with packaged_here():
        placed = lineage_plan(*EQUAL, ["x"])
        for name in ("first", "again"):
            outcome, _ = run_plan(placed, tmp_path / name, tmp_path / "store")
            found = run_dir(placed, tmp_path / name)
            assert check_provenance(found).complete
            [title] = outcome.results["t"]
            [made] = [d for d in (found / PROV_DIR).iterdir() if title.key_digest in _made(d)]
            made.unlink()
            problems = check_provenance(found, committed=()).problems
            readers = [outcome.results[n][0].key_digest[:12] for n in "jb"]
            address = f"{title.key_digest}/{title.entry.fingerprint}"
            assert sorted(problems) == sorted(
                f"key {k} read entry {address}, which has no execution and no Reuse" for k in readers
            )


@pytest.mark.parametrize("reader", ["accept", "drop"])
def test_a_stored_absence_no_activity_made_or_served_is_named(tmp_path: Path, reader: str) -> None:
    """The entry of an `Absent` a job accepted or dropped needs an activity as a value's does."""
    tail = {
        "accept": ([task("k", KEPT)], [edge("t.value", "k.kept")]),
        "drop": ([task("k", DROPPED)], [edge("t.value", "k.items", "gather")]),
    }
    nodes, edges = tail[reader]
    with packaged_here():
        placed = lineage_plan([task("t", MAYBE), *nodes], [edge("input.name", "t.maybe", "map"), *edges], ["content"])
        outcome, _ = run_plan(placed, tmp_path)
    found = run_dir(placed, tmp_path)
    assert check_provenance(found).complete
    [absent] = outcome.results["t"]
    [made] = [d for d in (found / PROV_DIR).iterdir() if absent.key_digest in _made(d)]
    made.unlink()
    [problem] = check_provenance(found, committed=()).problems
    assert f"read entry {absent.key_digest}/" in problem


def test_an_absence_of_another_record_is_named(tmp_path: Path) -> None:
    """A producer or a source that the run has, but not among what its job reads by the plan, is a problem."""
    document = dict(ONE_CASE)
    document["nodes"] = [*ONE_CASE["nodes"], task("d", DROPPED)]
    document["edges"] = [*ONE_CASE["edges"], edge("k.value", "d.items", "gather")]
    with packaged_here(), served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        placed = route_plan(document, [("q1", "no"), ("q2", "no")])
        run = start(placed, session, values=bind_sources(placed))
        assert run.wait(timeout=120).done
    assert check_provenance(run.run_dir).complete
    [events] = (run.run_dir / "events").iterdir()
    kept = events.read_text()
    events.write_text(kept.replace('"source":"g[1].ok"', '"source":"g[0].ok"'))
    problems = check_provenance(run.run_dir).problems
    events.write_text(kept)
    gates = [e for e in run.events() if e.job is not None and (e.job.node, e.job.element) == ("g", (1,))]
    [other] = [e.entry for e in gates if e.entry is not None]
    read = f"read entry {other.checksum}/{other.fingerprint} on"
    assert sorted(problems) == [
        f"d[] {read} 'items', which no job it reads gave",
        f"q[1] {read} 'kept', which no job it reads gave",
        "r/yes/a[1] is absent by g[0].ok, which it does not read",
    ]


def test_an_entry_an_activity_made_with_another_history_is_not_the_one_read(tmp_path: Path) -> None:
    """A read names its entry's lineage: an activity of an equal entry made from other reads does not answer it."""
    ends = [task("t", TITLE), task("u", TITLE), task("z", TITLE)]
    given, last = edge("input.name", "t.title", "map"), edge("u.value", "z.title")
    joined = [{**edge("t.value", "j.values", "collect"), "position": 0}, edge("j.value", "u.title")]
    graphs = {
        "through": ([*ends, task("j", JOIN)], [given, *joined, last]),
        "direct": (ends, [given, edge("t.value", "u.title"), last]),
    }
    made: dict[str, Path] = {}
    entries = set()
    with packaged_here():
        for name, (nodes, edges) in graphs.items():
            placed = lineage_plan(nodes, edges, ["x"])
            outcome, _ = run_plan(placed, tmp_path / name)
            [ref] = outcome.results["u"]
            entries.add((ref.key_digest, ref.entry.fingerprint))
            found = run_dir(placed, tmp_path / name)
            [made[name]] = [d for d in (found / PROV_DIR).iterdir() if ref.key_digest in _made(d)]
    [(checksum, fingerprint)] = entries
    kept = made["direct"].rename(tmp_path / "kept")
    other = Path(shutil.copy(made["through"], made["direct"].parent))
    named = f"read entry {checksum}/{fingerprint}, which has no execution and no Reuse of lineage "
    assert sum(named in problem for problem in check_provenance(found, committed=()).problems) == 1
    other.unlink()
    kept.rename(made["direct"])


def _made(document: Path) -> set[str]:
    """Return the checksum of each activity of `document`."""
    nodes = json.loads(document.read_text())["@graph"]
    return {str(prov.literal_value(n["senselab:checksum"])) for n in nodes if "senselab:checksum" in n}
