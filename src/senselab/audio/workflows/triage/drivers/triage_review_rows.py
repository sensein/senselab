r"""Pick the recordings the reviewer must read again after a replay, and split them by whether they have words.

    python -m senselab.audio.workflows.triage.drivers.triage_review_rows rereads REPLAY_MANIFEST \
        --replay-logs LOG_DIR --out ROWS.jsonl
    python -m senselab.audio.workflows.triage.drivers.triage_review_rows split ROWS.jsonl [ROWS.jsonl ...] \
        --out-dir DIR --profile PROFILE [--workers N] [--config C]

``rereads`` reads the slice logs ``extend_replay_decisions`` wrote under ``LOG_DIR/slices/`` and writes the rows of
``REPLAY_MANIFEST`` the reviewer must read, with ``ROWS.counts.json`` beside it counting every review state. By default
those are the rows whose earlier reading could not be carried forward (``needs_reread``): a replay over a corpus that
was reviewed before. ``--all-unread`` takes every row whose reading does not stand (any state but ``read`` or
``carried``, and a row the logs do not name): a corpus whose runs were never reviewed, such as one fresh from a run
with the reviewer off, where every state is ``none``. ``--all-replayed`` takes every row whose replay happened,
whether or not its reading stands: a replay retires every second opinion and asks for none, so after a replay run
again over a reviewed corpus the rows whose reading it carried forward hold a reading and no opinion, and only this
rule sends them on to ``extend_second_opinion``. ``extend_llm_review`` and ``extend_second_opinion`` each report
``present`` and leave the store alone where theirs stands, so over a corpus never reviewed, every row replayed, it
picks what ``--all-unread`` picks. Run ``extend_llm_review`` over these rows under the engine, prompt version and
review policy the standing readings were read under: it reads again any reading another configuration left (its
``standing``), a carried one included. Unlike ``--all-unread`` it leaves out a row the logs do not name, since nothing
says that row's replay happened. A row the replay logged as ``error`` or ``refused`` is never
picked: its replay did not happen, so the reviewer would read a store the replay did not touch. Rows whose review
state the logs do not record are counted, warned about on stderr, and make ``rereads`` exit 3: by default every
``unrecorded`` and ``not_in_replay_log`` row (nothing says whether its reading stands); with ``--all-unread`` or
``--all-replayed`` the ``error`` and ``refused`` rows it leaves out (``not_replayed`` in the counts), and with
``--all-replayed`` the ``not_in_replay_log`` rows as well. The picked rows
are what ``extend_llm_review`` and ``extend_second_opinion`` take next; each picked row keeps the manifest's
``stem``, ``enhanced``, ``source``, ``recording_id`` and ``target_speaker``.

``split`` sorts rows by what REVIEW reads, with REVIEW's own test: a recording whose transcript has words is a
``words`` row, which needs the reviewer's model; any other is a ``nowords`` row, which REVIEW and SECOND_OPINION record
without loading a model, so it can run on CPU. Rows are de-duplicated by stem, first file first. A store that will not
open goes to ``errors.txt`` and to neither list. It writes ``rows_words.jsonl``, ``rows_nowords.jsonl``,
``errors.txt`` and ``split.counts.json`` under ``DIR``. It takes the run's ``--profile``: reading a transcript reads
the profile's values, in every worker it starts.

Only stems, paths and counts are written or printed; no transcript text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from senselab.audio.workflows.triage.extend import (
    ERROR,
    REFUSED,
    REVIEW_CARRIED,
    REVIEW_NEEDS_REREAD,
    REVIEW_READ,
    SLICES_SUBDIR,
    WorkerConfig,
    activate_in_worker,
    add_config_arguments,
    driver_config,
    pool_initargs,
    read_manifest,
    read_store,
    run_root_of,
    worker_arguments,
    worker_failure,
)
from senselab.audio.workflows.triage.identity import RECORDING_ID_COLUMN, ROW_TARGET_SPEAKER

KEPT_KEYS = ("stem", "enhanced", "source", RECORDING_ID_COLUMN, ROW_TARGET_SPEAKER)
"""The manifest fields a picked row keeps."""

WORDS = "words"
NOWORDS = "nowords"
NOT_IN_LOG = "not_in_replay_log"
UNRECORDED = "unrecorded"
NOT_REPLAYED = (ERROR, REFUSED)
"""The replay statuses of a row whose replay did not happen: it carries no review state, and is never picked."""

UNRECORDED_EXIT = 3
"""``rereads``' exit code when rows were left out because the replay logs do not record their review state."""


def build_parser() -> argparse.ArgumentParser:
    """The CLI: ``rereads`` after a replay, or ``split`` a row list.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n", maxsplit=1)[0] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    rereads = commands.add_parser("rereads", help="The replayed rows whose review must be read again")
    rereads.add_argument("manifest", type=Path, help="The manifest the replay ran over")
    rereads.add_argument("--replay-logs", type=Path, required=True, help="The replay's --log-dir")
    rereads.add_argument("--out", type=Path, required=True, help="The rows JSONL to write")
    rule = rereads.add_mutually_exclusive_group()
    rule.add_argument(
        "--all-unread", action="store_true", help="Every row whose reading does not stand, not only needs_reread"
    )
    rule.add_argument(
        "--all-replayed",
        action="store_true",
        help="Every row whose replay happened, its reading standing or not (a replay retires every second opinion)",
    )
    split = commands.add_parser("split", help="Split rows into words and nowords")
    split.add_argument("rows", type=Path, nargs="+", help="Row JSONL files, each row with stem and enhanced")
    split.add_argument("--out-dir", type=Path, required=True, help="Where the two lists go")
    split.add_argument("--workers", type=int, default=None, help="Processes (default: SLURM_CPUS_PER_TASK, else 4)")
    add_config_arguments(split)
    return parser


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write rows as JSONL, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    partial.replace(path)


def replay_review_states(log_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Each replayed stem's review state and replay status, from the replay's slice logs; a later line for a stem wins.

    Args:
        log_dir: The replay's ``--log-dir``.

    Returns:
        ``({stem: review state}, {stem: replay status})``; a logged row without a review key is :data:`UNRECORDED`,
        one without a status is absent from the second.
    """
    states: dict[str, str] = {}
    statuses: dict[str, str] = {}
    for path in sorted((log_dir / SLICES_SUBDIR).glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("{"):
                    continue
                record = json.loads(line)
                if "stem" in record:
                    stem = str(record["stem"])
                    states[stem] = str(record.get("review") or UNRECORDED)
                    statuses.pop(stem, None)
                    if record.get("status"):
                        statuses[stem] = str(record["status"])
    return states, statuses


def pick_rereads(
    manifest: Path, log_dir: Path, out: Path, *, all_unread: bool = False, all_replayed: bool = False
) -> dict[str, Any]:
    """Write the replayed rows the reviewer must read, and the counts of every review state.

    Args:
        manifest: The manifest the replay ran over.
        log_dir: The replay's ``--log-dir``.
        out: The rows JSONL to write; ``<out stem>.counts.json`` goes beside it.
        all_unread: Pick every row whose reading does not stand (any state but ``read`` or ``carried``, or none
            logged), not only ``needs_reread``. Rows the replay logged as ``error`` or ``refused`` are never picked.
        all_replayed: Pick every row whose replay happened, its reading standing or not: the rows a replay carried
            a reading forward on hold no second opinion (a replay retires them all), and are picked only by this.
            A row the logs do not name is not picked: nothing says its replay happened. It takes precedence over
            ``all_unread``.

    Returns:
        The counts written. ``unrecorded_left_out`` counts the rows left out because nothing records their review
        state: by default every ``unrecorded`` and ``not_in_replay_log`` row, with ``all_unread`` the ``not_replayed``
        ones, with ``all_replayed`` the ``not_replayed`` and the ``not_in_replay_log`` ones; nonzero makes the CLI
        exit :data:`UNRECORDED_EXIT`.
    """
    states, statuses = replay_review_states(log_dir)
    rows = read_manifest(manifest, required=("stem", "enhanced"))
    counts = Counter(states.get(str(row["stem"]), NOT_IN_LOG) for row in rows)
    not_replayed = Counter(statuses[str(row["stem"])] for row in rows if statuses.get(str(row["stem"])) in NOT_REPLAYED)

    def wanted(stem: str) -> bool:
        if statuses.get(stem) in NOT_REPLAYED:
            return False
        if all_replayed:
            return stem in states
        state = states.get(stem)
        return state not in (REVIEW_READ, REVIEW_CARRIED) if all_unread else state == REVIEW_NEEDS_REREAD

    picked = [{key: row[key] for key in KEPT_KEYS if key in row} for row in rows if wanted(str(row["stem"]))]
    _write_rows(out, picked)
    if all_replayed:
        left_out = sum(not_replayed.values()) + counts[NOT_IN_LOG]
    elif all_unread:
        left_out = sum(not_replayed.values())
    else:
        left_out = counts[UNRECORDED] + counts[NOT_IN_LOG]
    summary = {
        "replay_rows": len(rows),
        "rule": "all_replayed" if all_replayed else "all_unread" if all_unread else REVIEW_NEEDS_REREAD,
        "picked": len(picked),
        "states": dict(sorted(counts.items())),
        "not_replayed": dict(sorted(not_replayed.items())),
        "unrecorded_left_out": left_out,
    }
    (out.parent / f"{out.stem}.counts.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def classify(row: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Whether REVIEW would read words in a row's store.

    Args:
        row: A manifest row with ``enhanced``, ``<run_root>/run/streams/enhanced.flac``.

    Returns:
        The row and :data:`WORDS`, :data:`NOWORDS`, or ``error:<type>`` where the store would not open or
        ``enhanced`` is not that shape.
    """
    from senselab.audio.workflows.triage.nodes.redact import transcript_texts

    failed = worker_failure()
    if failed is not None:
        return row, f"error:{failed}"
    try:
        store = read_store(run_root_of(Path(str(row["enhanced"]))))
        original, _ = transcript_texts(store)
    except Exception as error:  # noqa: BLE001 -- a store that will not open is listed, never fatal
        return row, f"error:{type(error).__name__}"
    return row, WORDS if original.strip() else NOWORDS


def split_rows(
    paths: Sequence[Path],
    out_dir: Path,
    *,
    workers: int,
    worker_config: WorkerConfig | None = None,
) -> dict[str, Any]:
    """Split rows into the words and nowords lists.

    Reading a transcript reads the dataset profile's values, so the profile must be active here and in every worker
    (a spawned worker starts with none).

    Args:
        paths: Row JSONL files.
        out_dir: Where the lists go.
        workers: Processes to read stores with.
        worker_config: :func:`~senselab.audio.workflows.triage.extend.worker_arguments` of the driver's configuration,
            activated in each worker; None hands each worker the profile active here
            (:func:`~senselab.audio.workflows.triage.extend.pool_initargs`).

    Returns:
        The counts written to ``split.counts.json``.
    """
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for path in paths:
        for row in read_manifest(path, required=("stem", "enhanced")):
            if row["stem"] not in seen:
                seen.add(str(row["stem"]))
                rows.append(row)
    if workers > 1 and rows:
        with ProcessPoolExecutor(
            workers, initializer=activate_in_worker, initargs=pool_initargs(worker_config)
        ) as pool:
            results = list(pool.map(classify, rows, chunksize=8))
    else:
        results = [classify(row) for row in rows]
    groups: dict[str, list[tuple[dict[str, Any], str]]] = {WORDS: [], NOWORDS: [], "error": []}
    for row, group in results:
        groups["error" if group.startswith("error") else group].append((row, group))
    for name in (WORDS, NOWORDS):
        _write_rows(out_dir / f"rows_{name}.jsonl", [row for row, _ in groups[name]])
    (out_dir / "errors.txt").write_text("".join(f"{row['stem']}\t{why}\n" for row, why in groups["error"]))
    counts = {"inputs": [str(path) for path in paths], "rows": len(rows), **{k: len(v) for k, v in groups.items()}}
    (out_dir / "split.counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    """Pick the rereads, or split rows.

    Args:
        argv: The command line, or None for ``sys.argv``.

    Returns:
        0; 1 where ``split`` found a store that would not open; 2 where the arguments could not be resolved;
        :data:`UNRECORDED_EXIT` (3) where ``rereads`` left out rows whose review state the replay logs do not record
        (the rows it did pick are still written).
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "rereads":
            summary = pick_rereads(
                args.manifest, args.replay_logs, args.out, all_unread=args.all_unread, all_replayed=args.all_replayed
            )
            print(json.dumps(summary))
            if summary["unrecorded_left_out"]:
                if args.all_replayed:
                    why = (
                        f"the replay logged as error or refused ({summary['not_replayed']}) or did not log at all "
                        f"({summary['states'].get(NOT_IN_LOG, 0)}); nothing says their replay happened"
                    )
                elif args.all_unread:
                    why = (
                        f"the replay logged as error or refused ({summary['not_replayed']}); "
                        "their replay did not happen"
                    )
                else:
                    why = "the replay logs record no review state for (unrecorded or not_in_replay_log)"
                print(
                    f"WARNING: {summary['unrecorded_left_out']} rows left out that {why}; see the counts file",
                    file=sys.stderr,
                )
                return UNRECORDED_EXIT
            return 0
        workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
        config = driver_config(args)
        counts = split_rows(args.rows, args.out_dir, workers=workers, worker_config=worker_arguments(args, config))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(counts))
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
