"""Reading, writing and re-exporting a finished triage run, for the drivers that extend one.

A run root holds ``run/store.jsonl`` and ``prov/``. This module carries the four operations every
extend driver needs over that layout — derive the root from a path inside it, read the store under
the run's own id, replace the store atomically, re-export BEP028 — plus manifest reading and
slicing for a Slurm array.

Supersession is here too: a driver recomputing a measurement the store already carries retires the
old one with an invalidation edge, never a deletion. So is the outcome vocabulary a driver records
per derivation, and the rule separating a derivation that *cannot apply* from one that *failed* —
:data:`UNAVAILABLE`, :class:`DerivationOutcome` and :func:`attempt_derivation`.

:func:`replay_decisions` re-decides rather than adds: it retires every live decision the nodes from
TAXONOMY on made, then runs them again over the PREPROCESS output the store already holds. It reads
under :func:`replay_run_id` so that what it writes cannot collide with what it retires, and writes
a marker :func:`find_replay_marker` reads to make a second pass a no-op.

See ``specs/20260912-extend-reprocessed-outputs/design.md`` and
``specs/20260922-replay-decisions-over-a-finished-corpus/design.md``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping, Sequence

from senselab.audio.data_structures import AudioHints
from senselab.audio.tasks.classification.huggingface import AudioTooShortForAST
from senselab.audio.tasks.classification.yamnet import SpanTooShortForYAMNet
from senselab.audio.tasks.features_extraction.ppg import PpgsPosteriorgramUnavailable
from senselab.audio.tasks.phonation.api import F0RangeUnavailable
from senselab.audio.tasks.speech_to_text.crisperwhisper import CrisperWhisperDecoderPositionsExceeded
from senselab.audio.workflows.triage.cohort_fold import COHORT_READING
from senselab.audio.workflows.triage.config import TriageConfig, load_triage_config
from senselab.audio.workflows.triage.consensus import (
    Rebracketed,
    rebracket,
    render_transcript,
    vocabulary_key,
    word_attributes,
    word_from_attributes,
)
from senselab.audio.workflows.triage.dataset_profile import (
    ACTIVE,
    DatasetProfile,
    active_profile,
    deactivate_profile,
    recorded_digest_matches,
    require_dataset_values,
    run_data,
)
from senselab.audio.workflows.triage.enrollment import Enrollment
from senselab.audio.workflows.triage.hint_record import (
    HINT,
    NO_HINT,
    TARGET_SPEAKER,
    carries_voice,
    changed_fields,
    hint_attributes,
    hint_digest,
    recorded_hint,
    recorded_hint_digest,
)
from senselab.audio.workflows.triage.hint_record import expected_speech_digest as prompts_digest
from senselab.audio.workflows.triage.identity import (
    ADMIT_NODE,
    DECLARED_RECORDING_ID,
    DECLARED_TARGET_SPEAKER,
    IDENTITY_RECORDED_STEP,
    REPLAY_NODE,
    RecordingIdentity,
    admit_record,
    corpus_path_recorded,
    identity_disagreement,
    identity_from_attributes,
    identity_of,
    recorded_identity,
    recording_entity,
    row_identity,
)
from senselab.audio.workflows.triage.nodes.background import SESSION_FLOOR
from senselab.audio.workflows.triage.nodes.branches import declared_task_family
from senselab.audio.workflows.triage.nodes.common import (
    REMINT,
    BranchResult,
    capture_environments,
    describe_exception,
    find_branch_report,
    find_measurement,
    find_verdict,
    live_entities,
    software_agent,
    write_measurement,
)
from senselab.audio.workflows.triage.nodes.preprocess import NODE as PREPROCESS_NODE
from senselab.audio.workflows.triage.nodes.preprocess import (
    STIMULUS_MEASUREMENT,
    SpeakerDiarizationUnavailable,
    StimulusExpectationUnavailable,
    WithdrawnClip,
    stimulus_alignment,
    write_withdrawn_clips,
)
from senselab.audio.workflows.triage.nodes.quality import (
    CLIP_AMPLITUDE_MEASUREMENT,
    CLIP_LEVELS,
    CONTEST_VERB,
    CONTRADICTED_CLIP,
    UNCLIPPED_LOUDER_N,
    clip_spans,
    quality,
)
from senselab.audio.workflows.triage.nodes.redact import settle_release
from senselab.audio.workflows.triage.nodes.report import report
from senselab.audio.workflows.triage.nodes.review import (
    LLM_REVIEW_MEASUREMENT,
    POLICY_FINGERPRINT,
    PROMPT_VERSION,
    READ_STATES,
    annotation_read_under_this_policy,
    migrated_fingerprint,
    reading_key,
)
from senselab.audio.workflows.triage.nodes.review import NODE as REVIEW_NODE
from senselab.audio.workflows.triage.nodes.taxonomy import NODE as TAXONOMY_NODE
from senselab.audio.workflows.triage.nodes.taxonomy import _write_consensus_taxonomy
from senselab.audio.workflows.triage.nodes.verdict import NODE as VERDICT_NODE
from senselab.audio.workflows.triage.nodes.verdict import verdict
from senselab.audio.workflows.triage.run import (
    LOG_FILE,
    REPORT_NODE,
    NodeOutcome,
    _attempt,
    _attempt_artifacts,
    drive_decisions,
)
from senselab.audio.workflows.triage.task_catalogue import TASK_EXPECTS, task_attributes, task_from_attributes
from senselab.audio.workflows.triage.vocabulary import GRAPH_ORDER, QUALITY, REDACTION_LLM_ANNOTATION
from senselab.audio.workflows.triage.word_arbitration import arbitrate_words
from senselab.audio.workflows.triage.workflow import OFF_IN_WORKFLOW, off_notes, require_stage
from senselab.utils.prov_bep028 import to_bep028_graph, write_bep028_files
from senselab.utils.prov_store import CHECKSUM_KEY, MTIME_KEY, SIZE_KEY, Activity, Entity, ProvStore, file_digest
from senselab.utils.subprocess_venv import record_venv_use

RUN_SUBDIR = "run"
STORE_FILE = "store.jsonl"
PROV_SUBDIR = "prov"
PROV_LABEL = "triage"
SLICES_SUBDIR = "slices"
CONSENSUS_TAXONOMY = "consensus_taxonomy"
CONSENSUS_TRANSCRIPT = "consensus_transcript"
REBRACKET = "rebracket"
WORD_SUPERSEDED = "word_superseded"
WITHDRAW_CLIPS = "withdraw_contradicted_clips"
CLIP_SPAN_SUPERSEDED = "clip_span_superseded"
CLIP_CONTEST_SUPERSEDED = "clip_contest_superseded"
QUALITY_REPORT_SUPERSEDED = "quality_report_superseded"
PRAAT_MEASUREMENT_SUPERSEDED = "praat_features_superseded"
DIARIZATION_MEASUREMENT_SUPERSEDED = "diarization_superseded"
ONOMATOPOEIC_TOKENS_KEY = "words.onomatopoeic_tokens"
ASR_MEASURE = "asr"

SOURCE_STREAM = "recording"
"""The stream QUALITY's clip spans were detected on, and the one it names its findings about."""

REFOLD_NODE = "REFOLD"
"""The node name a re-fold's own activities carry: the retirement and the marker."""

REPLAY_MARKER_STEP = "decisions_replayed"
"""The step of the marker activity a replay writes last, carrying its config hash and commit."""

REFOLD_MARKER_STEP = "verdict_refolded"
"""The step of the marker activity a re-fold writes last, carrying its config hash and commit."""

EXTEND_NODE = "EXTEND"
"""The node name of the record an extend driver adds when it writes into a run under another profile."""

PROFILE_CHANGE_STEP = "profile_change_allowed"
"""The step of that record: which driver wrote under which profile, and the profile the run's decisions were taken
under. It does not move :func:`decided_under`: an extend pass adds measurements and decides nothing."""

DECISION_SUPERSEDED = "decision_superseded"
"""The step of the activity retiring one decision a replay is about to make again."""

READING_CARRIED_STEP = "reading_carried_forward"
"""The step of the REVIEW activity that re-attaches a reading a replay retired to the replayed store."""

READING_SUPERSEDED_STEP = "reading_superseded"
"""The step retiring the replay's own unread annotation once a carried reading stands in its place."""

REVIEW_NONE = "none"
"""No answered reading stood before the replay, so there was nothing to keep."""

REVIEW_READ = "read"
"""The replay's own REVIEW answered, so the earlier reading was replaced by a new one."""

REVIEW_CARRIED = "carried"
"""The earlier reading read exactly what the replayed store holds, and was carried forward."""

REVIEW_NEEDS_REREAD = "needs_reread"
"""The earlier reading read something the replay changed, and the replay did not read it again."""

REVIEW_STATES = (REVIEW_NONE, REVIEW_READ, REVIEW_CARRIED, REVIEW_NEEDS_REREAD)

REVIEW_KEY = "review"
"""The replay marker parameter holding what became of the reading REVIEW held (one of :data:`REVIEW_STATES`), so a
run found already replayed reports the state its replay left; a marker written before 2026-11-14 records none."""

REVIEW_WHY_KEY = "review_why"
"""The replay marker parameter holding why the reading was not carried forward, or None."""

REPLAYED_NODES: tuple[str, ...] = tuple(
    node for node in GRAPH_ORDER[GRAPH_ORDER.index("BACKGROUND") :] if node != "COHORT"
)
"""The nodes a replay re-runs: the graph from BACKGROUND on, except COHORT. ADMIT, PREPROCESS and
SESSION are read off disk; SESSION is written beforehand by the corpus pass over each session
(``scripts/extend_session_floor.py``). COHORT's reading stands through a replay, so the replayed REDACT
reads it; ``scripts/extend_cohort.py apply`` afterwards rewrites the sessions whose facts moved."""

_DECISION_REASON = "the decision was replayed over this run's stored PREPROCESS output"
_READING_SUPERSEDED_REASON = "the reading carried forward from before the replay stands in its place"

_CLIP_SPAN_REASON = f"{CONTRADICTED_CLIP}: an unclipped sample is louder than this span's own level"
_CLIP_AMPLITUDE_REASON = "its per-span levels name clip spans withdrawn as contradicted"
_CLIP_CONTEST_REASON = "the clip span it contests was withdrawn; there is no span left to contest"
_QUALITY_REPORT_REASON = "it counts contests of clip spans that have since been withdrawn"
_WORD_REASON = "the token is in words.onomatopoeic_tokens; this reading spells it unbracketed"
_TRANSCRIPT_REASON = "its words were re-flagged against words.onomatopoeic_tokens"

OK = "ok"
"""A derivation that ran and wrote what it derives."""

ERROR = "error"
"""A row on which something failed before anything was written."""

ERRORED = "errored"
"""A row whose store was written although at least one node raised; the row names those nodes."""

SKIPPED = "skipped"
"""A row whose store was left exactly as it was found, every derivation having landed."""

PRESENT = "present"
"""The store already carries this derivation's output, so it was not recomputed."""

CURRENT = "current"
"""The store already holds this derivation's own answer; recomputing it moved nothing."""

REWRITTEN = "rewritten"
"""This derivation replaced a reading the store held, retiring the old one."""

ABSENT = "absent"
"""This derivation has nothing in the store to work from, or cannot apply to this recording.

The bare word is the first case; the second reads ``absent: <Class>: <message>``.
"""

UNAVAILABLE: tuple[type[BaseException], ...] = (
    AudioTooShortForAST,
    CrisperWhisperDecoderPositionsExceeded,
    F0RangeUnavailable,
    PpgsPosteriorgramUnavailable,
    SpanTooShortForYAMNet,
    SpeakerDiarizationUnavailable,
)
"""Every typed absence a derivation may raise: each says this recording has no such thing to derive.

:func:`attempt_derivation` records one under :data:`ABSENT` and never as a failure.
"""


@dataclass(frozen=True)
class DerivationOutcome:
    """What one derivation did to one store, and whether anything failed.

    Attributes:
        detail: What the slice log records under the derivation's own name — one of the outcome
            words above, ``absent: <reason>``, or the failure's class and message.
        failed: Whether this derivation failed; one that could not apply did not.
    """

    detail: str
    failed: bool


def attempt_derivation(call: Callable[[], str]) -> DerivationOutcome:
    """Run one derivation over a store, separating what cannot apply from what failed.

    Args:
        call: The derivation, already bound to its store and configuration, returning the outcome
            word to record for it.

    Returns:
        The outcome. A typed absence from :data:`UNAVAILABLE` is recorded under :data:`ABSENT` and
        is not a failure; any other ``OSError``, ``ValueError`` or ``LookupError`` is.
    """
    try:
        return DerivationOutcome(call(), failed=False)
    except UNAVAILABLE as error:
        return DerivationOutcome(f"{ABSENT}: {describe_exception(error)}", failed=False)
    except (OSError, ValueError, LookupError) as error:
        return DerivationOutcome(describe_exception(error), failed=True)


def add_config_arguments(parser: argparse.ArgumentParser, *, allow_profile_change: bool = False) -> None:
    """Add the configuration options every driver shares: ``--config`` and ``--profile``.

    Args:
        parser: The driver's parser.
        allow_profile_change: Also add ``--allow-profile-change`` (every driver that reads a finished run's store).
    """
    parser.add_argument("--config", type=Path, default=None, help="Partial YAML deep-merged over the packaged config")
    parser.add_argument(
        "--profile",
        default=None,
        help="The dataset profile the runs were made with: its directory, or senselab:<name> for one senselab ships",
    )
    if allow_profile_change:
        parser.add_argument(
            "--allow-profile-change",
            action="store_true",
            help="Accept a profile whose name, version or digest differs from a run's, and record the change",
        )


def driver_config(args: argparse.Namespace, *, require_values: bool = True, stage: str | None = None) -> TriageConfig:
    """The configuration a driver's :func:`add_config_arguments` options name.

    Args:
        args: The parsed options.
        require_values: Refuse, before anything runs, a profile that leaves a value a run needs empty
            (:func:`~senselab.audio.workflows.triage.dataset_profile.require_dataset_values`); False for a driver
            that reads no stage's values (the identity check).
        stage: The stage the driver writes, refused where the workflow leaves it off
            (:func:`~senselab.audio.workflows.triage.workflow.require_stage`).

    Returns:
        The configuration, with the profile active where one was named. Without ``--profile`` it is loaded with the
        profile already active in this process (:data:`~senselab.audio.workflows.triage.dataset_profile.ACTIVE`),
        none in a process that activated none.

    Raises:
        DatasetDataMissing: Where ``require_values`` and the profile lacks a value a run needs.
        ValueError: Where ``stage`` is off in the workflow.
    """
    config = load_triage_config(args.config, profile=ACTIVE if args.profile is None else args.profile)
    if stage is not None:
        require_stage(config.values, stage)
    if require_values:
        require_dataset_values(config.values)
    return config


WorkerConfig = tuple[str | None, str | None, str | None, str | None]
""":func:`activate_in_worker`'s arguments: ``(config override, profile directory, profile digest, config hash)``."""


def worker_arguments(args: argparse.Namespace, config: TriageConfig) -> WorkerConfig:
    """What a worker process needs to read the driver's configuration again: :func:`activate_in_worker`'s arguments.

    A spawned worker starts with no profile active and no run ``data`` section, so a pool's initializer loads the
    driver's configuration again, named explicitly: its override (which carries the run's ``data`` section), its
    profile's directory and digest, and its ``config_hash``.

    Args:
        args: The parsed :func:`add_config_arguments` options.
        config: The configuration :func:`driver_config` returned.

    Returns:
        :func:`config_for_workers` of the driver's override and configuration.
    """
    return config_for_workers(args.config, config)


def config_for_workers(override: str | Path | None, config: TriageConfig) -> WorkerConfig:
    """:func:`activate_in_worker`'s arguments for the parent's configuration and the override it was loaded with.

    Every process pool that runs triage work passes these as its initializer's arguments, so each worker loads the
    parent's configuration, its profile and its run ``data`` section, and checks that it got the same one.

    Args:
        override: The config override the parent loaded ``config`` with, or None.
        config: The parent's configuration.

    Returns:
        ``(config override, profile directory, profile digest, config hash)``; the override and the profile's fields
        are None where the parent had none.
    """
    profile = config.profile
    return (
        None if override is None else str(override),
        None if profile is None else str(profile.root),
        None if profile is None else profile.digest,
        config.config_hash,
    )


def pool_initargs(given: WorkerConfig | None = None) -> WorkerConfig:
    """The arguments a process pool hands :func:`activate_in_worker`.

    Args:
        given: The driver's :func:`worker_arguments`, or :func:`config_for_workers`; None hands each worker the
            profile active in this process, with no config override and no configuration hash to compare.

    Returns:
        ``given``, or the active profile's directory and digest.

    Raises:
        ValueError: If ``given`` is None and this process's configuration carries a run ``data`` section
            (:func:`~senselab.audio.workflows.triage.dataset_profile.run_data`), which the active profile alone
            does not hand over: pass :func:`config_for_workers` of the override and configuration instead.
    """
    if given is not None:
        return given
    held = run_data()
    if held:
        raise ValueError(
            f"this process's configuration carries a run data section ({', '.join(sorted(held))}) that the active "
            "profile alone does not hand a worker; pass config_for_workers(override, config) (or the driver's "
            "worker_arguments) to the pool instead"
        )
    profile = active_profile()
    return (None, None if profile is None else str(profile.root), None if profile is None else profile.digest, None)


_WORKER_FAILURE: str | None = None


def activate_in_worker(
    override: str | None, profile: str | None, digest: str | None = None, config_hash: str | None = None
) -> None:
    """A pool initializer: load in this worker the parent's configuration, activating its profile and run data.

    The worker loads the override and the profile it is handed (no profile where ``profile`` is None, whatever the
    process inherited), which sets the run's ``data`` section from the override, and refuses a profile whose digest
    is not the parent's, or a configuration whose hash is not: the files changed after the parent loaded them. It
    never raises (a pool whose initializer raises starts a new worker for ever); a failure is held for
    :func:`worker_failure`, which every task the worker runs reports.

    Args:
        override: The parent's config override, or None.
        profile: The profile directory the parent activated, or None.
        digest: The parent's profile digest; None skips that comparison.
        config_hash: The parent's ``config_hash``; None skips that comparison.
    """
    global _WORKER_FAILURE
    try:
        if active_profile() is not None:
            deactivate_profile()
        config = load_triage_config(override, profile=profile)
        if digest is not None and (config.profile is None or config.profile.digest != digest):
            got = None if config.profile is None else config.profile.digest
            raise RuntimeError(f"the profile at {profile} has digest {got}, not the parent's {digest}")
        if config_hash is not None and config.config_hash != config_hash:
            raise RuntimeError(
                f"the configuration (override {override}, profile {profile}) has hash {config.config_hash}, not the "
                f"parent's {config_hash}"
            )
    except Exception as error:  # noqa: BLE001 -- held, and every task this worker runs reports it
        _WORKER_FAILURE = f"the worker could not load the parent's configuration: {type(error).__name__}: {error}"


def worker_failure() -> str | None:
    """Why :func:`activate_in_worker` failed in this process, or None where it did not (or was not run)."""
    return _WORKER_FAILURE


def read_manifest(path: Path, *, required: Sequence[str] = ("stem",)) -> list[dict[str, Any]]:
    """Read a corpus manifest into rows.

    Args:
        path: The JSONL file, one object per line.
        required: Keys every row must carry a truthy value for.

    Returns:
        One dict per non-blank line, in file order.

    Raises:
        ValueError: If a line is not a JSON object, or is missing one of ``required``.
    """
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{number} is not a JSON object")
            missing = [key for key in required if not payload.get(key)]
            if missing:
                raise ValueError(f"{path}:{number} carries no {' or '.join(missing)}")
            rows.append(payload)
    return rows


def take_slice(rows: Sequence[dict[str, Any]], index: int, count: int) -> list[dict[str, Any]]:
    """The stride of a manifest one array task owns.

    Args:
        rows: Every manifest row.
        index: This task's 0-based index.
        count: How many tasks the array has.

    Returns:
        ``rows[index::count]``.

    Raises:
        ValueError: If ``count`` is not positive, or ``index`` is outside it.
    """
    if count < 1:
        raise ValueError(f"--slice-count must be at least 1, got {count}")
    if not 0 <= index < count:
        raise ValueError(f"--slice-index must be in [0, {count}), got {index}")
    return list(rows[index::count])


def _duration(seconds: float) -> str:
    """A short human duration: ``45s``, ``12m``, ``3h05m``."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}h{rest // 60:02d}m"


class SliceLog:
    """One array task's row log, written a row at a time, with a progress line per row.

    The file is opened for writing when the slice starts, so a resubmitted slice begins an empty
    log: every row it owns is processed again, a finished one coming back ``present``, and the log
    ends as one record per row of this run. Each record is flushed and fsynced as it lands, so a
    running or crashed slice's finished rows are on disk.
    """

    def __init__(self, path: Path, *, slice_index: int, slice_count: int, total: int, workers: int = 1) -> None:
        """Open the log and truncate it.

        Args:
            path: The ``.jsonl`` row log.
            slice_index: This task's 0-based index, for the progress line.
            slice_count: How many tasks the array has.
            total: How many rows this task owns.
            workers: How many rows run at once, for the remaining-time estimate.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._prefix = f"[slice {slice_index}/{slice_count}]"
        self._total = total
        self._workers = max(1, workers)
        self._seconds: list[float] = []
        self._lock = threading.Lock()
        self._handle = path.open("w", encoding="utf-8")

    def add(self, record: dict[str, Any], seconds: float) -> None:
        """Append one row's record and print where the slice stands.

        Args:
            record: The row's outcome record.
            seconds: How long the row took.
        """
        with self._lock:
            self._handle.write(json.dumps(record, sort_keys=True) + "\n")
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._seconds.append(seconds)
            done = len(self._seconds)
            median = statistics.median(self._seconds)
            eta = _duration(median * (self._total - done) / self._workers)
            print(
                f"{self._prefix} {done}/{self._total} {record.get('status')} {seconds:.1f}s "
                f"(median {median:.1f}s, eta {eta})",
                flush=True,
            )

    def close(self) -> None:
        """Close the file."""
        self._handle.close()


def logged(
    rows: Sequence[dict[str, Any]],
    one: Callable[[dict[str, Any]], dict[str, Any]],
    log: SliceLog | None,
    *,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Run ``one`` over each row, appending each outcome to ``log`` as it lands.

    Args:
        rows: The rows this task owns. Each row is handed to exactly one call of ``one``.
        one: Produces one row's outcome record; called from ``workers`` threads at once when
            ``workers`` is above 1.
        log: Where each record is appended, in the order rows finish, or None to only collect them.
        workers: How many rows run at once.

    Returns:
        One outcome record per row, in the order of ``rows``.

    Raises:
        Exception: Whatever ``one`` raised; rows not yet started are not run.
    """

    def timed(row: dict[str, Any]) -> tuple[dict[str, Any], float]:
        started = time.monotonic()
        return one(row), time.monotonic() - started

    if workers <= 1:
        out: list[dict[str, Any]] = []
        for row in rows:
            record, seconds = timed(row)
            out.append(record)
            if log is not None:
                log.add(record, seconds)
        return out
    held: list[dict[str, Any] | None] = [None] * len(rows)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(timed, row): index for index, row in enumerate(rows)}
        for future in as_completed(futures):
            record, seconds = future.result()
            held[futures[future]] = record
            if log is not None:
                log.add(record, seconds)
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return [record for record in held if record is not None]


def batches(rows: Sequence[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Split rows into fixed-size batches, the last one as short as it needs to be.

    Args:
        rows: The rows to split.
        size: Rows per batch.

    Yields:
        Each batch, in order.

    Raises:
        ValueError: If ``size`` is not positive.
    """
    if size < 1:
        raise ValueError(f"--batch-size must be at least 1, got {size}")
    for start in range(0, len(rows), size):
        yield list(rows[start : start + size])


def run_root_of(stream_path: Path) -> Path:
    """The run root holding one recording's store, from the path of a stream inside it.

    Args:
        stream_path: ``<run_root>/run/streams/<stream>``.

    Returns:
        ``<run_root>``.

    Raises:
        ValueError: If the path is not that shape.
    """
    parents = stream_path.parents
    if len(parents) < 3 or parents[0].name != "streams" or parents[1].name != RUN_SUBDIR:
        raise ValueError(f"{stream_path} is not <run_root>/{RUN_SUBDIR}/streams/<stream>; no run root to extend")
    return parents[2]


def read_store(run_root: Path, *, run_id: str | None = None) -> ProvStore:
    """Read one run's store, by default under the run's own id so re-derived ids match the run's.

    Args:
        run_root: The run root.
        run_id: The id to read under. Defaults to the run root's own name. A replay passes
            :func:`replay_run_id` so that what it writes takes ids of its own.

    Returns:
        The store.

    Raises:
        FileNotFoundError: If the run holds no store.
    """
    store_path = run_root / RUN_SUBDIR / STORE_FILE
    if not store_path.is_file():
        raise FileNotFoundError(f"no store at {store_path}")
    return ProvStore.read_jsonl(store_path, run_id=run_id if run_id is not None else run_root.name)


def write_store(store: ProvStore, run_root: Path) -> Path:
    """Replace one run's store atomically, so a killed task never leaves a truncated one.

    Args:
        store: The merged store.
        run_root: The run root.

    Returns:
        The store's path.
    """
    store_path = run_root / RUN_SUBDIR / STORE_FILE
    partial = store_path.with_suffix(store_path.suffix + ".partial")
    store.write_jsonl(partial)
    partial.replace(store_path)
    return store_path


def export_prov(store: ProvStore, run_root: Path) -> list[Path]:
    """Re-export the BEP028 files from the merged store, so ``prov/`` agrees with it.

    Args:
        store: The merged store.
        run_root: The run root ``prov/`` is a directory of.

    Returns:
        The files written.
    """
    graph = to_bep028_graph(store, label=PROV_LABEL)
    return write_bep028_files(graph, run_root / PROV_SUBDIR, label=PROV_LABEL)


def supersede(store: ProvStore, entity_id: str, *, node: str, step: str, reason: str, software: str) -> str:
    """Retire one entity in favour of a replacement already written beside it.

    The store is append-only, so the record is not removed but marked ``wasInvalidatedBy`` an
    activity of its own — what ``live_entities`` and ``find_measurement`` filter on — separate from
    the activity that generated the replacement.

    Args:
        store: The provenance store.
        entity_id: The entity no longer to be read as what it was.
        node: The node whose output is being retired.
        step: The step name the retirement goes under.
        reason: Why the record is no longer current.
        software: The agent answerable for the retirement.

    Returns:
        The invalidating activity's id.
    """
    activity = store.activity(node=node, step=step, parameters={"superseded": entity_id, "reason": reason})
    store.was_associated_with(activity, software)
    store.used(activity, entity_id)
    store.was_invalidated_by(entity_id, activity)
    return activity


def rewrite_consensus_taxonomy(store: ProvStore, config: TriageConfig) -> str | None:
    """Recompute ``consensus_taxonomy`` from the stored per-span scores, retiring the older reading.

    Consolidates ``span_yamnet`` and ``span_hear``'s stored ``raw_scores``, so no model runs. A
    store already current is recognised by the recomputed entity id matching the stored one, and a
    store carrying no ``consensus_taxonomy`` at all is left alone rather than given one.

    Args:
        store: The finished run's store, read under the run's own id.
        config: The triage configuration, read for the consolidation floor and the ontology profile.

    Returns:
        The measurement's id when this call retired an older reading, or None when the store
        carries no ``consensus_taxonomy``, or already carries this exact consolidation.

    Raises:
        ValueError: If the configured classifier-ontology profile fails validation.
    """
    before = find_measurement(store, CONSENSUS_TAXONOMY)
    if before is None:
        return None
    software = software_agent(store)
    written, _, _ = _write_consensus_taxonomy(store, config, software)
    if not written:
        return None
    [after] = written
    if before.id == after:
        return None
    supersede(
        store,
        before.id,
        node=TAXONOMY_NODE,
        step=f"{CONSENSUS_TAXONOMY}_superseded",
        reason="consolidated by label string; the classifiers are merged on AudioSet node identity",
        software=software,
    )
    return after


def rebracket_words(store: ProvStore, config: TriageConfig) -> str | None:
    """Re-flag one finished run's consensus words against the vocabulary, retiring the old reading.

    :func:`~senselab.audio.workflows.triage.consensus.rebracket` re-evaluates ``bracketed_form``
    over each stored word's verbatim readings; nothing is re-aligned and no timing moves. A word
    that reads back unchanged keeps its id and stays live; one whose surface or flag moved is a new
    entity derived from the old one, and the old one is retired, as is the
    ``consensus_transcript`` listing them, rewritten with the new ids.

    The spans the ASR proposer contributed are not recomputed; the ``rebracket`` measurement names
    them and records that they were not.

    Args:
        store: The finished run's store, read under the run's own id.
        config: The triage configuration, read for ``words.onomatopoeic_tokens``.

    Returns:
        The rewritten transcript's id, or None when the store carries no ``consensus_transcript``
        or no word's reading moved.

    Raises:
        ValueError: If a word carries no extent, if its attributes are not the set this writer
            emits, or if a column does not read back as the alignment recorded it.
    """
    consensus = find_measurement(store, CONSENSUS_TRANSCRIPT)
    if consensus is None:
        return None
    onomatopoeic = {vocabulary_key(str(token)) for token in (config.get(ONOMATOPOEIC_TOKENS_KEY) or [])}
    n_sources = int(consensus.attributes["n_sources"])
    stored = [store.get_entity(str(word_id)) for word_id in consensus.attributes["word_ids"]]
    stored = [entity for entity in stored if not store.is_invalidated(entity.id)]
    reread: list[Rebracketed] = []
    for entity in stored:
        if entity.extent is None:
            raise ValueError(f"word {entity.id} carries no extent; it was not written by this graph")
        result = rebracket(
            word_from_attributes(entity.attributes, entity.extent), onomatopoeic=onomatopoeic, n_sources=n_sources
        )
        if set(word_attributes(result.word)) != set(entity.attributes):
            raise ValueError(
                f"word {entity.id} carries {sorted(entity.attributes)}, not "
                f"{sorted(word_attributes(result.word))}; re-flagging would rewrite fields this pass never read"
            )
        reread.append(result)
    moved = {entity.id for entity, result in zip(stored, reread) if word_attributes(result.word) != entity.attributes}
    if not moved:
        return None

    software = software_agent(store)
    activity = store.activity(
        node=PREPROCESS_NODE, step=REBRACKET, parameters={ONOMATOPOEIC_TOKENS_KEY: sorted(onomatopoeic)}
    )
    store.was_associated_with(activity, software)
    store.used(activity, consensus.id)
    word_ids: list[str] = []
    for entity, result in zip(stored, reread):
        if entity.id not in moved:
            word_ids.append(entity.id)
            continue
        word_id = store.entity(prov_type="word", extent=entity.extent, attributes=word_attributes(result.word))
        store.was_generated_by(word_id, activity)
        store.was_attributed_to(word_id, software)
        store.was_derived_from(word_id, entity.id)
        supersede(store, entity.id, node=PREPROCESS_NODE, step=WORD_SUPERSEDED, reason=_WORD_REASON, software=software)
        word_ids.append(word_id)

    words = [result.word for result in reread]
    signal = str(consensus.attributes["signal"])
    written = write_measurement(
        store,
        activity,
        software,
        name=CONSENSUS_TRANSCRIPT,
        signal=signal,
        attributes={
            **consensus.attributes,
            "word_ids": word_ids,
            "text": render_transcript(words, strong=("", "")),
            "bracket_overrides_n": sum(result.bracket_overrides for result in reread),
        },
        derived_from=(consensus.id,),
        extent=consensus.extent,
    )
    supersede(
        store,
        consensus.id,
        node=PREPROCESS_NODE,
        step=f"{CONSENSUS_TRANSCRIPT}_superseded",
        reason=_TRANSCRIPT_REASON,
        software=software,
    )
    write_measurement(
        store,
        activity,
        software,
        name=REBRACKET,
        signal=signal,
        attributes={
            "n_words": len(stored),
            "n_rebracketed": len(moved),
            "n_lexical_before": sum(1 for entity in stored if not entity.attributes["bracketed"]),
            "n_lexical_after": sum(1 for word in words if not word.bracketed),
            "superseded_consensus_transcript": consensus.id,
            "asr_proposed_span_ids": [
                span.id for span in live_entities(store, "span") if span.attributes.get("measure") == ASR_MEASURE
            ],
            "asr_proposed_spans_recomputed": False,
        },
        derived_from=(written,),
    )
    return written


def replay_run_id(run_root: Path, config_hash: str, commit: str | None = None, *, earlier_passes: int = 0) -> str:
    """The run id a replay of this run under this configuration and code writes its own records under.

    A store's ids are content hashes over the run id, so a replay run again under the same configuration and
    revision would give a record it recomputes unchanged the id of the one it has just retired, and the record
    would stay retired. Each later pass over a store therefore writes under an id of its own.

    Args:
        run_root: The finished run root.
        config_hash: The replaying configuration's hash.
        commit: The replaying code revision, or None where none is recorded.
        earlier_passes: How many replays the store already records (:func:`replay_passes`). The first pass's id
            carries no pass number, so it is what it was before passes were numbered.

    Returns:
        The run id, distinct from the run root's own name, from any other configuration's or revision's, and
        from any other pass's over the same store.
    """
    suffix = "" if commit is None else f"-{commit[:12]}"
    numbered = f"-pass{earlier_passes + 1}" if earlier_passes > 0 else ""
    return f"{run_root.name}+replay-{config_hash}{suffix}{numbered}"


def replay_passes(store: ProvStore) -> int:
    """How many replays a store records: its replay markers, whatever configuration or revision wrote them.

    Args:
        store: The run's store.

    Returns:
        The count, 0 for a run never replayed.
    """
    return sum(
        1 for activity in store.activities() if (activity.node, activity.step) == (REPLAY_NODE, REPLAY_MARKER_STEP)
    )


CORPUS_INPUTS = (SESSION_FLOOR, COHORT_READING)
"""The readings corpus passes write (``extend_session_floor``, ``extend_cohort``) that a replay folds."""

CORPUS_INPUTS_KEY = "corpus_inputs"
"""The marker parameter recording :func:`corpus_inputs_digest` as the replay left the store."""


def corpus_inputs_digest(store: ProvStore) -> str:
    """A fingerprint of the corpus-pass readings a replay folds: the live session floor and cohort readings.

    Args:
        store: The run's store.

    Returns:
        The sha256 over each live reading's name, attributes and extent, in a fixed order.
    """
    rows = sorted(
        json.dumps({"attributes": entity.attributes, "extent": entity.extent}, sort_keys=True, default=str)
        for entity in live_entities(store, "measurement")
        if entity.attributes.get("name") in CORPUS_INPUTS
    )
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def find_replay_marker(
    store: ProvStore,
    config_hash: str | Collection[str],
    commit: str | None = None,
    hint_digest: str | None = None,
    *,
    corpus_inputs: str | None = None,
) -> str | None:
    """The marker a replay under this configuration, code, hint and corpus readings already wrote, if any.

    Args:
        store: The run's store.
        config_hash: The replaying configuration's hash, or every hash it may be recorded under
            (:attr:`~senselab.audio.workflows.triage.config.TriageConfig.config_hashes`).
        commit: The replaying code revision. None matches a marker of any revision.
        hint_digest: The replaying hint's digest
            (:func:`~senselab.audio.workflows.triage.hint_record.hint_digest`). None matches a marker of any
            hint; a marker that records no hint digest matches only None.
        corpus_inputs: :func:`corpus_inputs_digest` of the store now. Where given, a marker matches only if it
            recorded the same, so a replay after ``extend_session_floor`` or ``extend_cohort`` reran replays again;
            a marker from before plan step 9 recorded none and does not match (it is replayed once more). None
            does not compare them.

    Returns:
        The marker activity's id (the one that ended last, where several match), or None when this store has not
        been replayed under all of them.
    """
    hashes = {config_hash} if isinstance(config_hash, str) else set(config_hash)
    for activity in reversed(_markers_by_end(store)):
        if activity.node != REPLAY_NODE or activity.step != REPLAY_MARKER_STEP:
            continue
        if activity.parameters.get("config_hash") not in hashes:
            continue
        if commit is not None and activity.parameters.get("commit") != commit:
            continue
        if corpus_inputs is not None and activity.parameters.get(CORPUS_INPUTS_KEY) != corpus_inputs:
            continue
        if hint_digest is None or activity.parameters.get("hint_digest") == hint_digest:
            return activity.id
    return None


def live_decisions(store: ProvStore, nodes: Sequence[str] = REPLAYED_NODES) -> list[str]:
    """Every live entity one of the named nodes generated.

    Args:
        store: The run's store.
        nodes: The nodes whose entities to collect. Defaults to every replayed node.

    Returns:
        The entity ids, in the store's own order.
    """
    wanted = set(nodes)
    found: list[str] = []
    for entity in store.entities():
        if store.is_invalidated(entity.id):
            continue
        activity_id = store.generated_by(entity.id)
        if activity_id is None:
            continue
        try:
            node = store.get_activity(activity_id).node
        except KeyError:
            continue
        if node in wanted:
            found.append(entity.id)
    return found


def retire_decisions(store: ProvStore, entity_ids: Sequence[str], *, software: str) -> list[str]:
    """Retire each decision a replay is about to supersede.

    Args:
        store: The run's store.
        entity_ids: The entities to retire, as :func:`live_decisions` found them.
        software: The software agent's id.

    Returns:
        The invalidating activities' ids.
    """
    return [
        supersede(
            store,
            entity_id,
            node=REPLAY_NODE,
            step=DECISION_SUPERSEDED,
            reason=_DECISION_REASON,
            software=software,
        )
        for entity_id in entity_ids
    ]


@dataclass(frozen=True)
class ReplayOutcome:
    """What one replay did to one finished run.

    Attributes:
        retired: How many live decisions the replay superseded.
        states: The run state of each replayed node, keyed by node name.
        errors: The nodes that raised and what they raised, keyed by node name.
        released: REDACT's released pair, empty unless it cleared one.
        summary: REPORT's products, empty when REPORT itself raised.
        marker: The marker activity's id.
        review: What became of the reading REVIEW held before the replay, one of :data:`REVIEW_STATES`.
        review_why: Why a reading could not be carried forward, or None.
        identity_change: ``{from, to}``, the identity attributes the replay recorded anew, as the marker records
            them; None where it left the identity as it stood.
    """

    retired: int
    states: dict[str, str]
    errors: dict[str, str]
    released: dict[str, Path]
    summary: dict[str, Path]
    marker: str
    review: str = REVIEW_NONE
    review_why: str | None = None
    identity_change: dict[str, Any] | None = None


def _hints_module(directory: Path) -> Any:  # noqa: ANN401 -- a dataset's own module
    spec = importlib.util.spec_from_file_location("extend_hints", directory / "hints.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"no importable hints.py in {directory}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_hint_builder(directory: Path) -> Callable[[Path], Any]:
    """The hint populator from a directory holding ``hints.py``.

    Args:
        directory: The directory holding ``hints.py``.

    Returns:
        Its ``build_hint``, called with the recording's path.

    Raises:
        FileNotFoundError: If the directory holds no importable ``hints.py``.
    """
    builder: Callable[[Path], Any] = _hints_module(directory).build_hint
    return builder


NAME_READER = "identity_from_name"
"""The function a dataset's ``hints.py`` may expose that reads a recording's identity off its file stem."""


def load_hints(directory: Path) -> tuple[Callable[[Path], Any], Callable[[str], RecordingIdentity] | None]:
    """A dataset's ``hints.py``, run once: its hint populator and its file-name reader.

    Args:
        directory: The directory holding ``hints.py``.

    Returns:
        Its ``build_hint``, and its :data:`NAME_READER` (called with a file stem) or None where it exposes none;
        senselab reads no file name itself.

    Raises:
        FileNotFoundError: If the directory holds no importable ``hints.py``.
    """
    module = _hints_module(directory)
    builder: Callable[[Path], Any] = module.build_hint
    reader: Callable[[str], RecordingIdentity] | None = getattr(module, NAME_READER, None)
    return builder, reader


def source_of(run_root: Path) -> Path:
    """The recording a finished run was over, from its own ``run.json``.

    Args:
        run_root: The run root.

    Returns:
        The recording's path.

    Raises:
        FileNotFoundError: If the run holds no log.
        ValueError: If the log names no source.
    """
    log_path = run_root / RUN_SUBDIR / LOG_FILE
    if not log_path.is_file():
        raise FileNotFoundError(f"no run log at {log_path}")
    source = json.loads(log_path.read_text()).get("source")
    if not source:
        raise ValueError(f"{log_path} names no source")
    return Path(str(source))


REFUSED = "refused"
"""A row whose recorded inputs say this replay or re-fold is almost certainly a mistake; nothing was written."""

AUDIO_VERIFIED = "verified"
AUDIO_STAT_MATCHED = "stat_matched"
AUDIO_UNVERIFIED = "unverified"
AUDIO_UNRECORDED = "unrecorded"
"""Whether the recording was re-hashed and its digest matched ADMIT's, was not re-hashed because its size and
modification time matched ADMIT's record, could not be read, or has no digest recorded."""

HINT_GIVEN = "given"
HINT_RECORDED = "recorded"
HINT_NONE = "none"
"""Where the hint a replay ran with came from."""

IDENTITY_SUPERSEDED_STEP = "identity_superseded"
STIMULUS_SUPERSEDED_STEP = "stimulus_alignment_superseded"
_IDENTITY_REASON = (
    "the replay's hint, or the task list the replay reads it against, differs from the one this record holds"
)
_STIMULUS_REASON = "the expected speech it was aligned against differs from the replay's hint"
_NO_STIMULUS_REASON = "the replay's hint declares no expected speech to align against"


class ReplayRefused(ValueError):
    """A replay or re-fold its run's recorded inputs refuse; the message says why and what to pass."""


def require_recorded_identity(store: ProvStore, run_root: Path) -> None:
    """Refuse a corpus pass over a run that records no identity: replay it first, which records one.

    A store written before ADMIT recorded identity names no task, and triage reads none off its file name (plan step
    6a), so every stage a pass runs would read the task as unknown. Replay is the one driver that runs over such a
    store, because it records the identity from the dataset's hint before anything reads it.

    Args:
        store: The run's store.
        run_root: The run root, for the message.

    Raises:
        ReplayRefused: If the store records no identity.
    """
    if recorded_identity(store) is None:
        raise ReplayRefused(
            f"the run at {run_root} records no identity (written before ADMIT recorded one): replay it first "
            "(scripts/extend_replay_decisions.py with the dataset's --hints), which records one"
        )


IDENTITY_GUARDED_FIELDS = ("participant", "session")
"""The recorded identity fields a replay's hint may not move without ``allow_identity_change``; a task may move."""


def replayed_identity(
    hint: AudioHints | None,
    recorded: RecordingIdentity | None,
    *,
    stem: str | None = None,
    corpus_path: str | None = None,
) -> RecordingIdentity:
    """The identity a replay leaves a run with: the hint's, keeping each guarded field the hint does not declare.

    Args:
        hint: The hint the replay runs with.
        recorded: The identity the run records, or None.
        stem: As :func:`~senselab.audio.workflows.triage.identity.identity_of`.
        corpus_path: As :func:`~senselab.audio.workflows.triage.identity.identity_of`.

    Returns:
        The hint's identity, with the recorded participant and session (and their sources) where the hint
        declares none.
    """
    declared = identity_of(hint, stem=stem, corpus_path=corpus_path)
    if recorded is None:
        return declared
    kept = {name: getattr(recorded, name) for name in IDENTITY_GUARDED_FIELDS if getattr(declared, name) is None}
    kept = {name: value for name, value in kept.items() if value is not None}
    if not kept:
        return declared
    sources = dict(declared.sources)
    sources.update({name: recorded.sources[name] for name in kept if name in recorded.sources})
    return replace(declared, sources=sources, **kept)


class IdentityChangeRefused(ReplayRefused):
    """A replay whose hint names another participant or session than the run records.

    Attributes:
        change: ``{field: {from, to}}`` for each of :data:`IDENTITY_GUARDED_FIELDS` the hint moves.
    """

    def __init__(self, message: str, change: dict[str, dict[str, str | None]]) -> None:
        """Build the refusal.

        Args:
            message: Why the replay is refused.
            change: What the hint would move.
        """
        super().__init__(message)
        self.change = change


class StaleManifestRow(ReplayRefused):
    """A manifest row whose identity is not the one its run records; the whole group it joined is refused."""


class ProfileChangeRefused(ReplayRefused):
    """A pass whose profile is not the one the run's decisions were taken under, without ``--allow-profile-change``.

    Attributes:
        change: ``{"recorded": ..., "now": ...}``, each the profile's name, version and digest (``now`` None where the
            pass has no profile).
        fields: Which of ``name``, ``version`` and ``digest`` differ.
    """

    def __init__(self, message: str, change: dict[str, Any], fields: list[str]) -> None:
        """Build the refusal.

        Args:
            message: Why the pass is refused.
            change: The recorded profile and the current one.
            fields: Which of them differ.
        """
        super().__init__(message)
        self.change = change
        self.fields = fields


@dataclass(frozen=True)
class ReplayInputs:
    """What a replay or re-fold checked against the run's record, and the hint it runs with.

    Attributes:
        hint: The hint the pass runs with.
        hint_from: :data:`HINT_GIVEN`, :data:`HINT_RECORDED` or :data:`HINT_NONE`.
        changed: The hint fields that differ from the recorded hint (``metadata.<key>`` for metadata);
            ``[]`` when none, None when the store records no hint.
        audio: :data:`AUDIO_VERIFIED`, :data:`AUDIO_STAT_MATCHED`, :data:`AUDIO_UNVERIFIED` or
            :data:`AUDIO_UNRECORDED`.
        profile: The profile (name, version, digest) the decisions were last taken under (:func:`decided_under`)
            and the current one, when they differ, else None.
    """

    hint: AudioHints | None
    hint_from: str
    changed: list[str] | None
    audio: str
    profile: dict[str, Any] | None = None

    @property
    def hint_moved(self) -> bool:
        """Whether the hint differs from the record, or there was no record to compare with."""
        return self.changed is None or bool(self.changed)

    def marker_parameters(self) -> dict[str, Any]:
        """The fields the marker records about the inputs."""
        return {
            "hint_digest": hint_digest(self.hint),
            "hint_from": self.hint_from,
            "hint_changed": self.changed,
            "audio": self.audio,
            "profile_change": self.profile,
        }


def _run_log(run_root: Path) -> dict[str, Any]:
    log_path = run_root / RUN_SUBDIR / LOG_FILE
    return json.loads(log_path.read_text()) if log_path.is_file() else {}


def _profile_fields(profile: Any) -> dict[str, Any] | None:  # noqa: ANN401 -- a DatasetProfile or a run.json mapping
    if profile is None:
        return None
    if isinstance(profile, Mapping):
        return {key: profile.get(key) for key in ("name", "version", "digest")}
    return {"name": profile.name, "version": profile.version, "digest": profile.digest}


def _same_profile(recorded: Mapping[str, Any] | None, profile: DatasetProfile | None) -> bool:
    """Whether a recorded profile (name, version, digest) is the one now in use, its files unchanged.

    A digest recorded before 2026-11-14 hashed every byte; it still names the profile while its files are unchanged
    (:func:`~senselab.audio.workflows.triage.dataset_profile.recorded_digest_matches`).
    """
    if recorded is None or profile is None:
        return recorded is None and profile is None
    return (recorded.get("name"), recorded.get("version")) == (
        profile.name,
        profile.version,
    ) and recorded_digest_matches(recorded.get("digest"), profile)


def _changed_profile_fields(recorded: Mapping[str, Any], profile: DatasetProfile | None) -> list[str]:
    """Which of a recorded profile's name, version and digest the current profile does not match."""
    if profile is None:
        return ["name", "version", "digest"]
    changed = [key for key in ("name", "version") if recorded.get(key) != getattr(profile, key)]
    if not recorded_digest_matches(recorded.get("digest"), profile):
        changed.append("digest")
    return changed


def _describe_profile(fields: Mapping[str, Any] | None) -> str:
    if fields is None:
        return "no profile"
    return f"{fields.get('name')!r} version {fields.get('version')!r} (digest {fields.get('digest')})"


def _check_recording_and_profile(
    store: ProvStore,
    attributes: Mapping[str, Any],
    log: Mapping[str, Any],
    config: TriageConfig | None,
    *,
    allow_profile_change: bool,
    source: Path | None,
    hash_always: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Checks 2 and 3 of :func:`check_replay_inputs`: the recording's digest and the profile.

    The profile compared is the one the store's live decisions were last taken under (:func:`decided_under`): the
    run's, or the latest replay or re-fold marker's.

    Args:
        store: The run's store.
        attributes: What ADMIT recorded.
        log: The run's ``run.json``.
        config: The configuration now in use; None checks the recording alone.
        allow_profile_change: Accept a profile whose name, version or digest differs from the run's; the change is
            returned for the caller to record.
        source: The recording to re-hash; None reads the one ``run.json`` names.
        hash_always: Re-hash the recording even where its size and modification time match ADMIT's record.

    Returns:
        The audio state and the profile change, or None where the profile did not change.

    :data:`AUDIO_VERIFIED` means the recording's digest matched ADMIT's. Without ``hash_always``, a recording whose
    size and modification time match ADMIT's record is not re-hashed and is :data:`AUDIO_STAT_MATCHED`; any other is
    hashed.

    A profile is the same when its name and version match and its digest matches the recorded one
    (:func:`_same_profile`). A run that records no profile is compared with nothing.

    Raises:
        ReplayRefused: On a differing recording.
        ProfileChangeRefused: On a profile whose name, version or digest differs, without ``allow_profile_change``.
    """
    recorded_digest = attributes.get(CHECKSUM_KEY)
    audio = AUDIO_UNRECORDED
    if recorded_digest:
        recording = source if source is not None else Path(str(log.get("source") or ""))
        stat = recording.stat() if recording.is_file() else None
        stat_matched = (
            not hash_always
            and stat is not None
            and attributes.get(SIZE_KEY) == stat.st_size
            and attributes.get(MTIME_KEY) == stat.st_mtime_ns
        )
        now = None if stat_matched or stat is None else file_digest(recording)[0]
        if stat_matched:
            audio = AUDIO_STAT_MATCHED
        elif now is None:
            audio = AUDIO_UNVERIFIED
        elif now != recorded_digest:
            raise ReplayRefused(
                f"{recording} is not the recording this run admitted: its digest differs from the record"
            )
        else:
            audio = AUDIO_VERIFIED
    if config is None:
        return audio, None
    recorded_profile = decided_under(store, log)[0]
    current_profile = _profile_fields(config.profile)
    if recorded_profile is None or _same_profile(recorded_profile, config.profile):
        return audio, None
    profile = {"recorded": recorded_profile, "now": current_profile}
    if not allow_profile_change:
        fields = _changed_profile_fields(recorded_profile, config.profile)
        raise ProfileChangeRefused(
            f"this run's decisions were taken under profile {_describe_profile(recorded_profile)} and this pass has "
            f"{_describe_profile(current_profile)} ({', '.join(fields)} differ); pass the run's profile with "
            "--profile, or --allow-profile-change to go ahead and record the change",
            profile,
            fields,
        )
    return audio, profile


def check_run_inputs(
    store: ProvStore,
    run_root: Path,
    config: TriageConfig | None,
    *,
    source: Path | None = None,
    allow_profile_change: bool = False,
    hash_always: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Checks 2 and 3 of :func:`check_replay_inputs` alone: the recording and the profile, not the hint.

    Args:
        store: The run's store.
        run_root: The finished run root, read for ``run.json``.
        config: The configuration now in use; None checks the recording alone.
        source: The recording to re-hash; None reads the one ``run.json`` names.
        allow_profile_change: Accept a profile whose name, version or digest differs from the run's.
        hash_always: Re-hash even where size and modification time match (:func:`_check_recording_and_profile`).

    Returns:
        The audio state and the profile change, or None where the profile did not change.

    Raises:
        ReplayRefused: As :func:`check_replay_inputs`, checks 2 and 3.
    """
    record = admit_record(store)
    return _check_recording_and_profile(
        store,
        record[0] if record is not None else {},
        _run_log(run_root),
        config,
        allow_profile_change=allow_profile_change,
        source=source,
        hash_always=hash_always,
    )


def read_checked_store(
    run_root: Path,
    config: TriageConfig | None,
    *,
    run_id: str | None = None,
    allow_profile_change: bool = False,
    driver: str | None = None,
    row: Mapping[str, Any] | None = None,
) -> ProvStore:
    """:func:`read_store`, refusing a run whose recording or profile differs from the record.

    Where ``allow_profile_change`` lets a differing profile through, the store gains the
    :func:`record_profile_change` record, so whatever the driver writes next is named as written under it.

    Args:
        run_root: The run root.
        config: The configuration now in use; None checks the recording alone.
        run_id: As :func:`read_store`.
        allow_profile_change: Accept a profile whose name, version or digest differs from the run's.
        driver: The driver reading the store, named in that record.
        row: The manifest row the run was grouped by; refused where its identity is not the one the run records.

    Returns:
        The store.

    Raises:
        FileNotFoundError: If the run holds no store.
        ReplayRefused: As :func:`check_replay_inputs`, checks 2 and 3, and a run that records no identity.
        StaleManifestRow: If ``row`` names an identity the run does not record.
        ManifestWithoutIdentity: If ``row`` carries no identity columns.
    """
    store = read_store(run_root, run_id=run_id)
    change = check_run_inputs(store, run_root, config, allow_profile_change=allow_profile_change)[1]
    require_recorded_identity(store, run_root)
    if row is not None:
        named, recorded = row_identity(row), recorded_identity(store)
        if named is None or recorded is None:
            raise ReplayRefused(
                f"the run for {row.get('stem')!r} records no identity: replay it, which records one, then rebuild the "
                "corpus table and the manifest"
            )
        disagree = identity_disagreement(named, recorded)
        if disagree:
            raise StaleManifestRow(
                f"the manifest row for {row.get('stem')!r} disagrees with the run's record on {', '.join(disagree)}: "
                "rebuild the corpus table and the manifest"
            )
    record_profile_change(store, change, driver=driver)
    return store


def record_profile_change(store: ProvStore, change: Mapping[str, Any] | None, *, driver: str | None) -> str | None:
    """Record that a driver writes into a run under a profile its decisions were not taken under.

    The record (node :data:`EXTEND_NODE`, step :data:`PROFILE_CHANGE_STEP`) carries the driver, the change and the
    profile now in use under :data:`PROFILE_KEY`. A pass that repeats it keeps one record, its ``ended`` moved.

    Args:
        store: The run's store, about to be written.
        change: What :func:`check_run_inputs` returned as the profile change; None records nothing.
        driver: The driver that is writing.

    Returns:
        The record's activity id, or None where there was no change.
    """
    if change is None:
        return None
    return store.activity(
        node=EXTEND_NODE,
        step=PROFILE_CHANGE_STEP,
        parameters={"driver": driver, "profile_change": dict(change), PROFILE_KEY: change.get("now")},
        ended=_marker_end(),
    )


def decided_under(store: ProvStore, log: Mapping[str, Any]) -> tuple[dict[str, Any] | None, frozenset[str] | None]:
    """The profile and the stages off that the store's live decisions were last taken under.

    The run's ``run.json`` names both as the run made them; a later replay or re-fold marker speaks for the decisions
    it took: the profile it records (:data:`PROFILE_KEY`), else, on a marker written before 2026-11-14, the profile its
    ``profile_change`` moved to, else the run's; and the stages off it records (``off_stages``). So a run whose
    ``run.json`` names its profile by the digest taken before 2026-11-14 is named by the current digest after one
    replay or re-fold, and a later comment edit in the profile is no change.

    The last marker is the one that ended last (:func:`_markers_by_end`), not the last in the store's order: a marker
    is content-addressed, so a replay that repeats an earlier one's parameters keeps that earlier one's place.

    Args:
        store: The run's store.
        log: The run's ``run.json``.

    Returns:
        ``(profile, off)``: the profile's name, version and digest, or None where the run recorded no profile; the
        stages left off, or None where neither the log nor a marker records them.
    """
    run_profile = _profile_fields((log.get("config") or {}).get("profile"))
    notes = log.get("notes")
    off = (
        frozenset(str(name) for name, note in notes.items() if str(note).startswith(OFF_IN_WORKFLOW))
        if isinstance(notes, Mapping)
        else None
    )
    profile = run_profile
    for activity in _markers_by_end(store):
        change = activity.parameters.get("profile_change")
        if PROFILE_KEY in activity.parameters:
            profile = _profile_fields(activity.parameters[PROFILE_KEY])
        else:
            profile = _profile_fields(change.get("now")) if isinstance(change, Mapping) else run_profile
        stages = activity.parameters.get(OFF_STAGES_KEY)
        if isinstance(stages, list):
            off = frozenset(str(stage) for stage in stages)
    return profile, off


def _marker_end() -> str:
    """Now, as the ISO 8601 UTC string a replay or re-fold marker records as its ``ended``."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _markers_by_end(store: ProvStore) -> list[Activity]:
    """The store's replay and re-fold markers, oldest first by the time each ended.

    A marker re-added with the parameters of an earlier one keeps that one's id, and so its place in the store's
    order, while its ``ended`` moves to the later write; sorting on ``ended`` puts it last again. Markers that record
    no ``ended`` (written before 2026-11-14) come first, in the store's order.

    Args:
        store: The run's store.

    Returns:
        The markers.
    """
    markers = [
        activity
        for activity in store.activities()
        if (activity.node, activity.step) in ((REPLAY_NODE, REPLAY_MARKER_STEP), (REFOLD_NODE, REFOLD_MARKER_STEP))
    ]
    return sorted(markers, key=lambda activity: (activity.ended is not None, activity.ended or ""))


OFF_STAGES_KEY = "off_stages"
"""The marker parameter naming the stages the workflow left off for the decisions the replay or re-fold took."""

PROFILE_KEY = "profile"
"""The marker parameter naming the profile (name, version, digest) the replay or re-fold took its decisions under, as
the digest is taken now; None where it ran with no profile. A marker written before 2026-11-14 records only a
``profile_change``."""


def _refold_refusal(store: ProvStore, log: Mapping[str, Any], config: TriageConfig) -> str | None:
    """Why a re-fold would fold decisions taken with another stage set, or None where it would not.

    A profile change is refused before this, for every pass, by :func:`_check_recording_and_profile`.
    """
    off = decided_under(store, log)[1]
    now = frozenset(off_notes(config.values))
    if off is not None and off != now:
        return (
            f"this run's decisions were taken with {sorted(off) or 'no stage'} off and this configuration leaves "
            f"{sorted(now) or 'no stage'} off: replay the run instead"
        )
    return None


def check_replay_inputs(
    store: ProvStore,
    run_root: Path,
    config: TriageConfig,
    *,
    hint: AudioHints | None,
    hint_given: bool,
    no_hint: bool = False,
    allow_profile_change: bool = False,
    allow_hint_change: bool = True,
    allow_identity_change: bool = False,
    source: Path | None = None,
) -> ReplayInputs:
    """Check a finished run's recorded inputs before a replay or re-fold, and settle the hint it runs with.

    Refused: a recording whose bytes differ from the digest ADMIT recorded; a profile whose name, version or digest
    differs from the one the run's decisions were last taken under (:func:`decided_under`), or none where that had
    one (:class:`ProfileChangeRefused`), unless ``allow_profile_change``; no hint given where the
    store records none, unless ``no_hint``; a store that records no task (written before ADMIT recorded one),
    unless a hint is given or ``no_hint``, since its recorded hint names no task and every branch would take its
    out-of-family mode; a recorded hint that carried a ``target_speaker`` (only its digest is stored), unless a
    hint is given; a run recording no identity whose hint declares none (plan step 6a), or whose hint declares one
    that cannot be built; a changed hint, unless ``allow_hint_change``; a replay whose hint names another participant
    or session than the run records (:class:`IdentityChangeRefused`), unless ``allow_identity_change`` (a run that
    records no identity yet, a field the run records empty or the hint does not declare, and a changed task, are not
    refused). A re-fold (``allow_hint_change`` False) is refused too where the store records no hint to compare its
    hint with (replay the run first), and where the run's decisions were taken with another set of stages off
    (:func:`decided_under`), since VERDICT would re-score the old reports. Anything else is accepted and recorded on
    :class:`ReplayInputs`.

    Args:
        store: The run's store.
        run_root: The finished run root, read for ``run.json`` and the recording it names.
        config: The replaying configuration.
        hint: The hint the caller built, when ``hint_given``.
        hint_given: Whether the caller built a hint (``--hints``).
        no_hint: Whether the caller asked to run with no hint (``--no-hint``).
        allow_profile_change: Accept a profile whose name, version or digest differs from the run's; the change is
            recorded on :class:`ReplayInputs` and in the replay or re-fold marker.
        allow_hint_change: Accept a hint that differs from the recorded one; False for a re-fold.
        allow_identity_change: Accept a replay hint that names another participant or session than the run records.
        source: The recording to re-hash; None reads the one ``run.json`` names.

    Returns:
        What was checked, and the hint to run with. A replay (``allow_hint_change``) always re-hashes the recording,
        so its audio state is :data:`AUDIO_VERIFIED` only on a digest match; a re-fold takes a recording whose size
        and modification time match ADMIT's record as :data:`AUDIO_STAT_MATCHED`.

    Raises:
        IdentityChangeRefused: For a participant or session change without ``allow_identity_change``.
        ProfileChangeRefused: For a profile change without ``allow_profile_change``.
        ReplayRefused: For each other refusal above.
    """
    record = admit_record(store)
    attributes = record[0] if record is not None else {}
    log = _run_log(run_root)
    audio, profile = _check_recording_and_profile(
        store,
        attributes,
        log,
        config,
        allow_profile_change=allow_profile_change,
        source=source,
        hash_always=allow_hint_change,
    )
    if not allow_hint_change:
        refusal = _refold_refusal(store, log, config)
        if refusal is not None:
            raise ReplayRefused(refusal)

    if hint_given:
        held, hint_from = hint, HINT_GIVEN
    elif no_hint:
        held, hint_from = None, HINT_NONE
    elif task_from_attributes(attributes) is None:
        raise ReplayRefused(
            "this store records no task (written before ADMIT recorded one); pass --hints to rebuild its hint, "
            "or --no-hint to run without a task"
        )
    elif recorded_hint_digest(store) is None:
        raise ReplayRefused("this store records no hint; pass --hints to rebuild it, or --no-hint to run without one")
    elif recorded_hint_digest(store) == NO_HINT:
        held, hint_from = None, HINT_RECORDED
    elif isinstance(attributes.get(HINT), Mapping) and carries_voice(attributes[HINT]):
        raise ReplayRefused(
            "the recorded hint carried a target speaker's voice, which is stored only as a digest; pass --hints"
        )
    else:
        held, hint_from = recorded_hint(store), HINT_RECORDED
    try:
        declared = identity_of(held)
    except ValueError as error:  # more than one target speaker, a label that cannot name a folder, a bad source
        raise ReplayRefused(str(error)) from error
    if recorded_identity(store) is None and not declared.sources:
        raise ReplayRefused(
            "this run records no identity and the hint it would replay with declares none, so it would record an "
            "identity declaring nothing (senselab reads no file name, plan step 6a): pass the dataset's --hints"
        )
    changed = changed_fields(store, held)
    if changed is None and not allow_hint_change:
        raise ReplayRefused(
            "this store records no hint to compare the re-fold's hint with (written before ADMIT recorded hints): "
            "replay it first (scripts/extend_replay_decisions.py with the dataset's --hints), which records one, "
            "then re-fold"
        )
    if changed and not allow_hint_change:
        raise ReplayRefused(f"the hint differs from the recorded one ({', '.join(changed)}); replay the run instead")
    recorded = recorded_identity(store)
    if allow_hint_change and recorded is not None and not allow_identity_change:
        change = {
            name: {"from": getattr(recorded, name), "to": getattr(declared, name)}
            for name in IDENTITY_GUARDED_FIELDS
            if getattr(recorded, name) is not None
            and getattr(declared, name) is not None
            and getattr(declared, name) != getattr(recorded, name)
        }
        if change:
            moved = ", ".join(f"{name} {each['from']!r} -> {each['to']!r}" for name, each in change.items())
            raise IdentityChangeRefused(
                f"the replay's hint names another identity than the run records ({moved}); check --hints, or pass "
                "--allow-identity-change where the driver takes it",
                change,
            )
    return ReplayInputs(hint=held, hint_from=hint_from, changed=changed, audio=audio, profile=profile)


def _admitted_stem(store: ProvStore, entity: Entity | None) -> str:
    """The stem of the file ADMIT was given, which a recording's id is recorded against (plan step 9b)."""
    admitted = [a for a in store.activities(ADMIT_NODE) if a.parameters.get("audio_file")]
    path = entity.attributes.get("path") if entity is not None else None
    source = admitted[-1].parameters["audio_file"] if admitted else path
    return Path(str(source or "")).stem


def record_moved(store: ProvStore, hint: AudioHints | None) -> bool:
    """Whether the identity or the task the run records is not the one this hint declares under the current task list.

    A hint that is the recorded one may still resolve to another task: the profile's task list may describe it
    otherwise now (another branch, another description, an entry added or removed). Its identity may differ too,
    where the hint declares its task in the typed fields alone and the run recorded it before they were read.

    Args:
        store: The run's store.
        hint: The hint the replay runs with.

    Returns:
        True where the run records no identity, or where its participant, session, task id or target speaker, or
        any recorded task attribute (the description by its digest), differs from what ``hint`` resolves to now;
        False where ADMIT left no record at all.
    """
    record = admit_record(store)
    if record is None:
        return False
    attributes = record[0]
    recorded = identity_from_attributes(attributes)
    if recorded is None:
        return True
    declared = replayed_identity(hint, recorded)
    if any(getattr(declared, name) != getattr(recorded, name) for name in RECORDED_IDENTITY_FIELDS):
        return True
    return any(attributes.get(key) != value for key, value in task_attributes(hint).items() if key != TASK_EXPECTS)


RECORDED_IDENTITY_FIELDS = ("participant", "session", "task_id", "target_speaker")
"""The identity fields :func:`record_moved` compares; the recording id is the file's, not the hint's alone."""


def record_replayed_hint(store: ProvStore, hint: AudioHints | None, *, software: str) -> str | None:
    """Record the replay's hint and the identity it declares as the run's, retiring the record it replaces.

    The identity is the hint's (:func:`replayed_identity`), keeping the recorded participant and session where the
    hint declares none; nothing is read off a file name (plan step 6a). :func:`check_replay_inputs` has already
    refused a run that records no identity and a hint that declares none. A target speaker or recording id the
    replay's hint no longer declares is dropped, but for an id ADMIT read off the corpus path, which a replay is not
    given and keeps (plan step 9b).

    Where ADMIT refused the recording and wrote no stream, the identity is recorded on the replay's own
    :data:`~senselab.audio.workflows.triage.identity.IDENTITY_RECORDED_STEP` activity, with the ``audio_file`` ADMIT
    named, which :func:`~senselab.audio.workflows.triage.identity.admit_record` then reads as ADMIT's record.

    Args:
        store: The run's store.
        hint: The hint the replay runs with.
        software: The agent answerable for the record.

    Returns:
        The new ``recording`` stream's id; where ADMIT wrote no stream, the recording activity's id; None where
        ADMIT left no record of the file at all.
    """
    entity = recording_entity(store)
    if entity is None:
        return _record_refused_identity(store, hint, software=software)
    recorded = identity_from_attributes(entity.attributes)
    corpus_path = corpus_path_recorded(recorded)
    kept = {k: v for k, v in entity.attributes.items() if k not in (DECLARED_TARGET_SPEAKER, DECLARED_RECORDING_ID)}
    attributes = {
        **kept,
        **replayed_identity(
            hint, recorded, stem=_admitted_stem(store, entity), corpus_path=corpus_path
        ).as_attributes(),
        **hint_attributes(hint),
        **task_attributes(hint),
        "replaces": entity.id,
    }
    activity = store.activity(node=REPLAY_NODE, step=IDENTITY_RECORDED_STEP, parameters={"replaces": entity.id})
    store.was_associated_with(activity, software)
    replacement = store.entity(prov_type="stream", extent=entity.extent, attributes=attributes)
    store.was_generated_by(replacement, activity)
    store.was_attributed_to(replacement, software)
    supersede(
        store, entity.id, node=REPLAY_NODE, step=IDENTITY_SUPERSEDED_STEP, reason=_IDENTITY_REASON, software=software
    )
    return replacement


def _record_refused_identity(store: ProvStore, hint: AudioHints | None, *, software: str) -> str | None:
    """:func:`record_replayed_hint` where ADMIT refused the recording: the record goes on a replay activity."""
    record = admit_record(store)
    if record is None or not record[1]:
        return None
    attributes, audio_file = record
    recorded = identity_from_attributes(attributes)
    corpus_path = corpus_path_recorded(recorded)
    activity = store.activity(
        node=REPLAY_NODE,
        step=IDENTITY_RECORDED_STEP,
        parameters={
            "audio_file": audio_file,
            **replayed_identity(hint, recorded, stem=Path(audio_file).stem, corpus_path=corpus_path).as_attributes(),
            **hint_attributes(hint),
            **task_attributes(hint),
        },
    )
    store.was_associated_with(activity, software)
    return activity


def realign_stimulus(
    store: ProvStore, config: TriageConfig, hint: AudioHints | None, *, run_dir: Path, software: str
) -> str | None:
    """Rebuild the stimulus alignment where the replay's expected speech is not the one it was aligned against.

    The new alignment is written before the old one is retired; where it cannot be built, the old one stands.
    Where the replay's hint declares no expected speech, the old alignment is retired with nothing in its
    place. An alignment with no recorded ``expected_speech_digest`` (written before alignments recorded one)
    is left as it is.

    Args:
        store: The run's store.
        config: The replaying configuration.
        hint: The hint the replay runs with.
        run_dir: The run directory the sidecar is written under.
        software: The agent answerable for the retirement.

    Returns:
        The new alignment measurement's id, or None where nothing was rebuilt.
    """
    prompts = list(hint.expected_speech) if hint is not None else []
    current = find_measurement(store, STIMULUS_MEASUREMENT)
    if current is not None:
        generated = store.generated_by(current.id)
        recorded = store.get_activity(generated).parameters.get("expected_speech_digest") if generated else None
        if recorded is None or recorded == prompts_digest(prompts):
            return None
    elif not prompts:
        return None
    if not prompts:
        assert current is not None
        supersede(
            store,
            current.id,
            node=PREPROCESS_NODE,
            step=STIMULUS_SUPERSEDED_STEP,
            reason=_NO_STIMULUS_REASON,
            software=software,
        )
        return None
    try:
        rebuilt = stimulus_alignment(
            store, config, run_dir=run_dir, hint=hint, replaces=None if current is None else current.id
        )
    except (StimulusExpectationUnavailable, LookupError):
        return None
    if current is not None:
        supersede(
            store,
            current.id,
            node=PREPROCESS_NODE,
            step=STIMULUS_SUPERSEDED_STEP,
            reason=_STIMULUS_REASON,
            software=software,
        )
    return rebuilt


@dataclass(frozen=True)
class RefoldOutcome:
    """What one re-fold did to one finished run.

    Attributes:
        retired: How many live VERDICT entities the re-fold superseded.
        triage: The triage axis the new fold reached.
        release: The release axis the new fold reached.
        summary: REPORT's products, empty when REPORT itself raised.
        errors: The nodes that raised and what they raised, keyed by node name.
        marker: The marker activity's id.
    """

    retired: int
    triage: str
    release: str
    summary: dict[str, Path]
    errors: dict[str, str]
    marker: str


def _settle(store: ProvStore, config: TriageConfig, *, run_dir: Path, artifacts_dir: Path) -> None:
    """Bring the release directory in line with the live fold, where one stands.

    Args:
        store: The provenance store, after VERDICT.
        config: The triage configuration, for ``redaction.bleep_hz``.
        run_dir: The run directory sidecar paths resolve against.
        artifacts_dir: The release directory.
    """
    folded = find_verdict(store, VERDICT_NODE)
    if folded is not None:
        ground = folded.attributes.get("release_ground")
        settle_release(
            store,
            str(folded.attributes.get("release") or ""),
            None if ground is None else str(ground),
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            bleep_hz=config.get("redaction.bleep_hz"),
            fill=str(config.require("redaction.fill")),
        )


def refold_verdict(
    store: ProvStore,
    config: TriageConfig,
    hint: AudioHints | None,
    *,
    run_dir: Path,
    artifacts_dir: Path,
    summary_dir: Path,
    commit: str | None = None,
    inputs: ReplayInputs | None = None,
) -> RefoldOutcome:
    """Decide the file again over a store a driver has just added a measurement to, and re-render it.

    The narrow counterpart to :func:`replay_decisions`: every other node's verdict and every branch
    report stand, and only VERDICT's own conclusion is retired and taken again. A driver that adds
    an input VERDICT reads — REVIEW's ``redaction_llm_annotation`` is the one this was written
    for — must call this, or the store ends up holding a reading the recorded decision never saw.

    The hint is not optional in practice. VERDICT reads it to score each branch's declaration, and
    ``fold_file_verdict`` treats an unresolvable declaration as a flag ground of its own, so
    re-folding without one turns every recording's triage axis to ``flag``. The caller builds it the
    same way the replay driver does.

    Args:
        store: The finished run's store, already carrying whatever the driver added.
        config: The triage configuration.
        hint: What the recording was declared to contain.
        run_dir: The run directory sidecar paths resolve against.
        artifacts_dir: The release directory, settled to the new release by :func:`settle_release`.
        summary_dir: Where REPORT's products go.
        commit: The code revision the re-fold ran under, recorded on the marker.
        inputs: What :func:`check_replay_inputs` found (with ``allow_hint_change=False``), recorded on the
            marker.

    Returns:
        What the re-fold did, including the marker it wrote last.
    """
    require_dataset_values(config.values)
    software = software_agent(store)
    held = live_decisions(store, nodes=(VERDICT_NODE,))
    outcomes: dict[str, NodeOutcome] = {}
    result = _attempt(outcomes, VERDICT_NODE, lambda: verdict(store, None, config, hint, run_dir=run_dir))
    # Fold first, then retire everything the fold did not itself write. The fresh ids are the ones
    # the fold returned, never the store's latest by position: a conclusion equal to a retired one
    # is re-minted, and a positional lookup then hands back the decision it superseded.
    fresh = set() if result is None else {result.verdict_entity_id, result.ledger_entity_id}
    folded = None if result is None else store.get_entity(result.verdict_entity_id)
    retired = retire_decisions(store, [entity_id for entity_id in held if entity_id not in fresh], software=software)
    _settle(store, config, run_dir=run_dir, artifacts_dir=artifacts_dir)
    summary = _attempt_artifacts(outcomes, REPORT_NODE, lambda: report(store, summary_dir, config, run_dir=run_dir))
    # The marker says which configuration and commit folded this store, and deliberately not how
    # many entities this particular invocation retired: that count is 1 on a fold that moved and 0
    # on one that did not, so carrying it would mint a different activity for two equivalent folds
    # and no store would ever settle. The retirements are on the store's own edges either way.
    marker = store.activity(
        node=REFOLD_NODE,
        step=REFOLD_MARKER_STEP,
        parameters={
            "config_hash": config.config_hash,
            "commit": commit,
            **(inputs.marker_parameters() if inputs is not None else {"hint_digest": hint_digest(hint)}),
            OFF_STAGES_KEY: sorted(off_notes(config.values)),
            PROFILE_KEY: _profile_fields(config.profile),
        },
        ended=_marker_end(),
    )
    store.was_associated_with(marker, software)
    return RefoldOutcome(
        retired=len(retired),
        triage="" if folded is None else str(folded.attributes.get("outcome") or ""),
        release="" if folded is None else str(folded.attributes.get("release") or ""),
        summary=summary,
        errors={node: outcome.error for node, outcome in outcomes.items() if outcome.error is not None},
        marker=marker,
    )


@dataclass(frozen=True)
class HeldReading:
    """An answered REVIEW reading as it stood before a replay retired it.

    Attributes:
        annotation: The ``redaction_llm_annotation`` measurement.
        rounds: The per-round ``redaction_llm_review`` measurements its activity wrote.
    """

    annotation: Entity
    rounds: tuple[Entity, ...]


def held_reading(store: ProvStore) -> HeldReading | None:
    """The live answered REVIEW reading, with the rounds that produced it.

    Args:
        store: The run's store.

    Returns:
        The reading, or None where the live annotation is absent or recorded no answer.
    """
    annotation = find_measurement(store, REDACTION_LLM_ANNOTATION)
    if annotation is None or annotation.attributes.get("status") not in READ_STATES:
        return None
    activity = store.generated_by(annotation.id)
    rounds = tuple(
        entity
        for entity in store.entities("measurement")
        if entity.attributes.get("name") == LLM_REVIEW_MEASUREMENT
        and not store.is_invalidated(entity.id)
        and store.generated_by(entity.id) == activity
    )
    return HeldReading(annotation=annotation, rounds=rounds)


def carry_reading_forward(
    store: ProvStore,
    config: TriageConfig,
    hint: AudioHints | None,
    held: HeldReading | None,
    *,
    software: str,
) -> tuple[str, str | None]:
    """Re-attach a reading a replay retired, where the replayed store holds exactly what it read.

    A reading read under another policy fingerprint (the review policy and the word lists, plan step 6) is read again:
    the annotation's own record decides, else the cache entry its key names
    (:func:`~senselab.audio.workflows.triage.nodes.review.annotation_read_under_this_policy`). The comparison is the
    reading's own result-cache key against the key the replayed store's texts and task context give under the same
    commit. A match writes a REVIEW activity that used the held
    annotation, copies of its rounds and of the annotation derived from them, and retires the
    replay's own unanswered annotation. Anything else leaves the replay's annotation standing. The copy records the
    current fingerprint where the held annotation recorded the legacy one
    (:func:`~senselab.audio.workflows.triage.nodes.review.migrated_fingerprint`).

    Args:
        store: The replayed store, after REVIEW ran and before VERDICT.
        config: The replaying configuration.
        hint: What the recording was declared to contain.
        held: :func:`held_reading` as it was before the replay retired anything.
        software: The software agent's id.

    Returns:
        ``(state, why)``: one of :data:`REVIEW_STATES`, and the reason where it is
        :data:`REVIEW_NEEDS_REREAD`, or why nothing is carried where the workflow leaves REVIEW off.
    """
    if held is None:
        return REVIEW_NONE, None
    off = off_notes(config.values).get(REVIEW_NODE)
    if off is not None:
        return REVIEW_NONE, f"REVIEW is {off}, so the held reading is not carried forward"
    fresh = find_measurement(store, REDACTION_LLM_ANNOTATION)
    if fresh is not None and fresh.id != held.annotation.id and fresh.attributes.get("status") in READ_STATES:
        return REVIEW_READ, None
    attributes = {key: value for key, value in held.annotation.attributes.items() if key != REMINT}
    held_key = (attributes.get("result_cache") or {}).get("key")
    revision = attributes.get("revision")
    if attributes.get("prompt_version") != PROMPT_VERSION:
        return REVIEW_NEEDS_REREAD, f"the reading is prompt version {attributes.get('prompt_version')!r}"
    if not held_key or not revision:
        return REVIEW_NEEDS_REREAD, "the reading records no cache key, so what it read cannot be compared"
    try:
        key = reading_key(store, config, hint, str(revision))
    except ValueError as error:
        return REVIEW_NEEDS_REREAD, describe_exception(error)
    if key != held_key:
        return REVIEW_NEEDS_REREAD, "the transcript texts or task context the reading read have changed"
    if not annotation_read_under_this_policy(attributes):
        return REVIEW_NEEDS_REREAD, "the review policy or the redaction word lists the reading read under have changed"
    if attributes.get(POLICY_FINGERPRINT) is not None:
        attributes[POLICY_FINGERPRINT] = migrated_fingerprint(attributes[POLICY_FINGERPRINT])
    activity = store.activity(
        node=REVIEW_NODE,
        step=READING_CARRIED_STEP,
        parameters={"carried_from": held.annotation.id, "key": key, "prompt_version": PROMPT_VERSION},
    )
    store.was_associated_with(activity, software)
    store.was_associated_with(
        activity, store.agent(agent_type="model", model_id=str(attributes.get("model_id")), commit_sha=str(revision))
    )
    store.used(activity, held.annotation.id)
    for round_ in held.rounds:
        copied = store.entity(
            prov_type="measurement",
            extent=None,
            attributes={**{k: v for k, v in round_.attributes.items() if k != REMINT}, "carried_from": round_.id},
        )
        store.was_generated_by(copied, activity)
        store.was_attributed_to(copied, software)
        store.was_derived_from(copied, round_.id)
    carried = store.entity(
        prov_type="measurement",
        extent=None,
        attributes={**attributes, "result_cache": {"key": key, "hit": False, "carried_from": held.annotation.id}},
    )
    store.was_generated_by(carried, activity)
    store.was_attributed_to(carried, software)
    store.was_derived_from(carried, held.annotation.id)
    if fresh is not None and fresh.id != held.annotation.id:
        supersede(
            store,
            fresh.id,
            node=REVIEW_NODE,
            step=READING_SUPERSEDED_STEP,
            reason=_READING_SUPERSEDED_REASON,
            software=software,
        )
    return REVIEW_CARRIED, None


def replay_decisions(
    store: ProvStore,
    config: TriageConfig,
    hint: AudioHints | None,
    *,
    run_dir: Path,
    artifacts_dir: Path,
    summary_dir: Path,
    enrollment: Enrollment | None = None,
    commit: str | None = None,
    inputs: ReplayInputs | None = None,
) -> ReplayOutcome:
    """Re-decide a finished run from TAXONOMY, over the PREPROCESS output its store already holds.

    Retires every live decision a replayed node made, arbitrates the consensus words' times
    (:func:`~senselab.audio.workflows.triage.word_arbitration.arbitrate_words`), then runs TAXONOMY through
    REDACT, VERDICT and REPORT against the store and the sidecars under ``run_dir``. An answered REVIEW reading the
    replay's own REVIEW did not answer again is carried forward by :func:`carry_reading_forward`
    where its inputs are unchanged, and reported as :data:`REVIEW_NEEDS_REREAD` where they are not.
    The store must have been read under :func:`replay_run_id`, numbered by :func:`replay_passes` where the store
    was replayed before, so what the replay writes takes ids distinct from what it retires. The caller persists
    the result with :func:`write_store` and
    :func:`export_prov`.

    See ``specs/20260922-replay-decisions-over-a-finished-corpus/design.md``.

    Args:
        store: The finished run's store, read under :func:`replay_run_id`.
        config: The replaying configuration.
        hint: What the recording was declared to contain, rebuilt by the caller; ``inputs.hint`` when given.
        run_dir: The run directory sidecar paths resolve against. Must hold ``derivatives/`` and a
            writable ``streams/``.
        artifacts_dir: The release directory handed to REDACT.
        summary_dir: Where REPORT's products go.
        enrollment: The target speaker's enrollment, when the caller has one.
        commit: The code revision the replay ran under, recorded on the marker.
        inputs: What :func:`check_replay_inputs` found, when the caller checked. A hint that differs from the
            record, a store that recorded none, or a recorded identity or task the hint no longer resolves to under
            the current task list (:func:`record_moved`), is recorded as the run's first
            (:func:`record_replayed_hint`), and the stimulus alignment is rebuilt where its expected speech
            moved (:func:`realign_stimulus`); the marker records the inputs, the stages left off, any change of
            identity and the review state (:data:`REVIEW_KEY`), which the outcome carries too. A participant or
            session change reaches this only where :func:`check_replay_inputs` was given ``allow_identity_change``.

    Returns:
        What the replay did, including the marker it wrote last.
    """
    require_dataset_values(config.values)
    software = software_agent(store)
    identity_change: dict[str, Any] | None = None
    if inputs is not None:
        hint = inputs.hint
        before = recorded_identity(store)
        if inputs.hint_moved or record_moved(store, hint):
            record_replayed_hint(store, hint, software=software)
        after = recorded_identity(store)
        if after is not None and (before is None or before.as_attributes() != after.as_attributes()):
            identity_change = {
                "from": before.as_attributes() if before is not None else None,
                "to": after.as_attributes(),
            }
        realign_stimulus(store, config, hint, run_dir=run_dir, software=software)
    held = held_reading(store)
    retired = retire_decisions(store, live_decisions(store), software=software)
    arbitrate_words(store, run_dir=run_dir, family=declared_task_family(store))
    outcomes: dict[str, NodeOutcome] = {}
    with record_venv_use() as used_venvs:
        released = drive_decisions(
            store,
            config,
            hint,
            run_dir=run_dir,
            artifacts_dir=artifacts_dir,
            outcomes=outcomes,
            enrollment=enrollment,
        )
        review_state, review_why = carry_reading_forward(store, config, hint, held, software=software)
        ran = {node: outcome.state for node, outcome in outcomes.items()}
        _attempt(outcomes, "VERDICT", lambda: verdict(store, None, config, hint, run_dir=run_dir, ran=ran))
    _settle(store, config, run_dir=run_dir, artifacts_dir=artifacts_dir)
    capture_environments(store, used_venvs)
    summary = _attempt_artifacts(outcomes, REPORT_NODE, lambda: report(store, summary_dir, config, run_dir=run_dir))
    marker = store.activity(
        node=REPLAY_NODE,
        step=REPLAY_MARKER_STEP,
        parameters={
            "config_hash": config.config_hash,
            "commit": commit,
            "retired": len(retired),
            **(inputs.marker_parameters() if inputs is not None else {"hint_digest": hint_digest(hint)}),
            "identity_change": identity_change,
            REVIEW_KEY: review_state,
            REVIEW_WHY_KEY: review_why,
            CORPUS_INPUTS_KEY: corpus_inputs_digest(store),
            OFF_STAGES_KEY: sorted(off_notes(config.values)),
            PROFILE_KEY: _profile_fields(config.profile),
        },
        ended=_marker_end(),
    )
    store.was_associated_with(marker, software)
    return ReplayOutcome(
        retired=len(retired),
        states={node: outcome.state.value for node, outcome in outcomes.items()},
        errors={node: outcome.error for node, outcome in outcomes.items() if outcome.error is not None},
        released=dict(released),
        summary=dict(summary),
        marker=marker,
        review=review_state,
        review_why=review_why,
        identity_change=identity_change,
    )


def extend_quality(store: ProvStore, config: TriageConfig, *, run_dir: Path) -> BranchResult | None:
    """Run QUALITY over a finished run, whose graph pass never reached it.

    QUALITY reads stored outputs only — PREPROCESS's clip spans over the ``recording`` stream and
    the ``clip_amplitude`` measurement beside them. Nothing is retired, and a store already
    carrying a live QUALITY verdict is left alone.

    Args:
        store: The finished run's store, read under the run's own id.
        config: The triage configuration, read for ``quality.clip_contradiction_margin``.
        run_dir: The run directory. QUALITY opens nothing under it.

    Returns:
        QUALITY's result, or None when the store already carries a live QUALITY verdict.

    Raises:
        ValueError: If ``quality.clip_contradiction_margin`` is unmeasured.
        LookupError: If the store holds clip spans over the ``recording`` stream with no
            ``clip_amplitude`` measurement to read them against.
    """
    if find_branch_report(store, QUALITY) is not None:
        return None
    return quality(store, SOURCE_STREAM, config, run_dir=run_dir)


def _retire_quality_findings(store: ProvStore, withdrawn: set[str], *, software: str) -> list[str]:
    """Retire QUALITY's contests of clip spans a caller has just withdrawn, and the verdict counting them.

    Args:
        store: The provenance store.
        withdrawn: The ids of the clip spans withdrawn in this pass.
        software: The agent answerable for the retirement.

    Returns:
        The retired contest assertions' ids; empty leaves the verdict alone.
    """
    contests = [
        entity
        for entity in live_entities(store, "assertion")
        if entity.attributes.get("verb") == CONTEST_VERB
        and entity.attributes.get("reason") == CONTRADICTED_CLIP
        and withdrawn.intersection(store.derived_from(entity.id))
    ]
    for contest in contests:
        supersede(
            store,
            contest.id,
            node=QUALITY,
            step=CLIP_CONTEST_SUPERSEDED,
            reason=_CLIP_CONTEST_REASON,
            software=software,
        )
    verdict = find_branch_report(store, QUALITY)
    if contests and verdict is not None:
        supersede(
            store,
            verdict.id,
            node=QUALITY,
            step=QUALITY_REPORT_SUPERSEDED,
            reason=_QUALITY_REPORT_REASON,
            software=software,
        )
    return [contest.id for contest in contests]


def withdraw_contradicted_clips(store: ProvStore, config: TriageConfig, *, signal: str = SOURCE_STREAM) -> str | None:
    """Retire a finished run's clip spans an unclipped sample of the same signal is louder than.

    The comparison is read from the stored ``clip_amplitude`` measurement rather than from samples:
    a span whose own level, keyed by its id under ``clip_levels``, falls below ``unclipped_peak`` by
    more than ``quality.clip_contradiction_margin`` of that level is withdrawn. A span the
    measurement carries no level for is left alone, no audio is opened, and no span but a clip span
    is touched.

    Each withdrawal is an ``assertion`` in
    :func:`~senselab.audio.workflows.triage.nodes.preprocess.write_withdrawn_clips`'s vocabulary,
    derived from the span it retires; the span is superseded, the ``clip_amplitude`` measurement is
    rewritten over the survivors and superseded, and QUALITY's ``contest`` assertions over a
    withdrawn span are superseded with it, as is the QUALITY verdict counting them. One round, not
    a fixpoint loop. See ``specs/20260912-quality-clip-consistency/design.md``.

    Args:
        store: The finished run's store, read under the run's own id.
        config: The triage configuration, read for ``quality.clip_contradiction_margin``.
        signal: The stream name the clip spans were detected on.

    Returns:
        The rewritten ``clip_amplitude`` measurement's id, or None — writing nothing — when the
        store carries no live clip span over ``signal``, or none the stored amplitudes contradict.

    Raises:
        ValueError: If ``quality.clip_contradiction_margin`` is unmeasured.
        LookupError: If the store carries clip spans over ``signal`` with no ``clip_amplitude``
            measurement stated over it.
    """
    spans = clip_spans(store, signal)
    if not spans:
        return None
    margin = float(config.require("quality.clip_contradiction_margin"))
    measurement = find_measurement(store, CLIP_AMPLITUDE_MEASUREMENT)
    if measurement is None or measurement.attributes.get("signal") != signal:
        raise LookupError(
            f"no live {CLIP_AMPLITUDE_MEASUREMENT!r} measurement over {signal!r}, but the store carries "
            "clip spans over it; this pass reads no audio. A finished run gains the measurement from "
            "scripts/extend_clip_amplitudes.py"
        )

    amplitudes = measurement.attributes
    levels = amplitudes.get(CLIP_LEVELS) or {}
    louder_counts = amplitudes.get(UNCLIPPED_LOUDER_N) or {}
    peak = amplitudes.get("unclipped_peak")
    peak_time_s = amplitudes.get("unclipped_peak_time_s")
    guard = int(amplitudes.get("edge_guard_samples") or 0)

    contradicted: list[tuple[str, WithdrawnClip]] = []
    if peak is not None and peak_time_s is not None:
        for span in spans:
            level, extent = levels.get(span.id), span.extent
            if level is None or extent is None or float(peak) <= float(level) * (1.0 + margin):
                continue
            start_s, end_s = extent
            contradicted.append(
                (
                    span.id,
                    WithdrawnClip(
                        extent=(float(start_s), float(end_s)),
                        clip_level=float(level),
                        louder_amplitude=float(peak),
                        louder_time_s=float(peak_time_s),
                        louder_samples_n=int(louder_counts.get(span.id, 0)),
                    ),
                )
            )
    if not contradicted:
        return None

    software = software_agent(store)
    activity = store.activity(
        node=PREPROCESS_NODE,
        step=WITHDRAW_CLIPS,
        parameters={
            "signal": signal,
            "clip_contradiction_margin": margin,
            "clip_edge_guard_samples": guard,
            "clip_spans_n": len(spans),
            "withdrawn_n": len(contradicted),
        },
    )
    store.was_associated_with(activity, software)
    store.used(activity, measurement.id)
    for span in spans:
        store.used(activity, span.id)

    for span_id, withdrawn in contradicted:
        write_withdrawn_clips(
            store,
            activity,
            software,
            withdrawn=(withdrawn,),
            signal=signal,
            margin=margin,
            derived_from=(span_id,),
        )
        supersede(
            store,
            span_id,
            node=PREPROCESS_NODE,
            step=CLIP_SPAN_SUPERSEDED,
            reason=_CLIP_SPAN_REASON,
            software=software,
        )

    retired = {span_id for span_id, _ in contradicted}
    _retire_quality_findings(store, retired, software=software)
    survivors = [span.id for span in spans if span.id not in retired]
    written = write_measurement(
        store,
        activity,
        software,
        name=CLIP_AMPLITUDE_MEASUREMENT,
        signal=signal,
        attributes={
            **amplitudes,
            "clip_spans_n": len(survivors),
            CLIP_LEVELS: {span_id: levels[span_id] for span_id in survivors if span_id in levels},
            UNCLIPPED_LOUDER_N: {span_id: louder_counts[span_id] for span_id in survivors if span_id in louder_counts},
        },
        derived_from=(measurement.id, *survivors),
        extent=measurement.extent,
    )
    supersede(
        store,
        measurement.id,
        node=PREPROCESS_NODE,
        step=f"{CLIP_AMPLITUDE_MEASUREMENT}_superseded",
        reason=_CLIP_AMPLITUDE_REASON,
        software=software,
    )
    return written
