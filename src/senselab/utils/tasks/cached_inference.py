"""Content-addressable caching for expensive model inference (T051).

Lifted out of ``scripts/analyze_audio.py`` so the cache contract is importable,
unit-testable, and reusable by the adaptive loop rather than living in a 2500-line
CLI script.

A cache entry is keyed on what the process reads and what the process is:

    (schema version, audio signature, task, model id, resolved commit, params, code version)

The installed senselab version is recorded on each entry as provenance and is not keyed: under
hatch-vcs it is the distance from the last tag, so it changes with every commit of the repository
whether or not the stage changed, and a key containing it missed on every run at a new commit.

``code_version`` is a caller-supplied string identifying the *behavior* that
produced an entry. It deliberately replaced an earlier ``wrapper_hash`` that was
a sha256 of the CLI script's own source. Source hashing was the wrong tool:
editing a comment, a docstring, or letting ``ruff-format`` rotate a line
invalidated every cached model result, while the blast radius grew as more stages
shared one file. Callers now pass a coarse, hand-managed identifier (see
``STAGE_VERSIONS`` in ``workflows/audio_analysis/stage_context.py``) whose
counterpart obligation is explicit: bump a stage's version when the stored shape
of its outcome changes.

The counterpart obligation of leaving the senselab version out: a change to a ``tasks/`` API that
changes what a stage returns for the same input must bump that stage's code version (or
:data:`CACHE_SCHEMA_VERSION` for a change reaching every stage). :data:`CACHE_SCHEMA_VERSION` is the
global lever, and :func:`sync_cache_with_schema_version` wipes stale entries automatically on every
host rather than requiring anyone to delete a directory by hand.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import socket
import sys
import time
import traceback
import uuid
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping, Protocol, runtime_checkable

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "align_cache_key",
    "audio_signature",
    "cache_key",
    "cache_lookup",
    "cache_store",
    "canonical_params",
    "run_alignment_cached",
    "run_cached",
    "run_task",
    "run_task_cached",
    "senselab_version",
    "serialize",
    "prune_unreachable_entries",
    "RESULT_PROCESS_VERSIONS",
    "annotate_result_origin",
    "result_cache_dir",
    "result_cache_key",
    "result_lookup",
    "result_store",
    "sync_cache_with_schema_version",
    "transcript_signature",
    "write_json",
]

CACHE_SCHEMA_VERSION = 29
"""Bump to invalidate every on-disk entry (see :func:`sync_cache_with_schema_version`).

Bumped 1 → 2 when ``wrapper_hash`` became ``code_version``: the key payload
changed shape, so every pre-existing entry is unreadable by construction. The
wipe is automatic on every host, not a manual ``rm -rf``.

Bumped 2 → 3 for the scene-quality level work: AST classification scores are no
longer softmaxed across all 527 AudioSet classes (the head is multi-label, and
the competition was structurally suppressing secondary background categories),
and the YAMNet path now applies gain before serializing its temp WAV. Both change
stored classification output, so every pre-existing entry is stale rather than
merely re-derivable.

Bumped 3 → 4 as that work continued: every stage outcome now carries the audio
variant and gain it was computed from, the noise-floor estimate gained a ``status``
field and moved to a 100 ms analysis frame (changing which bands exist at all), and
the background mask and source stages emit new shapes. Rather than reason about which
subset of entries survives, wipe — cache invalidation is free, and a stale entry that
*looks* readable is far more expensive than recomputing one.

Bumped 4 → 7 across the L2 round rework: the fused rows gained a ``coupled_from``
column, ``background_mask`` became a fourth emitted axis, and the per-round log gained
``action_scope`` / ``derivatives_refreshed`` / ``remeasured`` / ``repeating_states``.
A round's *inputs* changed too — every round after the first now reads the previous
round's axes and re-derived derivatives — so a cached outcome is not merely missing
columns, it answers a different question.

Bumped 7 → 8 when the per-pass axis was removed. ``L1/<pass>/uncertainty/<axis>.parquet``
and ``L1/stability/raw_vs_enhanced/<axis>.parquet`` no longer exist; L1 emits
``L1/<pass>/signals/<signal>.parquet`` in native units, stability is keyed by signal, the
linked evidence is written to ``L2/round0/votes/<axis>.parquet``, and ``final/summary.json``
no longer inlines ``passes``. Nothing needs to read an old parquet — cache invalidation is
the free lever, and a stale entry that *looks* readable is far more expensive than
recomputing one.

Bumped 8 → 9 for the D-17 restructure. The run tree changed shape three ways at once:
a pass became a **perturbation**, so ``L1/raw/`` and ``L1/perturbation/<k>/`` replace
``L1/raw_16k/`` and ``L1/enhanced_16k/`` and ``L1/perturbations.json`` replaces
``L1/passes.json``; per-perturbation signal files collapsed into
``L1/signals/<signal>.parquet`` carrying a ``perturbation`` column; and the two round
trees became one, ``L2/round/<n>/{estimates,derivatives}``, with the adaptive loop
adopting fusion's numbering instead of running its own 1-based one. A cached outcome
still carries ``"pass": "raw_16k"`` in its provenance and joins on a directory that no
longer exists, so it does not merely lack a column — it describes a run this pipeline
cannot produce.

Bumped 9 → 10 when the D-17 restructure was finished. Four changes, each of which makes an
older entry answer a different question:

- ``background_mask`` is a **participant**, not a spectator. Its votes are keyed by the
  perturbation they were measured under (the identity) rather than by a fabricated
  perturbation called ``"mask"`` that no ingest path could match, so the axis now carries a
  belief through every round, proposes regions, and is marked by convergence. A cached run's
  convergence report says ``background_mask: 0 buckets, residual mass 0.0``, which reads as
  *settled* and means *never asked*.
- ``L2/round/<n>/estimates/<axis>.parquet`` has one schema for both producers
  (``estimates.ESTIMATE_COLUMNS``), where fusion's rounds and the loop's rounds previously
  wrote different columns under the same name. Rows from either old shape are missing columns
  a reader now expects and carry none of the two that moved onto them.
- every round writes ``summary.json`` and ``timeline.png``, and fusion's per-round fold log
  moved out of ``L2/rounds.json`` into each round's summary.
- ``final/`` is an extraction. ``final/estimates/<axis>.parquet`` (every active axis),
  ``final/speakers.json``, ``final/per_speaker_presence.parquet`` and ``final/decisions.json``
  replace ``L2/speech_presence.parquet``, ``L2/speakers.json``,
  ``L2/per_speaker_presence.parquet``, ``L2/convergence.json`` and ``L2/iterations.json``.
  A consumer pointed at the old locations finds nothing there.

Bumped 10 → 11 when the four axes moved onto one grid. **Every axis's row count and every number
downstream of it changes**, so this is the widest invalidation on this list:

- the grid. ``speech_presence`` and ``background_mask`` ran at a 0.1 s window on a 0.02 s hop,
  ``speaker`` at 0.25/0.25, ``asr`` at 1.0/0.5 — four grids sharing zero bucket keys. Every axis is
  now on ``grid.DEFAULT_TIME_GRID`` (0.1 s, window == hop), so a cached row's ``(start, end)`` names
  a bucket the run no longer has.
- the asr axis has **one** voter, ``consensus_words``, and no per-bucket text. Gone with it:
  ``__pairwise_phoneme_distances__``, and the per-bucket ``avg_logprob`` / ``token_entropy`` /
  ``alignment_ctc_score`` reads. A cached asr vote carries five keys the fold no longer reads and
  lacks the one it does.
- the fused asr rows lost ``consensus_votes``, and the LS bundle lost the
  ``uncertainty__asr__text`` TextArea it fed. The words are published at word resolution in
  ``final/transcript.json`` and rendered by ``adaptive.ls_final``.
- the run is configured by ``data/run_config/default.yaml``, whose identity is stamped into every
  artifact's provenance. A cached entry predates that field, so a run replaying it could not say
  what configured it.

Anything fitted or tuned against the old grids must be **re-measured, not carried over**: the
scene-quality calibration profile, the convergence thresholds, the triage gates and the
``detection_margin`` mask thresholds were all fitted at spacings that no longer exist.

Bumped 11 → 12 when the speaker axis stopped measuring change and started measuring **attribution**.
Its scored voters are ``speaker_assignment`` / ``target_activity`` rather than
per-(diar × embedder) ``same_label_uncertainty`` and ``change_inconsistency_uncertainty``, so a cached
row's ``contributing_signals`` names voters this axis no longer has and lacks the two it does. The
harvest's vote payloads changed shape with it: the pair entries carry ``calibrated_same_doubt`` /
``calibrated_change_doubt``, ``__cross_diar_label_disagreement__`` lost its scored ``value``, the
change-point entries carry ``change_uncertainty``, and ``__overlap_count__`` became ``overlap_count``
so that L1 records it.

Bumped 12 → 13 when word evidence became a **gate** rather than a voter, and the per-speaker term
stopped electing a speaker. ``asr_location`` is gone from ``contributing_signals`` — a wordless bucket
now reads ``None`` instead of carrying word-boundary jitter as identity doubt — and
``per_speaker_presence`` was renamed ``speaker_assignment`` because it measures the diarizers' spread
over *every* answer they gave rather than the worst single speaker's. Absent a target embedding the
axis's question is "do we know who is talking", so a cached row named for a per-speaker reading is
answering a question the axis no longer asks.

Bumped 13 → 14 when a repair perturbation stopped counting where there is nothing to repair. The
enhanced pass's readings now enter ``fuse_axis`` only in buckets whose *identity-pass* SNR is below
``triage.snr_floor_db`` (``fuse.SnrGate``), so on a clean recording almost every fused value is the
raw reading alone rather than a raw/enhanced mean. Measured on a two-speaker conversation at 41-70 dB
SNR: the speaker axis goes from 0.227 to 0.032, with 96% of buckets at exactly zero instead of 49%.
Every estimate row also gains a ``snr_gated_passes`` column, so a cached row is both a different
number and a narrower schema than a reader now expects.

Bumped 14 → 15 for three changes to what the axes read, each of which makes a cached row a different
number rather than a stale one:

Bumped 15 → 16 when an abstention became the absence of a vote. ``_abstaining_ramp`` mapped its
uninformative end to ``0.5``, which ``_directed`` cast as ``speaks=True`` at confidence ``0.5`` — read
by the fold as 0.5 of doubt, the most a single voter can contribute, in exactly the range where the
signal has no opinion. ``acoustic_hnr`` and ``acoustic_level_above_floor`` now emit no vote there, so
a cached presence row's ``contributing_signals`` lists voters that no longer speak in those buckets
and its ``confidence`` is folded over their fabricated half-claims.

Bumped 16 → 17 when ``acoustic_hnr`` stopped voting on **speech_presence**. HNR is voicing evidence,
but its 2→10 dB ramp was a code literal never fitted to voiced speech: on a clip whose median HNR is
8.12 dB, ordinary conversational speech read as only partly voiced, and it became the axis's largest
contributor (mean doubt 0.1568) while every model voter read 0.0000. Presence doubt 0.0250 → 0.0160.
The dB measurement is unchanged in ``L1/signals/acoustic_hnr.parquet`` — L1 records it from the
evidence, not from the vote — so what a cached row differs by is the fold, not the measurement.

Bumped 17 → 18 when the **background_mask** axis stopped folding the enhanced pass
(``axes.IDENTITY_ONLY_AXES``). ``stages.py`` already built the mask on the unmodified variant alone —
the enhanced pass masked 50% of a real recording against the unmodified pass's 17.9%, because
enhancement removes the non-speech evidence the mask reads — but the *axis* harvested from every
perturbation, and on the 48 kHz clip its enhanced ``words`` voter read 0.0510 against raw's 0.0102. A
cached row's ``contributing_passes`` names a pass this axis no longer folds.

Bumped 18 → 19 when the **asr** axis stopped folding the recognizers' mean and started folding the
recognizers. Its votes are keyed by model id rather than by the single name ``consensus_words``, so a
cached row's ``contributing_signals`` names a signal the axis no longer has and lacks the N it does.
``epistemic_uncertainty`` on that axis was structurally ``0.0`` before — the spread had been averaged
away one layer earlier — and is now a measurement, so the number differs as well as the schema.

Bumped 19 → 20 when AST stopped running at 10.24 s. Its window/hop went to 0.96 s / 0.48 s — YAMNet's
frame — because 1024 mel frames is AST's required *input size*, not its temporal precision:
``ASTFeatureExtractor`` zero-pads a shorter window to 1024 frames, rectangular and unattenuated. Every
cached AST classification is a different number of windows at different spans, so nothing about a
stored result is reusable. Measured on the 21.48 s conversation: 3 windows at Speech 0.473/0.449/0.195
became 45 windows at 0.75-0.92 — the coarse setting cost confidence as well as resolution, because a
10.24 s window of a conversation spreads its softmax mass across every class present in it.

Bumped 20 → 21 for the coupling changes. Cross-axis inputs are gated for ``asr`` and
``background_mask`` as well as ``speaker`` (``axes.COUPLING_IS_A_GATE``), and evidence overlap now
compares *sources* rather than signal names, with ``speaker_assignment`` and the mask's
``speech``/``words``/``speakers`` declaring what they fold. Cached rows for rounds >= 1 carry
``axis::*`` in ``contributing_signals`` and values folded over them — on the 4.9 s clip asr read
0.3088 at round 2 against 0.0395 at round 0, and the mask 0.2645 against 0.0037.

Bumped 21 → 22 when the **speaker** axis became identity-only (``axes.IDENTITY_ONLY_AXES``). Who is
speaking is a fact about the recording, so a transform's opinion of it no longer folds into the value.
On an 11.26 s recording at median −1.5 dB SNR — where ``SnrGate`` admits the enhanced pass in 105 of
110 buckets, correctly — the raw pass had all four diarizers unanimously on ``C0`` while the enhanced
pass split them 2–2, and the fused axis read 0.500 against a deliverable reading confidence 1.0000.
Every cached speaker row on any recording with sub-floor buckets folds a pass this axis no longer
reads.

- ``embedding_silhouette`` is no longer a **speech_presence** voter. A silhouette measures cluster
  geometry, not voicing, and it contributed a near-constant 0.44 of doubt at the highest weight of any
  presence signal — so no bucket could reach zero presence doubt however unanimous the evidence. A
  cached row's ``contributing_signals`` names it and its ``confidence`` is folded over it. The
  clustering still reaches the speaker axis as a synthetic diarizer (D-20).
- the **speaker** axis takes no cross-axis vote (``axes.COUPLING_IS_A_GATE``). Another axis's value
  bounds where attribution is a live question; it is not evidence about who is speaking. Cached rows
  for rounds ≥ 1 carry ``axis::asr`` / ``axis::speech_presence`` / ``axis::background_mask`` in
  ``contributing_signals`` and a value folded over them.
- the adaptive loop now re-aggregates under the **same SNR gate** fusion folded round 0 with. It was
  ungated, so every round after the baseline folded a perturbation fusion had excluded and ``final/``
  published the pre-gate number — 0.2267 for an axis whose round 0 read 0.0487.

Every number keyed to the speaker axis moves with it: region proposal, convergence, residual mass,
the disagreements ranking and the LS bins. ``theta_low`` / ``theta_high`` were not tuned against this
composition and must be re-measured rather than carried over.

Bumped 22 → 23 when the key became commit-aware. Every load resolves ``model_id`` to an immutable
40-hex commit SHA (:func:`senselab.utils.model_revision.resolve_revision`), and :func:`cache_key`
now hashes that SHA alongside the ref-shaped ``model_id`` it already carried. Before this, the key
was blind to *which* commit produced an entry: an upstream push to a tracked ref (``"main"``, a
branch) made every load pick up the new weights while the key stayed byte-identical, so a stale
result computed from the old commit was served as current with no signal that anything had moved.
Every pre-existing entry predates commit-awareness and cannot be retroactively attributed to a
commit, so none may be reused — the first run after this change recomputes everything.

Bumped 23 → 24 when the senselab version left the key. Its hatch-vcs value changes with every commit,
so the old key missed on every run at a new commit; the new key omits it and is a different payload,
so no pre-24 entry is readable under it.

Bumped 24 → 25 when CrisperWhisper and Qwen3-ASR began running on MPS under ``device: auto`` and
CrisperWhisper's word chunks began carrying a confidence ``score``.

Bumped 25 → 26 when the temporal stage's SQUIM rows gained ``windows_n`` and ``span_s`` (PR #616).

Bumped 26 → 27 when ``resample_audios`` replaced its Butterworth + speechbrain path with a
Kaiser-windowed sinc resampler (issue #630), changing every resampled input.

Bumped 27 → 28 when ``resample_audios`` began computing in float64 by default (issue #650), changing
resampled inputs by up to one float32 step.

Bumped 28 → 29 when Whisper stopped running with the transformers pipeline's chunking by default, changing the
words and times of recordings over 30 s, and ``no_speech_prob`` began to be read at the start token and to take the
least over windows.
"""


def senselab_version() -> str:
    """Return the installed senselab version, or ``"unknown"`` if metadata is missing."""
    try:
        return importlib.metadata.version("senselab")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def serialize(obj: Any) -> Any:  # noqa: ANN401 — recursive heterogeneous serializer
    """Convert senselab outputs (ScriptLine, tensor, etc.) to JSON-friendly types.

    ``torch`` is imported lazily so that merely deriving a cache key or writing a
    JSON sidecar does not pull in the ML stack — which in turn keeps
    ``stage_context`` importable without torch (there is a test asserting that).
    After the first call it is a ``sys.modules`` lookup.
    """
    import torch

    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(x) for x in obj]
    if isinstance(obj, torch.Tensor):
        return {
            "_tensor_shape": list(obj.shape),
            "_dtype": str(obj.dtype),
            "values": obj.detach().cpu().tolist(),
        }
    if hasattr(obj, "model_dump"):
        return serialize(obj.model_dump())
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return {k: serialize(v) for k, v in vars(obj).items() if not k.startswith("_")}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def canonical_params(params: dict[str, Any]) -> str:
    """Stable JSON encoding of params for cache keying. Sorted, no whitespace."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


@runtime_checkable
class _HasWaveform(Protocol):
    """Structural type for :func:`audio_signature`.

    Typed structurally rather than as ``senselab.audio.data_structures.Audio``
    on purpose: ``utils/`` must not import from ``audio/`` (that would invert the
    dependency direction and risk an import cycle), and it lets callers pass any
    waveform-carrying object — which the tests do.
    """

    @property
    def waveform(self) -> Any: ...  # noqa: ANN401 — a torch.Tensor in practice

    @property
    def sampling_rate(self) -> int: ...


def audio_signature(audio: _HasWaveform) -> str:
    """Return a deterministic sha256 of the audio waveform PCM + sampling rate.

    Two identical-sounding files produce the same signature regardless of
    their on-disk format (e.g., WAV vs FLAC) — what matters is the post-
    resample, post-downmix waveform that each task actually sees. Extra
    metadata (file path, mtime, encoding) is intentionally excluded.

    This is the join key between a run's ``summary.json``
    (``passes[label].audio_signature``) and each cache entry's
    ``provenance.audio_signature``; the adaptive loop indexes cached results on
    it, so the two must be produced by this one function.
    """
    arr = audio.waveform.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(audio.sampling_rate).encode())
    h.update(b"|")
    h.update(str(arr.shape).encode())
    h.update(b"|")
    h.update(arr.tobytes())
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:  # noqa: ANN401 — heterogeneous senselab outputs
    """Write a JSON file with senselab-aware serialization.

    Same operation as :func:`cache_store` minus the key→filename convention;
    lives here because it shares :func:`serialize`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialize(payload), fh, indent=2, default=str)


def cache_key(
    *,
    audio_sig: str,
    task: str,
    model_id: str | None,
    params: dict[str, Any],
    code_version: str,
    commit_sha: str | None,
) -> str:
    """Compute the deterministic cache key for one (audio, task, model, params, commit) combo.

    ``commit_sha`` is keyword-only and has no default on purpose: an omitted argument must fail
    mypy/type-checking rather than silently keying on ``None`` for every commit of a model. A
    default is exactly how the staleness bug this parameter fixes would come back — a caller could
    forget to pass it and still get a key, just one that can't tell two commits apart.

    Args:
        audio_sig: Output of :func:`audio_signature` for the clip.
        task: The stage name, e.g. ``"asr"``.
        model_id: The Hub id or backend name, or ``None`` for a model-less stage.
        params: The call's other keyword arguments, canonicalized.
        code_version: Caller-supplied stage-behaviour version (see module docstring).
        commit_sha: The immutable 40-hex commit this call resolved ``model_id`` to, or ``None``
            when ``model_id`` names no Hub repo (a local backend name, or no model at all).

    Returns:
        A 64-character hex sha256 digest.
    """
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "audio_signature": audio_sig,
        "task": task,
        "model": model_id,
        "params": params,
        "code_version": code_version,
        # Without this, an upstream push to a tracked ref loads new weights under
        # an unchanged key and a stale result is served as current.
        "commit_sha": commit_sha,
    }
    return hashlib.sha256(canonical_params(payload).encode()).hexdigest()


def align_cache_key(
    *,
    audio_sig: str,
    transcript_sha: str,
    language: str | None,
    aligner_model_id: str,
    aligner_params: dict[str, Any],
    code_version: str,
    aligner_commit_sha: str | None,
) -> str:
    """Cache key for one (audio, transcript, language, aligner, commit) alignment call.

    Independent from the ASR cache: an alignment cache hit replays prior
    timestamps without invoking the aligner; an ASR-cache miss + alignment-cache
    hit (or vice versa) is supported by construction.

    ``aligner_commit_sha`` is keyword-only and has no default, mirroring :func:`cache_key`'s
    ``commit_sha``: this payload carried only the ref-shaped ``aligner_model_id`` and no commit,
    so an upstream push to a forced-aligner repo (e.g. an MMS or Qwen aligner checkpoint) served
    timestamps computed by the old commit under an unchanged key. A default would let a caller
    forget to pass it and reopen exactly that hole.

    Args:
        audio_sig: Output of :func:`audio_signature` for the clip.
        transcript_sha: Output of :func:`transcript_signature` for the text being aligned.
        language: ISO language code passed to the aligner, or ``None``.
        aligner_model_id: The aligner's Hub id or backend name.
        aligner_params: The aligner's other keyword arguments, canonicalized.
        code_version: Caller-supplied stage-behaviour version.
        aligner_commit_sha: The immutable 40-hex commit ``aligner_model_id`` resolved to, or
            ``None`` when it names no Hub repo.

    Returns:
        A 64-character hex sha256 digest.
    """
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "audio_signature": audio_sig,
        "task": "alignment",
        "transcript_sha": transcript_sha,
        "language": language,
        "aligner_model": aligner_model_id,
        "aligner_params": aligner_params,
        "code_version": code_version,
        # Same reasoning as cache_key's commit_sha: without it, an upstream push to the
        # aligner repo serves timestamps from the old commit under an unchanged key.
        "aligner_commit_sha": aligner_commit_sha,
    }
    return hashlib.sha256(canonical_params(payload).encode()).hexdigest()


def transcript_signature(text: str) -> str:
    """sha256 of an ASR transcript — anchors an alignment outcome to its exact input.

    The alignment cache uses this as one of its keys: re-aligning the same
    transcript on the same audio with the same params returns the cached
    timestamps without re-loading the aligner model.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_lookup(cache_dir: Path, key: str) -> dict[str, Any] | None:
    """Return the cached result dict for ``key``, or ``None`` on miss.

    A corrupt or unreadable entry counts as a miss rather than an error — the
    caller recomputes and overwrites it.
    """
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def cache_store(cache_dir: Path, key: str, payload: dict[str, Any]) -> None:
    """Persist ``payload`` for ``key`` under the cache dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{key}.json").write_text(json.dumps(serialize(payload), indent=2, default=str), encoding="utf-8")


def prune_unreachable_entries(cache_dir: Path) -> int:
    """Delete cache entries no current key can ever hit; return how many were removed.

    ``code_version`` is inside the cache key, so a ``STAGE_VERSIONS`` bump orphans that stage's
    entries, and nothing else reclaims them: ``CACHE_SCHEMA_VERSION`` only wipes on a schema change.
    An entry is unreachable when its recorded ``provenance.code_version`` no longer matches the
    declared version for its task, or its task no longer declares one. The recorded senselab version
    is not a criterion: it is not in the key, so an entry from another version is still reachable.

    Only this cache's own entries are considered — ``*.json`` files directly under ``cache_dir``, the
    only thing :func:`cache_store` writes. Anything else in the directory (another tool's cache, the
    result cache's per-key directories) is never touched. Entries without provenance are kept:
    absence of evidence isn't evidence of staleness, and a hit on them is still correct.

    Args:
        cache_dir: The cache directory.

    Returns:
        Number of entries removed.
    """
    try:
        from senselab.audio.workflows.audio_analysis.stage_context import stage_code_version
    except ImportError:  # pragma: no cover — stage versions live in the audio workflow
        return 0

    removed = 0
    for entry in cache_dir.glob("*.json"):
        if not entry.is_file():
            continue
        try:
            prov = (json.loads(entry.read_text(encoding="utf-8")) or {}).get("provenance") or {}
        except (json.JSONDecodeError, OSError):
            continue  # corrupt entries already read as a miss; leave them to be overwritten
        if not prov:
            continue
        task = prov.get("task")
        recorded_code = prov.get("code_version")
        if not task or recorded_code is None:
            continue
        try:
            stale = recorded_code != stage_code_version(str(task))
        except KeyError:
            stale = True  # task no longer declares a version → unreachable
        if stale:
            try:
                entry.unlink()
                removed += 1
            except OSError:
                continue
    if removed:
        print(
            f"Cache: pruned {removed} unreachable entr{'y' if removed == 1 else 'ies'} "
            f"(stage version drift) in {cache_dir}",
            file=sys.stderr,
        )
    return removed


def _is_own_entry(path: Path) -> bool:
    """Whether ``path`` is one of this cache's entries: a ``*.json`` file :func:`cache_store` wrote."""
    return path.suffix == ".json" and path.is_file()


def sync_cache_with_schema_version(cache_dir: Path) -> None:
    """Keep the on-disk cache state and :data:`CACHE_SCHEMA_VERSION` in sync.

    The cache directory carries a ``.schema_version`` marker file. On each run:

    - If the directory is empty / missing the marker → the cache was just
      created (or manually cleared). Write the current schema version. No
      data wipe is needed because there's nothing to wipe.
    - If the marker exists and matches the current code version → keep cache.
    - If the marker exists but doesn't match → the code has bumped the
      schema since the cache was populated. Wipe this cache's entries (the
      top-level ``*.json`` files; nothing else in the directory) and
      rewrite the marker with the current version.

    Bidirectional invariant: clearing the cache resets the version to current
    automatically (since the marker is recreated); bumping the version in
    code wipes the cache automatically (since the marker mismatch triggers
    the wipe). The user never has to manually delete cache files when they
    edit the schema number.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / ".schema_version"
    on_disk_version: int | None = None
    if marker.exists():
        try:
            on_disk_version = int(marker.read_text().strip())
        except (ValueError, OSError):
            on_disk_version = None

    # Has the cache been populated with entries of its own? Only top-level ``*.json`` files are this
    # cache's; anything else sharing the directory is left alone by the check and by the wipe.
    has_entries = any(_is_own_entry(p) for p in cache_dir.iterdir())

    if on_disk_version == CACHE_SCHEMA_VERSION:
        prune_unreachable_entries(cache_dir)
        return

    if on_disk_version is None and not has_entries:
        # Fresh / cleared cache. Write current version, no wipe needed.
        marker.write_text(str(CACHE_SCHEMA_VERSION))
        print(
            f"Cache: initialized {cache_dir} at schema_version={CACHE_SCHEMA_VERSION}",
            file=sys.stderr,
        )
        return

    # Mismatch — wipe and rewrite the marker.
    n_removed = 0
    for p in cache_dir.iterdir():
        if not _is_own_entry(p):
            continue
        try:
            p.unlink()
            n_removed += 1
        except OSError:
            continue
    marker.write_text(str(CACHE_SCHEMA_VERSION))
    print(
        f"Cache: schema_version {on_disk_version} → {CACHE_SCHEMA_VERSION}; "
        f"wiped {n_removed} stale entr{'y' if n_removed == 1 else 'ies'} in {cache_dir}",
        file=sys.stderr,
    )


# ── Task runners ──────────────────────────────────────────────────────


def run_task(
    name: str,
    fn: Any,  # noqa: ANN401 — generic dispatcher
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Run a task with timing + structured error capture.

    Never raises: a failing model becomes ``{"status": "failed", ...}`` with the
    traceback captured, so one broken backend can't abort an hours-long
    multi-model run.
    """
    print(f"  [{name}] running...", flush=True)
    started = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 — diagnostic capture by design
        elapsed = time.perf_counter() - started
        print(f"  [{name}] FAILED in {elapsed:.1f}s: {exc}", flush=True)
        return {
            "status": "failed",
            "elapsed_s": round(elapsed, 3),
            "error": repr(exc),
            "traceback": traceback.format_exc(limit=5),
        }
    elapsed = time.perf_counter() - started
    print(f"  [{name}] ok in {elapsed:.1f}s", flush=True)
    return {"status": "ok", "elapsed_s": round(elapsed, 3), "result": result}


def run_cached(
    name: str,
    fn: Any,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
    cache_dir: Path | None,
    cache_key_str: str,
    provenance: dict[str, Any],
    hit_label: str = "cache",
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Cache lookup → run → store, attaching provenance to fresh results.

    On a hit the stored outcome is returned with ``cache="hit"`` and the task is
    not invoked. On a miss the task runs and, **only if it succeeded**, the
    outcome is stored — failures stay retryable so a fixed backend or a senselab
    upgrade triggers a fresh attempt rather than replaying a cached error.
    ``cache_dir=None`` disables caching entirely (``cache="disabled"``).

    Args:
        name: Log label for this task.
        fn: The callable to invoke on a miss.
        *args: Positional arguments forwarded to ``fn``.
        cache_dir: Cache directory, or ``None`` to disable caching.
        cache_key_str: Precomputed key (see :func:`cache_key` / :func:`align_cache_key`).
        provenance: Recorded on fresh outcomes for reproducibility.
        hit_label: Wording used in the cache-hit log line.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        The task outcome dict, annotated with ``cache`` and ``cache_key``.
    """
    if cache_dir is not None:
        hit = cache_lookup(cache_dir, cache_key_str)
        if hit is not None:
            print(f"  [{name}] {hit_label} HIT ({cache_key_str[:12]}...)", flush=True)
            hit["cache"] = "hit"
            hit["cache_key"] = cache_key_str
            return hit
    outcome = run_task(name, fn, *args, **kwargs)
    outcome["provenance"] = provenance
    outcome["cache"] = "miss" if cache_dir is not None else "disabled"
    outcome["cache_key"] = cache_key_str
    if cache_dir is not None and outcome.get("status") == "ok":
        cache_store(cache_dir, cache_key_str, outcome)
    return outcome


def run_task_cached(
    name: str,
    fn: Any,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
    cache_dir: Path | None,
    cache_key_str: str,
    provenance: dict[str, Any],
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Run a model task through the cache. Thin alias over :func:`run_cached`."""
    return run_cached(
        name,
        fn,
        *args,
        cache_dir=cache_dir,
        cache_key_str=cache_key_str,
        provenance=provenance,
        **kwargs,
    )


def run_alignment_cached(
    name: str,
    fn: Any,  # noqa: ANN401
    *args: Any,  # noqa: ANN401
    cache_dir: Path | None,
    cache_key_str: str,
    provenance: dict[str, Any],
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Run an alignment step through the cache.

    Control flow is identical to :func:`run_task_cached` — the two were literal
    duplicates before this consolidation. The distinction is semantic: the
    provenance carries alignment-specific fields (``transcript_sha``,
    ``language``, ``parent_asr_cache_key``) and the key came from
    :func:`align_cache_key`, keeping the alignment cache independent of the
    parent ASR cache. Kept as a separate name so call sites still read as
    alignment, and so the log line says so.
    """
    return run_cached(
        name,
        fn,
        *args,
        cache_dir=cache_dir,
        cache_key_str=cache_key_str,
        provenance=provenance,
        hit_label="alignment cache",
        **kwargs,
    )


# ── Result cache: one entry per (input content, process) ──────────────


RESULT_PROCESS_VERSIONS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "clearvoice": 1,
        "second_opinion_answers": 1,
        "pii_detection": 1,
        "redaction_review": 1,
    }
)
"""The behaviour version of each process the result cache serves.

Bump a process's number when what it returns for the same input changes — its output shape, the
parameters it forwards, the post-processing around the model. The model's own weights are keyed by
their resolved commit, not by this number.
"""

_RESULT_CACHE_ENV = "SENSELAB_RESULT_CACHE"
_RESULT_CACHE_OFF = frozenset({"0", "off", "false", "no", "none", "disabled"})
_RESULT_FILE = "result.json"
_ORIGIN_FILE = "origin.json"


def result_cache_dir() -> Path | None:
    """The directory the result cache reads and writes, or ``None`` when it is switched off.

    ``SENSELAB_RESULT_CACHE`` names the root, or switches the cache off with ``off``/``0``/``false``.
    Unset, the root is ``<SENSELAB_CACHE>/results``. Entries live under ``schema-<N>/`` for the
    current :data:`CACHE_SCHEMA_VERSION`, so a schema bump starts an empty directory rather than
    deleting one that concurrent jobs are reading.

    Returns:
        The schema-scoped cache directory, or ``None``.
    """
    raw = os.environ.get(_RESULT_CACHE_ENV)
    if raw is not None and raw.strip().lower() in _RESULT_CACHE_OFF:
        return None
    if raw:
        root = Path(raw)
    else:
        from senselab.utils.model_revision import cache_root

        root = cache_root() / "results"
    return root / f"schema-{CACHE_SCHEMA_VERSION}"


def result_cache_key(
    *,
    input_signature: str,
    process: str,
    model_id: str | None,
    commit_sha: str | None,
    params: Mapping[str, Any],
) -> str:
    """The key of one process applied to one input.

    Everything that can change the result is in the key: the input's content, the process and its
    behaviour version, the model and the commit its weights resolved to, and the parameters. The
    installed senselab version is not: it changes with every commit of the repository whether or not
    the process did, which would make every entry miss after any unrelated change.

    Args:
        input_signature: A digest of exactly what the process reads — :func:`audio_signature` of the
            prepared audio, :func:`transcript_signature` of the text.
        process: A key of :data:`RESULT_PROCESS_VERSIONS`.
        model_id: The model the process runs, or ``None``.
        commit_sha: The 40-hex commit the model resolved to, or ``None`` for no Hub model.
        params: Every other input to the process, JSON-serialisable.

    Returns:
        A 64-character hex sha256 digest.

    Raises:
        KeyError: If ``process`` declares no version.
    """
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "input": input_signature,
        "process": process,
        "process_version": RESULT_PROCESS_VERSIONS[process],
        "model": model_id,
        "commit_sha": commit_sha,
        "params": dict(params),
    }
    return hashlib.sha256(canonical_params(payload).encode()).hexdigest()


def _entry_dir(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / key


def result_lookup(key: str) -> dict[str, Any] | None:
    """Return a stored result and its arrays, or ``None`` on a miss or with the cache off.

    Args:
        key: From :func:`result_cache_key`.

    Returns:
        The stored payload, with ``"arrays"`` mapping each stored array's name to a NumPy array and
        ``"origin"`` holding what :func:`annotate_result_origin` recorded, or ``None``. A corrupt or
        partly readable entry is a miss.
    """
    cache_dir = result_cache_dir()
    if cache_dir is None:
        return None
    entry = _entry_dir(cache_dir, key)
    try:
        payload = json.loads((entry / _RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    arrays: dict[str, Any] = {}
    names = payload.get("array_names") or []
    if names:
        import numpy as np

        try:
            for name in names:
                arrays[name] = np.load(entry / f"{name}.npy", allow_pickle=False)
        except (OSError, ValueError):
            return None
    payload["arrays"] = arrays
    try:
        payload["origin"] = json.loads((entry / _ORIGIN_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload["origin"] = None
    return payload


def result_store(
    key: str,
    result: Mapping[str, Any],
    *,
    process: str,
    model_id: str | None,
    commit_sha: str | None,
    arrays: Mapping[str, Any] | None = None,
    replace: bool = False,
) -> bool:
    """Store one result, atomically; the first writer of a key wins unless ``replace`` is given.

    The entry is assembled in a private directory and renamed into place, so a concurrent reader
    never sees half an entry and two jobs computing the same key cannot interleave their files.
    A replacing write moves the held entry aside before renaming its own into place; a reader in
    between sees a miss, never a mixture.

    Args:
        key: From :func:`result_cache_key`.
        result: The JSON-serialisable result.
        process: The process that produced it, recorded as provenance.
        model_id: The model it ran, recorded as provenance.
        commit_sha: The commit that model resolved to, recorded as provenance.
        arrays: Named NumPy arrays stored losslessly beside the result.
        replace: Whether to replace an entry the key already holds (its origin goes with it), for a caller
            that has found the held result no longer answers the key's question.

    Returns:
        True when this call wrote the entry, False when the cache is off or the key was already held (and
        not replaced).
    """
    cache_dir = result_cache_dir()
    if cache_dir is None:
        return False
    final = _entry_dir(cache_dir, key)
    if (final / _RESULT_FILE).exists() and not replace:
        return False
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.parent / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        names = sorted(arrays or {})
        if names:
            import numpy as np

            for name in names:
                np.save(staging / f"{name}.npy", np.asarray((arrays or {})[name]), allow_pickle=False)
        payload = {
            "result": serialize(dict(result)),
            "array_names": names,
            "provenance": {
                "process": process,
                "process_version": RESULT_PROCESS_VERSIONS[process],
                "model": model_id,
                "commit_sha": commit_sha,
                "senselab_version": senselab_version(),
                "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "host": socket.gethostname(),
                "senselab_run_id": os.environ.get("SENSELAB_RUN_ID"),
            },
        }
        (staging / _RESULT_FILE).write_text(json.dumps(payload, default=str), encoding="utf-8")
        try:
            os.rename(staging, final)
        except OSError:
            if not replace or not final.exists():
                shutil.rmtree(staging, ignore_errors=True)
                return False
            retired = final.parent / f".{key}.replaced.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                os.rename(final, retired)
                os.rename(staging, final)
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)
                return False
            finally:
                shutil.rmtree(retired, ignore_errors=True)
        return True
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def annotate_result_origin(key: str, origin: Mapping[str, Any]) -> bool:
    """Record, once, which caller-side activity computed an entry.

    A library call does not know the provenance graph it runs inside; the caller that does (a triage
    node that wrote the result as an entity) names its run and activity here, so a later hit can say
    where the reused result was first computed. The first annotation stands.

    Args:
        key: The entry's key.
        origin: JSON-serialisable description, e.g. ``{"run": ..., "activity": ..., "node": ...}``.

    Returns:
        True when this call wrote the origin.
    """
    cache_dir = result_cache_dir()
    if cache_dir is None:
        return False
    entry = _entry_dir(cache_dir, key)
    if not (entry / _RESULT_FILE).exists():
        return False
    try:
        fd = os.open(entry / _ORIGIN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    except FileExistsError:
        return False
    except OSError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(serialize(dict(origin)), handle, default=str)
    return True
