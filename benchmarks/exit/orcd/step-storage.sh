#!/bin/bash
# Step storage, the storage check at the head SHA, on one 2-node CPU allocation (`benchmarks/exit/storage_bound.py`):
# node 0 probes a shared root (under $WORK_ROOT) and a node-local one (under $TMPDIR) with `warm.check_storage` and opens
# a `PoolSession` under each with the site profile's substrate; node 1 reports whether it sees each session's pool, and
# watches a directory on the shared root for an entry node 0 makes (the cross-node delay pydra's one-node probe does not
# measure). Submit (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --nodes=2 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-storage --output="$WORK_ROOT/orcd-storage-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-storage.sh
# Expected wall: setup, then at most the lease's stale_after_s per probe and for the cross-node watch. Results in
# $WORK_ROOT/results/orcd-storage-<job>/: profile.json, open-shared.json, open-local.json, see-shared.json,
# see-local.json, make.json, watch.json, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. It shows, per root, pydra's mtime_delay; for the
# shared root, the pool's and the store's attribute_delay equal to max(floor, measured) and a pool opened; for the
# node-local root, the pool's refusal (NodeLocalStorage) and that node 1 does not see it; the cross-node delay within the
# leases' attribute_delay. Timing figures count only from an idle node (each document records the load average).
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
[ "${SLURM_NNODES:-0}" -ge 2 ] || { echo "this allocation has ${SLURM_NNODES:-0} nodes, the check needs 2" >&2; exit 2; }
orcd_setup storage "-"
CK="$WORK/checkout"
export PYTHONPATH="$CK/packages/senselab-core/src:$CK/packages/senselab/src:$CK/packages/senselab-worker/src"
PY="$CK/.venv/bin/python"
BOUND="$CK/benchmarks/exit/storage_bound.py"
SHARED="$WORK/storage-shared"
LOCAL="${TMPDIR:-/tmp}/senselab-storage-$JOB"
CROSS="$WORK/storage-cross"
LIMIT=$(orcd_driver get --file "$PROFILE" --key lease.stale_after_s)
POLL=0.005
# The profile must load at this SHA before any multi-node command runs; a refused one stops the step here.
"$PY" "$BOUND" profile --profile "$PROFILE" --out "$OUT/profile.json" 2>&1 | tee "$OUT/profile.log"
set +e
"$PY" "$BOUND" open --profile "$PROFILE" --root "$SHARED" --out "$OUT/open-shared.json" 2>&1 | tee "$OUT/open-shared.log"
"$PY" "$BOUND" open --profile "$PROFILE" --root "$LOCAL" --out "$OUT/open-local.json" 2>&1 | tee "$OUT/open-local.log"
srun --nodes=1 --ntasks=1 --relative=1 "$PY" "$BOUND" see --root "$SHARED" --out "$OUT/see-shared.json"
srun --nodes=1 --ntasks=1 --relative=1 "$PY" "$BOUND" see --root "$LOCAL" --out "$OUT/see-local.json"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=0 bash -c '
  case "$SLURM_PROCID" in
    0) exec "$0" "$1" make --dir "$2" --limit "$3" --poll "$4" --out "$5/make.json" ;;
    1) exec "$0" "$1" watch --dir "$2" --limit "$3" --poll "$4" --out "$5/watch.json" ;;
  esac' "$PY" "$BOUND" "$CROSS" "$LIMIT" "$POLL" "$OUT" 2>&1 | tee "$OUT/cross.log"
rm -rf "$LOCAL"
orcd_driver storage --out "$WORK/verdict.json" --dir "$OUT"
exit $?
