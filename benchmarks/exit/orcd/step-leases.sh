#!/bin/bash
# Step leases (Task 4d-11), at the head SHA, on one 2-node CPU allocation of the shared filesystem, under the site
# profile's `lease` section: (1) both nodes ensure one env at once (`benchmarks/exit/lease_turns.py build`, the stand-in
# uv taking BUILD_S per install), so one builds and one waits; (2) node 0 holds a lease and is SIGKILLed, node 1 takes it
# over (`scripts/probe_lease_cross_node.py`). Submit (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --nodes=2 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-leases --output="$WORK_ROOT/orcd-leases-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-leases.sh
# Expected wall: setup, BUILD_S, then the holder's hold (2 x stale_after_s + 60 s), a takeover after stale_after_s and
# the taker's hold (2 x stale_after_s). Results in $WORK_ROOT/results/orcd-leases-<job>/: build-0.json, build-1.json,
# uv.log, lease.log, lease-verdict.json, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: one venv made, one env record, one interpreter on two
# hosts; every lease carried max(lease.attribute_delay_s, the delay `locks.probe` measured on its root); the SIGKILLed
# holder taken over by the other node after stale_after_s and not before (took_age_s and oldest_refused_age_s printed).
# Timing figures count only from an idle node (each build document records the load average).
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
[ "${SLURM_NNODES:-0}" -ge 2 ] || { echo "this allocation has ${SLURM_NNODES:-0} nodes, the check needs 2" >&2; exit 2; }
orcd_setup leases "-"
CK="$WORK/checkout"
export PYTHONPATH="$CK/packages/senselab-core/src:$CK/packages/senselab/src:$CK/packages/senselab-worker/src"
PY="$CK/.venv/bin/python"
TURNS="$CK/benchmarks/exit/lease_turns.py"
PROBE="$CK/scripts/probe_lease_cross_node.py"
ROOT="$WORK/lease-turns"
LEASE="$WORK/probe-lease"
STALE=$(orcd_driver get --file "$PROFILE" --key lease.stale_after_s)
HOLD=$(awk -v s="$STALE" 'BEGIN { print 2 * s + 60 }')
UNTIL=$(awk -v s="$STALE" 'BEGIN { print 6 * s + 600 }')
export FAKE_UV_LOG="$OUT/uv.log" FAKE_UV_DELAY="${BUILD_S:-60}"
mkdir -p "$ROOT" "$LEASE"
set +e
echo "builds start $(date +%T)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" bash -c '
  exec "$0" "$1" build --profile "$2" --root "$3" --uv "$4" --out "$5/build-$SLURM_PROCID.json"' \
  "$PY" "$TURNS" "$PROFILE" "$ROOT" "$CK/packages/senselab-core/tests/runtime/fake_uv_fixture.py" "$OUT" 2>&1 | tee "$OUT/build.log"
# Lease: node 0 holds, node 1 tries to take over. SIGKILL of the holder is its designed end, so exit statuses are not read.
echo "lease probe start $(date +%T)"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" --kill-on-bad-exit=0 bash -c '
  case "$SLURM_PROCID" in
    0) exec "$0" "$1" hold "$2" --profile "$3" --hold "$4" ;;
    1) exec "$0" "$1" break "$2" --profile "$3" --name B --until "$5" ;;
  esac' "$PY" "$PROBE" "$LEASE" "$PROFILE" "$HOLD" "$UNTIL" 2>&1 | tee "$OUT/lease.log"
"$PY" "$PROBE" verdict "$LEASE" --profile "$PROFILE" --hosts 2 | tee "$OUT/lease-verdict.json"
"$PY" "$TURNS" verdict --root "$ROOT" --uv-log "$OUT/uv.log" --probe "$OUT/lease-verdict.json" \
  "$OUT/build-0.json" "$OUT/build-1.json" | tail -n 1 | tee "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
exit $?
