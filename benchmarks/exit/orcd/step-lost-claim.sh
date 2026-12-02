#!/bin/bash
# Step lost claim (Phase 4 Task 4d-3): a claim broken mid-call on one typed H100, at the head SHA
# (`benchmarks/scale/lost_claim.py` over backend `hold` of the fake stack). The pool's workers are processes of this allocation.
# HOLD_S (default: two renewal intervals of the lease, `lost_claim.hold_seconds`) is a request's seconds, HELD_MIB (default 1024) the device MiB a worker holds during one.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 \
#          --mem=64G --time=01:00:00 --job-name=orcd-lost-claim --output="$WORK_ROOT/orcd-lost-claim-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,HOLD_S,HELD_MIB] \
#          step-lost-claim.sh
# Results in $WORK_ROOT/results/orcd-lost-claim-<job>/: run.log, lost-claim.json, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. It must show: the first senselab worker process
# held device memory, was gone before its request's hold was up and before the second worker's call ended (its result
# commits after), its pid holds no device memory (`device_bytes_after` 0), and the job has one store entry.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
orcd_setup lost-claim "gpu:h100" local
export SENSELAB_CACHE="$WORK/cache"
set +e
PYTHONPATH="benchmarks/scale/fake_stack${PYTHONPATH:+:$PYTHONPATH}" \
  uv run --no-sync python benchmarks/scale/lost_claim.py --profile "$PROFILE" --work "$WORK/lost-claim" \
  --device cuda ${HOLD_S:+--hold-s "$HOLD_S"} --held-mib "${HELD_MIB:-1024}" --out "$OUT/lost-claim.json" \
  2>&1 | tee "$OUT/run.log"
STATUS=${PIPESTATUS[0]}
cp "$OUT/lost-claim.json" "$WORK/verdict.json" 2>/dev/null
tail -n 1 "$WORK/verdict.json"
[ "$STATUS" -eq 0 ] && grep -q '"pass": true' "$WORK/verdict.json"
