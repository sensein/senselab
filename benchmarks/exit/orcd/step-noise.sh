#!/bin/bash
# Task 4b-3 Step 0: every shipped backend over the fixtures of benchmarks/identity/noise.yaml on one hardware class,
# each output's wire form with its bytes and close identities (`benchmarks/identity/noise.py produce`). CLASS is `gpu`
# (one typed H100; ALLOC_GUARD is the path of the orcd-remote allocation guard, run first) or `cpu`. The table of two
# classes' outputs is `noise.py table <gpu outputs.json> <cpu outputs.json>`, run where the results are.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 \
#          --mem=64G --time=04:00:00 --job-name=orcd-noise-gpu --output="$WORK_ROOT/orcd-noise-gpu-%j.out" \
#          --export=ALL,CLASS=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-noise.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-noise-cpu --output="$WORK_ROOT/orcd-noise-cpu-%j.out" \
#          --export=ALL,CLASS=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-noise.sh
# Results in $WORK_ROOT/results/orcd-noise-<class>-<job>/: run.log, outputs.json, verdict.json.
# PASS: exit 0 and a verdict with "pass": true: outputs.json was written. A backend that fails on a class is a row of
# the table, not a failure of the step.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
CLASS="${CLASS:?CLASS is gpu or cpu}"
source "$SCRIPTS_DIR/lib.sh"
case "$CLASS" in
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup "noise-gpu" "gpu:h100" local
    ;;
  cpu)
    orcd_setup "noise-cpu" "cpu" local
    DEVICES=cpu
    ;;
  *) echo "CLASS is gpu or cpu, got $CLASS" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
uv run --no-sync python benchmarks/identity/noise.py produce --work "$WORK" --profile "$PROFILE" \
  --out "$OUT/outputs.json" ${DEVICES:+--devices "$DEVICES"} 2>&1 | tee "$OUT/run.log"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -eq 0 ] && [ -s "$OUT/outputs.json" ]; then
  printf '{"pass": true, "failed": [], "checks": 1}\n' > "$WORK/verdict.json"
else
  printf '{"pass": false, "failed": ["noise.py produce exited %s"], "checks": 1}\n' "$STATUS" > "$WORK/verdict.json"
fi
tail -n 1 "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
