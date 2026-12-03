#!/bin/bash
# Step resident: two host models over a resident budget that fits one, on one GPU, at the head SHA
# (`benchmarks/exit/resident_host_probe.py`).
# Submit (placeholders, P-28):
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
#          --job-name=orcd-resident --output="$WORK_ROOT/orcd-resident-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-resident.sh
# Results in $WORK_ROOT/results/orcd-resident-<job>/: resident.json (device bytes at baseline, with one model, after
# the eviction; what stayed resident), verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: the second load evicts the first, device bytes
# after the eviction are at or below those with one model resident, and loading the first again succeeds.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup resident "" local
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
uv run --no-sync python benchmarks/exit/resident_host_probe.py --profile "$PROFILE" --out "$OUT/resident.json" \
  | tail -n 1 > "$WORK/verdict.json"
cat "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
