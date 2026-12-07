#!/bin/bash
# Step resident: two host models through a pool class capped for one, on one GPU, at the head SHA
# (`benchmarks/exit/resident_host_probe.py`).
# Submit (placeholders, P-28):
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=01:00:00 \
#          --job-name=orcd-resident --output="$WORK_ROOT/orcd-resident-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-resident.sh
# Results in $WORK_ROOT/results/orcd-resident-<job>/: resident.json (each model's charge, the cap, model 1 alone's and
# each round's torch allocated and reserved bytes, residencies and model 0's liveness), verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: the cap fits one model and not two, one pool worker
# ran every call, each load evicts the other model, model 0's state is dead after each eviction, allocated bytes after
# each eviction are model 1 alone's within half the smaller charge, and allocated and reserved bytes do not grow with
# the rounds.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup resident "" local
export SENSELAB_CACHE="$WORK/cache"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
uv run --no-sync python benchmarks/exit/resident_host_probe.py --profile "$PROFILE" --work "$WORK/probe" \
  --out "$OUT/resident.json" | tail -n 1 > "$WORK/verdict.json"
cat "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
