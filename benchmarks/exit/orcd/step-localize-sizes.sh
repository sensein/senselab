#!/bin/bash
# Where backend `vllm` of `video.localize_events` (Qwen3-Omni in vLLM's engine) places events, by frame size, rate and
# window length: benchmarks/localize_events_sizes.py over synthetic clips and one public video (CC BY 4.0,
# benchmarks/manifests/meva-school-g419-door.yaml), one engine at the packaged settings, on one H100.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G --time=02:00:00 \
#          --job-name=orcd-localize-sizes --output="$WORK_ROOT/orcd-localize-sizes-%j.out" \
#          --export=ALL,ALLOC_GUARD=<guard>,SHA=<40-hex>,SHARED_HF=<hub cache>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-localize-sizes.sh
# Results in $WORK_ROOT/results/orcd-localize-sizes-<job>/: measurements.json (written after each cell), run.log,
# and smoke.json and smoke.log of the three clips and one public window that are asked first; if one is not answered,
# the job ends there.
# PASS: every clip was answered; a poor score does not fail it. The last line is one JSON verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need ALLOC_GUARD SHARED_HF
"$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU_NAME" in *H100*) ;; *) echo "this allocation has no H100: $GPU_NAME" >&2; exit 2 ;; esac
export GPU_NAME
orcd_setup localize-sizes "gpu" local
export SENSELAB_CACHE="$WORK/cache" HF_HOME="$SHARED_HF"
PUBLIC=$(uv run --no-sync python -c '
from pathlib import Path
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
found = fetch(DataManifest.load(Path("benchmarks/manifests/meva-school-g419-door.yaml")), cache_root=default_cache_root())
print(found["g419.avi"], found["g419.activities.yml"], sep="\n")')
mapfile -t PUBLIC <<< "$PUBLIC"
set +e
measure() {
  uv run --no-sync python benchmarks/localize_events_sizes.py measure "$@" --public "${PUBLIC[@]}"
}
measure "$OUT/smoke.json" "$WORK/smoke" --smoke 2>&1 | tee "$OUT/smoke.log"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" = 0 ]; then
  measure "$OUT/measurements.json" "$WORK/sizes" 2>&1 | tee "$OUT/run.log"
  STATUS=${PIPESTATUS[0]}
fi
if [ "$STATUS" = 0 ]; then
  echo '{"pass": true, "failed": [], "checks": 1}'
else
  echo '{"pass": false, "failed": ["a clip was not answered or the run stopped; see smoke.log and run.log"], "checks": 1}'
fi | tee "$WORK/verdict.json"
exit "$STATUS"
