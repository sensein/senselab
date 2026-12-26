#!/bin/bash
# When backend `vllm` of `video.localize_events` (Qwen3-Omni in vLLM's engine) says that events happen:
# benchmarks/localize_events_times.py over 70 public videos and made-up clips, by frame size, rate, sound, padding and
# window length, one engine at the packaged settings, on one H100.
# Submit after step-prepare.sh and, with the same WORK_ROOT, step-localize-fetch.sh, whose files it reads without network
# (placeholders, P-28):
#   sbatch --dependency=afterok:<fetch job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G \
#          --time=01:30:00 --job-name=orcd-localize-times --output="$WORK_ROOT/orcd-localize-times-%j.out" \
#          --export=ALL,ALLOC_GUARD=<guard>,SHA=<40-hex>,SHARED_HF=<hub cache>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-localize-times.sh
# Results in $WORK_ROOT/results/orcd-localize-times-<job>/: measurements.json (every reply, written after each cell),
# scores.md (benchmarks/localize_events_scores.py over it, which runs anywhere without a GPU), run.log, and smoke.json
# and smoke.log of the one clip of each group that is asked first; if one is not answered, the job ends there.
# PASS: every clip was answered; a poor score does not fail it. The last line is one JSON verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need ALLOC_GUARD SHARED_HF
"$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU_NAME" in *H100*) ;; *) echo "this allocation has no H100: $GPU_NAME" >&2; exit 2 ;; esac
export GPU_NAME
orcd_setup localize-times "gpu" local
export SENSELAB_CACHE="$WORK/cache" SENSELAB_DATA_CACHE="$WORK_ROOT/data-cache" HF_HOME="$SHARED_HF"
set +e
measure() {
  uv run --no-sync python benchmarks/localize_events_times.py measure "$@"
}
measure "$OUT/smoke.json" "$WORK/smoke" --smoke 2>&1 | tee "$OUT/smoke.log"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" = 0 ]; then
  measure "$OUT/measurements.json" "$WORK/times" 2>&1 | tee "$OUT/run.log"
  STATUS=${PIPESTATUS[0]}
  uv run --no-sync python benchmarks/localize_events_scores.py "$OUT/measurements.json" > "$OUT/scores.md"
fi
if [ "$STATUS" = 0 ]; then
  echo '{"pass": true, "failed": [], "checks": 1}'
else
  echo '{"pass": false, "failed": ["a clip was not answered or the run stopped; see smoke.log and run.log"], "checks": 1}'
fi | tee "$WORK/verdict.json"
exit "$STATUS"
