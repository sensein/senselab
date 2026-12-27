#!/bin/bash
# Step offline-models (issue 868): each packaged backend answers one item with new caches that hold only the models it
# declares, online and with no network; a model it opens or fetches beside them fails it (`scripts/check_offline_models.py`).
# TIER=cpu, on a CPU node: every backend that runs on the CPU, there. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the
# orcd-remote allocation guard, run first): the backends that need a GPU. LABELS, space-separated backend labels, takes
# some of them. `nvenc` fails on an H100, which has no video encoder: name the other backends in LABELS there, and run it
# alone on a card that has one, with GPU_NAME as `nvidia-smi -L` gives it (LABELS=nvenc,GPU_NAME=L40S). The node needs
# `unshare` and `strace`, and the network for the first two runs of each backend.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=16 --mem=96G --time=06:00:00 \
#          --job-name=orcd-offline-models-cpu --output="$WORK_ROOT/orcd-offline-models-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,LABELS] \
#          step-offline-models.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=128G \
#          --time=02:30:00 --job-name=orcd-offline-models-gpu --output="$WORK_ROOT/orcd-offline-models-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,LABELS] \
#          step-offline-models.sh
# Results in $WORK_ROOT/results/orcd-offline-models-<tier>-<job>/: report.json, what was found by backend, model and params; check.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: every backend asked for ran and none failed.
# Exit 3: none failed and one was skipped for lack of a GPU. `to_read` in the verdict is the number of large files,
# listed at the end of the log and in the report, that a person has to look at.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup offline-models-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    GPU_NAME="${GPU_NAME:-H100}"
    nvidia-smi -L | grep -q "$GPU_NAME" || { echo "this allocation has no $GPU_NAME" >&2; exit 2; }
    CLASSES="gpu:h100,svc:h100"
    [ "$GPU_NAME" = H100 ] || CLASSES=""
    orcd_setup offline-models-gpu "$CLASSES" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
orcd_pixi
for tool in strace unshare; do command -v "$tool" >/dev/null || { echo "this node has no $tool" >&2; exit 2; }; done
set +e
read -ra ASKED <<<"${LABELS:-}"
uv run --no-sync python scripts/check_offline_models.py "${ASKED[@]}" --only "$TIER" --profile "$PROFILE" \
  --out "$OUT/report.json" 2>&1 | tee "$OUT/check.log"
STATUS=${PIPESTATUS[0]}
PASS=true FAILED=
[ "$STATUS" = 0 ] || PASS=false FAILED="\"a backend loads other than it declares, or did not run (exit $STATUS)\""
TO_READ=$(orcd_driver get --file "$OUT/report.json" --key to_read_count) || TO_READ=null
printf '{"pass": %s, "failed": [%s], "checks": 1, "to_read": %s}\n' "$PASS" "$FAILED" "$TO_READ" | tee "$WORK/verdict.json"
exit "$STATUS"
