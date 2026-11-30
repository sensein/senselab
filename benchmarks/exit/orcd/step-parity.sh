#!/bin/bash
# Step parity (Task 1b Step 8): two usecase runs at the head SHA against a live 1.x reference, one job.
#   embeddings  `audio.embeddings` at its defaults (backend speechbrain) over the held-out items of the smoke benchmark
#               librispeech-speaker-trials; the 1.x reference is `extract_speaker_embeddings_from_audios`, one item per
#               call, run on the device the 2.x run used.
#   resample    `signal.resample`@2 (backend numpy-sinc) over the same audio at RESAMPLE_RATE (default 8000, an
#               anti-aliased down-step of 16 kHz speech); the 1.x reference is C-20's member `resample_audios` at its
#               `members.yaml` former defaults (lowcut None, order 4).
# Each is compared by `parity_reference.py compare` under the thresholds of RUN_CONFIG (a run config YAML merged over the
# packaged one; default the packaged one), and one verdict covers both. The 1.x side runs from REF_1X_SHA (40-hex, a
# pushed `alpha` commit; both members are non-triage, so the alpha mark) in its own checkout and env, synced with
# SYNC_ARGS_1X (default `--all-extras`) from the shared uv cache. REF_1X_SRC (default CHECKOUT_SRC, else GitHub) names
# where it is cloned from. DATA_CACHE (default $WORK_ROOT/data-cache) holds the fetched benchmark data.
# Submit after step-prepare (placeholders, P-28; add --gres=gpu:1 and the GPU partition to run on cuda, then
# FFMPEG_LIB and WORKER_TIME_S as for Step 3):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=48G --time=02:00:00 --job-name=orcd-parity \
#          --dependency=afterok:<prepare job> --output="$WORK_ROOT/orcd-parity-%j.out" \
#          --export=ALL,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,RUN_CONFIG=...,RESAMPLE_RATE=...,HF_TOKEN=...,FFMPEG_LIB=...] \
#          step-parity.sh
# Expected wall: 20 to 60 minutes (the 1.x env sync, the data fetch and the ECAPA model load dominate).
# Results in $WORK_ROOT/results/orcd-parity-<job>/: parity/ (items, outputs/, reference/, comparisons/, records/), one
# <stage>.log per stage, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: every stage exited 0, and for each of embeddings and
# resample the outputs were placed and non-empty and the comparison has no mismatch. A stage that fails stops the script
# with a failing verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is not a 40-hex commit" >&2; exit 2; }
orcd_setup parity ""
BENCH=librispeech-speaker-trials
RATE="${RESAMPLE_RATE:-8000}"
DATA="${DATA_CACHE:-$WORK_ROOT/data-cache}"
PARITY="$OUT/parity"
ONE_X="$WORK/checkout-1x"
STATUS=0
mkdir -p "$PARITY/outputs" "$PARITY/records" "$DATA"

parity_verdict() {
  orcd_driver parity --out "$WORK/verdict.json" --status "$STATUS" \
    --check embeddings "$PARITY/comparisons/embeddings.json" "$PARITY/outputs/embeddings.json" \
    --check resample "$PARITY/comparisons/resample.json" "$PARITY/outputs/resample.json"
  exit $?
}

# stage NAME COMMAND...: run COMMAND logged to $OUT/NAME.log; a nonzero exit ends the script with its verdict.
stage() {
  local name="$1" rc
  shift
  "$@" 2>&1 | tee "$OUT/$name.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { STATUS=$rc; echo "stage $name exited $rc" >&2; parity_verdict; }
}

two_x() { uv run --no-sync python benchmarks/parity_reference.py "$@"; }
one_x() { (cd "$ONE_X" && env -u VIRTUAL_ENV uv run --no-sync python "$WORK/checkout/benchmarks/parity_reference_1x.py" "$@"); }
sync_one_x() {
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$ONE_X" &&
    git -C "$ONE_X" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$ONE_X" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$ONE_X" && env -u VIRTUAL_ENV uv sync ${SYNC_ARGS_1X:---all-extras})
}

set +e
stage items two_x items --benchmark "$BENCH" --backend speechbrain --data-cache "$DATA" --work "$WORK/items-work" \
  --out "$PARITY/embeddings-items.json"
stage resample-items two_x resample-items "$PARITY/embeddings-items.json" --target-rate "$RATE" \
  --out "$PARITY/resample-items.json"
stage run-embeddings two_x run --benchmark "$BENCH" --backend speechbrain --data-cache "$DATA" --work "$WORK/items-work" \
  --execution "$PROFILE" --items "$PARITY/embeddings-items.json" --sha "$SHA" --job "$JOB" \
  --out "$PARITY/outputs/embeddings.json"
stage run-resample two_x resample-run "$PARITY/resample-items.json" --execution "$PROFILE" --sha "$SHA" --job "$JOB" \
  --out "$PARITY/outputs/resample.json"
DEVICE=$(orcd_driver get --file "$PARITY/outputs/embeddings.json" --key device)
stage sync-1x sync_one_x
stage reference-embeddings one_x --items "$PARITY/embeddings-items.json" --out "$PARITY/records/embeddings" --device "$DEVICE"
stage reference-resample one_x --items "$PARITY/resample-items.json" --out "$PARITY/records/resample" --device cpu
stage convert-embeddings two_x convert "$PARITY/records/embeddings" --benchmark "$BENCH" --task audio.embeddings \
  --backend speechbrain --alpha-sha "$REF_1X_SHA" --job "$JOB" --parity-dir "$PARITY"
stage convert-resample two_x convert "$PARITY/records/resample" --benchmark "$BENCH" --task signal.resample \
  --backend numpy-sinc --alpha-sha "$REF_1X_SHA" --job "$JOB" --parity-dir "$PARITY"
stage compare-embeddings two_x compare "$PARITY/outputs/embeddings.json" ${RUN_CONFIG:+--config "$RUN_CONFIG"} \
  --reference "$PARITY/reference/audio.embeddings/speechbrain.json" --out "$PARITY/comparisons/embeddings.json"
stage compare-resample two_x compare "$PARITY/outputs/resample.json" ${RUN_CONFIG:+--config "$RUN_CONFIG"} \
  --reference "$PARITY/reference/signal.resample/numpy-sinc.json" --out "$PARITY/comparisons/resample.json"
parity_verdict
