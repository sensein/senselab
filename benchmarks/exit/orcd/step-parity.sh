#!/bin/bash
# Step parity (Task 1b Step 8): `audio.embeddings` at its defaults and `signal.resample` at each rate pair of
# RESAMPLE_PAIRS (SOURCE:TARGET in Hz, default "16000:8000 44100:16000 22050:16000 11025:16000 16000:44100") over the
# held-out items of librispeech-speaker-trials, each against a live 1.x run in its own checkout and `uv sync`ed env
# (SYNC_ARGS_1X, default `--locked --all-extras`): embeddings at REF_1X_SHA, resample at RESAMPLE_1X_SHA (both 40-hex,
# pushed; the same checkout is used when they are equal). Items of a source rate other than their own are derived
# from the held-out audio and joined by the noise and chirp items of benchmarks/data/parity_broadband.yaml. Each is compared by `parity_reference.py compare` under RUN_CONFIG (a run config YAML over
# the packaged one), with one verdict.
# Optional: REF_1X_SRC (clone source of the 1.x checkouts; default CHECKOUT_SRC, else GitHub), DATA_CACHE (default
# $WORK_ROOT/data-cache).
# Submit after step-prepare (placeholders, P-28; add --gres=gpu:1 and the GPU partition to run on cuda):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=48G --time=03:00:00 --job-name=orcd-parity \
#          --dependency=afterok:<prepare job> --output="$WORK_ROOT/orcd-parity-%j.out" \
#          --export=ALL,SHA=<40-hex>,REF_1X_SHA=<40-hex>,RESAMPLE_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,RUN_CONFIG=...,RESAMPLE_PAIRS=...,HF_TOKEN=...,FFMPEG_LIB=...] \
#          step-parity.sh
# Results in $WORK_ROOT/results/orcd-parity-<job>/: parity/ (items, outputs/, reference/, comparisons/, records/, and
# resample-<source>-<target>/ per pair), one <stage>.log per stage, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. A failed stage stops the script with a failing verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA RESAMPLE_1X_SHA
for sha in "$REF_1X_SHA" "$RESAMPLE_1X_SHA"; do
  [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA and RESAMPLE_1X_SHA are 40-hex commits" >&2; exit 2; }
done
orcd_setup parity ""
BENCH=librispeech-speaker-trials
PAIRS="${RESAMPLE_PAIRS:-16000:8000 44100:16000 22050:16000 11025:16000 16000:44100}"
DATA="${DATA_CACHE:-$WORK_ROOT/data-cache}"
PARITY="$OUT/parity"
ONE_X="$WORK/checkout-1x"
ONE_X_RS="$ONE_X"
[ "$RESAMPLE_1X_SHA" = "$REF_1X_SHA" ] || ONE_X_RS="$WORK/checkout-1x-resample"
STATUS=0
CHECKS=(--check embeddings "$PARITY/comparisons/embeddings.json" "$PARITY/outputs/embeddings.json" "$PARITY/reference/audio.embeddings/speechbrain.json")
mkdir -p "$PARITY/outputs" "$PARITY/records" "$DATA"

parity_verdict() {
  orcd_driver parity --out "$WORK/verdict.json" --status "$STATUS" "${CHECKS[@]}"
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
# one_x CHECKOUT ARGS...: the 1.x producer, run from CHECKOUT's own env.
one_x() {
  local checkout="$1"
  shift
  (cd "$checkout" && env -u VIRTUAL_ENV -u PYTHONPATH uv run --no-sync python "$WORK/checkout/benchmarks/parity_reference_1x.py" "$@")
}
# sync_one_x CHECKOUT SHA: clone, pin and `uv sync` a 1.x checkout.
sync_one_x() {
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$1" &&
    git -C "$1" checkout -q --detach "$2" &&
    [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] &&
    (cd "$1" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
}

set +e
stage items two_x items --benchmark "$BENCH" --backend speechbrain --data-cache "$DATA" --work "$WORK/items-work" \
  --out "$PARITY/embeddings-items.json"
stage run-embeddings two_x run --benchmark "$BENCH" --backend speechbrain --data-cache "$DATA" --work "$WORK/items-work" \
  --execution "$PROFILE" --items "$PARITY/embeddings-items.json" --sha "$SHA" --job "$JOB" \
  --out "$PARITY/outputs/embeddings.json"
for pair in $PAIRS; do
  S="${pair%%:*}"
  T="${pair##*:}"
  D="$PARITY/resample-$S-$T"
  mkdir -p "$D/outputs"
  CHECKS+=(--check "resample-$S-$T" "$D/comparisons/resample.json" "$D/outputs/resample.json" "$D/reference/signal.resample/numpy-sinc.json")
  stage "resample-items-$S-$T" two_x resample-items "$PARITY/embeddings-items.json" --target-rate "$T" \
    --source-rate "$S" --audio-dir "$WORK/audio-$S" --out "$D/items.json"
  stage "run-resample-$S-$T" two_x resample-run "$D/items.json" --execution "$PROFILE" --sha "$SHA" --job "$JOB" \
    --out "$D/outputs/resample.json"
done
DEVICE=$(orcd_driver get --file "$PARITY/outputs/embeddings.json" --key device)
stage sync-1x sync_one_x "$ONE_X" "$REF_1X_SHA"
[ "$ONE_X_RS" = "$ONE_X" ] || stage sync-1x-resample sync_one_x "$ONE_X_RS" "$RESAMPLE_1X_SHA"
stage reference-embeddings one_x "$ONE_X" --items "$PARITY/embeddings-items.json" --out "$PARITY/records/embeddings" \
  --device "$DEVICE"
stage convert-embeddings two_x convert "$PARITY/records/embeddings" --benchmark "$BENCH" --task audio.embeddings \
  --backend speechbrain --checkout-1x "$ONE_X" --alpha-sha "$REF_1X_SHA" --job "$JOB" --parity-dir "$PARITY"
stage compare-embeddings two_x compare "$PARITY/outputs/embeddings.json" ${RUN_CONFIG:+--config "$RUN_CONFIG"} \
  --reference "$PARITY/reference/audio.embeddings/speechbrain.json" --out "$PARITY/comparisons/embeddings.json"
for pair in $PAIRS; do
  S="${pair%%:*}"
  T="${pair##*:}"
  D="$PARITY/resample-$S-$T"
  stage "reference-resample-$S-$T" one_x "$ONE_X_RS" --items "$D/items.json" --out "$D/records" --device cpu
  stage "convert-resample-$S-$T" two_x convert "$D/records" --benchmark "$BENCH" --task signal.resample \
    --backend numpy-sinc --checkout-1x "$ONE_X_RS" --alpha-sha "$RESAMPLE_1X_SHA" --job "$JOB" --parity-dir "$D"
  stage "compare-resample-$S-$T" two_x compare "$D/outputs/resample.json" ${RUN_CONFIG:+--config "$RUN_CONFIG"} \
    --reference "$D/reference/signal.resample/numpy-sinc.json" --out "$D/comparisons/resample.json"
done
parity_verdict
