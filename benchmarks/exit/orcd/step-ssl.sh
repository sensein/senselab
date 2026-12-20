#!/bin/bash
# Step ssl (Tasks 14 and 14b): the `transformers` backend of `audio.embeddings` against 1.x on LibriSpeech (the output
# layer mean-pooled, and every hidden layer of every frame), the all-layers limit measured, and the batch-invariance run.
# TIER=cpu, on a CPU node: the logic, contract, env and usecase tests of packages/senselab/tests/audio/tasks/embeddings/
# on the cpu device. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the same
# tests on cpu and cuda, then the generated batch-invariance case of the backend.
# The usecase tests compare the first LibriSpeech test-clean utterances with a live 1.x run: REF_1X_SHA (alpha, 40-hex,
# pushed) and REF_1X_WHISPER_SHA (the head of alpha PR 649, which runs a Whisper-style model's encoder only) are each
# cloned and `uv sync`ed in their own checkouts, and their interpreters run benchmarks/ssl_embeddings_golden_1x.py.
# Each test is bounded at 900 s: it runs 1.x and loads a 1.5 B-parameter model. Never `-n`.
# The summary prints each passing test's output (-rP), which carries the parity differences and the limit peaks.
# PASS shows: parity tests passed for both models on every device (1.x run with TF32 off, recorded in the golden);
# `derived limit` lines at most the default pass bytes above the weights; `embedding-memory` lines (the ladder
# `benchmarks/fit_embedding_memory.py` fits the memory profile from); `float32 cost` lines (the median time of a 30 s
# item with TF32 off and with the process's flags, on the GPU); the batch-invariance case passed (gpu).
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 \
#          --job-name=orcd-ssl-cpu --output="$WORK_ROOT/orcd-ssl-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,REF_1X_SHA=<40-hex>,REF_1X_WHISPER_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-ssl.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
#          --time=04:00:00 --job-name=orcd-ssl-gpu --output="$WORK_ROOT/orcd-ssl-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,REF_1X_SHA=<40-hex>,REF_1X_WHISPER_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-ssl.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkouts; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-ssl-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log, sync-1x-whisper.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA REF_1X_WHISPER_SHA
for ref in "$REF_1X_SHA" "$REF_1X_WHISPER_SHA"; do
  [[ "$ref" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA and REF_1X_WHISPER_SHA are 40-hex commits" >&2; exit 2; }
done
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup ssl-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup ssl-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
sync_1x() {
  local sha="$1" dir="$2" log="$3"
  {
    git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$dir" &&
      git -C "$dir" checkout -q --detach "$sha" &&
      [ "$(git -C "$dir" rev-parse HEAD)" = "$sha" ] &&
      (cd "$dir" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
  } 2>&1 | tee "$OUT/$log"
  [ "${PIPESTATUS[0]}" = 0 ]
}
sync_1x "$REF_1X_SHA" "$WORK/checkout-1x" sync-1x.log || { echo "the 1.x checkout did not sync" >&2; exit 3; }
sync_1x "$REF_1X_WHISPER_SHA" "$WORK/checkout-1x-whisper" sync-1x-whisper.log ||
  { echo "the 1.x PR 649 checkout did not sync" >&2; exit 3; }
export SSL_EMBEDDINGS_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
export SSL_EMBEDDINGS_1X_WHISPER_PYTHON="$WORK/checkout-1x-whisper/.venv/bin/python"
TESTS=(packages/senselab/tests/audio/tasks/embeddings)
if [ "$TIER" = gpu ]; then
  TESTS+=("packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_audio.embeddings/transformers]")
fi
MARKS="logic or contract or env or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsxP --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-ssl" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
