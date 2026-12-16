#!/bin/bash
# Step voice (Tasks 13 and 13b): the `audio.voice_features` suite on a CPU node, its `praat` (FCPE and Praat) and
# `opensmile` envs built from their locks by the real workers, and the LibriSpeech parity against 1.x. The logic, contract and env tests of
# packages/senselab/tests/audio/tasks/voice_features/ run, then its usecase test, which compares the first LibriSpeech
# test-clean utterances with a live 1.x run: REF_1X_SHA (40-hex, pushed) is cloned and `uv sync`ed in its own checkout,
# and its interpreter runs benchmarks/voice_features_golden_1x.py. At most 900 s per test. Never `-n`.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 \
#          --job-name=orcd-voice --output="$WORK_ROOT/orcd-voice-%j.out" \
#          --export=ALL,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-voice.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-voice-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
orcd_setup voice "" local
export SENSELAB_CACHE="$WORK/cache"
ONE_X="$WORK/checkout-1x"
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$ONE_X" &&
    git -C "$ONE_X" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$ONE_X" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$ONE_X" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
export VOICE_FEATURES_1X_PYTHON="$ONE_X/.venv/bin/python" VOICE_FEATURES_1X_CHECKOUT="$ONE_X"
uv run --no-sync pytest packages/senselab/tests/audio/tasks/voice_features -m "logic or contract or env or usecase" \
  -p no:cacheprovider -q -rfEsx --durations=25 --timeout=900 --basetemp="$WORK/pytest-voice" \
  -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
