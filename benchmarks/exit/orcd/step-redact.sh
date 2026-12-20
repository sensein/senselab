#!/bin/bash
# Step redact (Task 29a): `audio.redact` against 1.x `plan_redactions` and `apply_redactions` on LibriSpeech utterances, and
# its logic, contract and usecase tests, on a CPU node. No model, no GPU. REF_1X_SHA is a commit of alpha (40-hex, pushed;
# default c4bb902b71725dd758dfad92b9f6fc182c71fef6, the 1.x parent of the Task 1 mark), cloned and `uv sync`ed in its own
# checkout, whose interpreter runs benchmarks/redact_golden_1x.py. A checkout that cannot import
# `senselab.audio.tasks.redaction` (a 2.x commit) is refused with exit 3 before pytest. At most 900 s per test. Never `-n`.
# Submit (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 --job-name=orcd-redact \
#          --output="$WORK_ROOT/orcd-redact-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" step-redact.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default `--locked`).
# Results in $WORK_ROOT/results/orcd-redact-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# Numbers it must show (junit properties): `rows` with fewer rows than extents on every utterance, and
# `max_bleep_difference` within the run config's `samples` threshold.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
REF_1X_SHA="${REF_1X_SHA:-c4bb902b71725dd758dfad92b9f6fc182c71fef6}"
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
orcd_setup redact "" local
export SENSELAB_CACHE="$WORK/cache"
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
export REDACT_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
"$REDACT_1X_PYTHON" -c "import senselab.audio.tasks.redaction" || { echo "REF_1X_SHA is not a 1.x commit" >&2; exit 3; }
MARKS="logic or contract or env or limits or usecase"
uv run --no-sync pytest packages/senselab/tests/audio/tasks/redact -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-redact" -o log_cli=true --log-cli-level=WARNING -o junit_family=xunit1 \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
