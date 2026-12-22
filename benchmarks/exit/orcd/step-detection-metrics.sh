#!/bin/bash
# Step detection-metrics (Task 29g): `metrics.interval_detection` and `metrics.event_detection` against 1.x of PR #636.
# CPU node: the logic, contract and usecase tests of packages/senselab/tests/metrics/detection_test.py. The usecase
# tests run the 1.x `video/tasks/event_localization/metrics.py` of REF_1X_SHA (the head of PR #636, 40-hex, pushed;
# cloned and checked out, not installed: the module imports only the standard library) on 300 random recordings each.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=16G --time=01:00:00 --job-name=orcd-detection \
#          --output="$WORK_ROOT/orcd-detection-%j.out" \
#          --export=ALL,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-detection-metrics.sh
# Results in $WORK_ROOT/results/orcd-detection-metrics-<job>/: pytest.log, junit.xml.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
orcd_setup detection-metrics "" local
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" fetch -q origin "$REF_1X_SHA" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ]
} 2>&1 | tee "$OUT/clone-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout is not at $REF_1X_SHA" >&2; exit 3; }
export SENSELAB_CACHE="$WORK/cache"
export DETECTION_1X_METRICS="$WORK/checkout-1x/src/senselab/video/tasks/event_localization/metrics.py"
uv run --no-sync pytest packages/senselab/tests/metrics/detection_test.py -m "logic or contract or usecase" \
  -p no:cacheprovider -q -rfEsxP --timeout=600 --basetemp="$WORK/pytest-detection" \
  -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
