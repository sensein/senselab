#!/bin/bash
# The public files of step-localize-times.sh: benchmarks/localize_events_times.py fetch, in a CPU job with network. About
# 1.1 GB, by the manifests perception-test-actions, meva-school-g419-door and meva-school-g419-door-2 of
# benchmarks/manifests (all CC BY 4.0). Files already there are checked again and not downloaded.
# Submit before step-localize-times.sh, with the same WORK_ROOT (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=16G --time=01:00:00 --job-name=orcd-localize-fetch \
#          --output="$WORK_ROOT/orcd-localize-fetch-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-localize-fetch.sh
# The files are left in $WORK_ROOT/data-cache; the log is in $WORK_ROOT/results/orcd-localize-fetch-<job>/fetch.log.
# PASS: every file has the size and sha256 of its manifest, and the videos are the ones the script's rule chooses. The
# last line is one JSON verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup localize-fetch "" local
export SENSELAB_CACHE="$WORK/cache" SENSELAB_DATA_CACHE="$WORK_ROOT/data-cache"
set +e
uv run --no-sync python benchmarks/localize_events_times.py fetch 2>&1 | tee "$OUT/fetch.log"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" = 0 ]; then
  echo '{"pass": true, "failed": [], "checks": 1}'
else
  echo '{"pass": false, "failed": ["a public file is missing or is not the pinned one; see fetch.log"], "checks": 1}'
fi | tee "$WORK/verdict.json"
exit "$STATUS"
