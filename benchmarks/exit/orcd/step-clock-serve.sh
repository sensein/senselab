#!/bin/bash
# Step clock-serve: packages/senselab/tests/pipelines/clock_chain_test.py on the site profile's `cpu` class through its
# Slurm substrate. This CPU job is the coordinator; each pool worker is a Slurm job of its own. pytest's base temp is
# under $WORK, which every worker reaches. At most 3600 s per test. Never `-n`.
# Submit (placeholders, P-28; the partition from `orcd_submit.py --plan`):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=16G --time=02:00:00 --job-name=orcd-clock-serve \
#          --output="$WORK_ROOT/orcd-clock-serve-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-clock-serve.sh
# Results in $WORK_ROOT/results/orcd-clock-serve-<job>/: pytest.log, junit.xml, workers.txt (each worker job's node).
# PASS: the last line is one JSON verdict with "pass": true, exit 0: every test passed and a worker ran on a node other
# than the coordinator's.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup clock-serve "cpu"
export SENSELAB_CACHE="$WORK/cache"
STARTED="$(date +%Y-%m-%dT%H:%M:%S)"
set +e
uv run --no-sync pytest packages/senselab/tests/pipelines/clock_chain_test.py -p no:cacheprovider -m "logic or contract" \
  -v --timeout 3600 -o log_cli=true --log-cli-level=WARNING --basetemp="$WORK/pytest-tmp" --junitxml="$OUT/junit.xml" \
  2>&1 | tee "$OUT/pytest.log"
rc=${PIPESTATUS[0]}
sacct -u "$USER" -S "$STARTED" -X -n -P -o JobID,JobName,Partition,NodeList,State | grep -v "orcd-clock-serve" > "$OUT/workers.txt"
HERE="$(hostname -s)"
OTHER=$(awk -F'|' -v here="$HERE" '$4 != "" && $4 != here { n++ } END { print n + 0 }' "$OUT/workers.txt")
WORKERS=$(wc -l < "$OUT/workers.txt")
PASS=false
[ "$rc" = 0 ] && [ "$OTHER" -ge 1 ] && PASS=true
printf '{"pass": %s, "pytest_rc": %s, "coordinator": "%s", "worker_jobs": %s, "workers_on_other_nodes": %s}\n' \
  "$PASS" "$rc" "$HERE" "$WORKERS" "$OTHER" > "$WORK/verdict.json"
tail -n 1 "$WORK/verdict.json"
[ "$PASS" = true ]
