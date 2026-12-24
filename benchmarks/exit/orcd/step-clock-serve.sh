#!/bin/bash
# Step clock-serve: packages/senselab/tests/pipelines/clock_chain_test.py on the site profile's `cpu` class through its
# Slurm substrate. This CPU job is the coordinator; each pool worker is a Slurm job of its own, on WORKER_PARTITION
# when given (the partition `orcd_submit.py --plan` says fits now), else the class's. pytest's base temp is under $WORK,
# which every worker reaches. At most 3600 s per test. Never `-n`. A worker of this run still pending after PENDING_S
# (default 900) stops the run with a "pool worker pending in queue" verdict; this run's workers left on exit are
# cancelled.
# Submit (placeholders, P-28; the partitions from `orcd_submit.py --plan`):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=16G --time=02:00:00 --job-name=orcd-clock-serve \
#          --output="$WORK_ROOT/orcd-clock-serve-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",WORKER_PARTITION="$CPU_PARTITION" \
#          step-clock-serve.sh
# Results in $WORK_ROOT/results/orcd-clock-serve-<job>/: pytest.log, junit.xml, workers.txt (this run's pool worker
# jobs: id, name, partition, node, state).
# PASS: the last line is one JSON verdict with "pass": true, exit 0: every test passed and a worker ran on a node other
# than the coordinator's.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup clock-serve "cpu"
export SENSELAB_CACHE="$WORK/cache"
PENDING_S="${PENDING_S:-900}"
POLL_S="${POLL_S:-30}"
STARTED="$(date +%Y-%m-%dT%H:%M:%S)"
ROOT="$WORK/pytest-tmp"
mkdir -p "$ROOT"

# OWN keeps the rows whose second field starts with one of the space-separated prefixes in `p`.
OWN='BEGIN { n = split(p, want, " ") } { for (i = 1; i <= n; i++) if (index($2, want[i]) == 1) { print; break } }'
# own_jobs: `id|name|state|reason` of each live Slurm job of a pool this run made (named by its pool's prefix).
own_jobs() {
  local prefixes
  prefixes=$(orcd_driver pool-prefixes --root "$ROOT")
  [ -n "$prefixes" ] || return 0
  squeue -h -u "$USER" -o '%i|%j|%T|%r' | awk -F'|' -v p="$(echo $prefixes)" "$OWN"
}

clock_serve_exit() {
  local rc=$?
  own_jobs | cut -d'|' -f1 | while read -r id; do [ -n "$id" ] && scancel "$id"; done
  (exit "$rc")
  orcd_exit
}
trap clock_serve_exit EXIT

set +e
uv run --no-sync pytest packages/senselab/tests/pipelines/clock_chain_test.py -p no:cacheprovider -m "logic or contract" \
  -v --timeout 3600 -o log_cli=true --log-cli-level=WARNING --basetemp="$WORK/pytest-tmp" --junitxml="$OUT/junit.xml" \
  > "$OUT/pytest.log" 2>&1 &
PYTEST=$!
declare -A SEEN
STUCK=""
while kill -0 "$PYTEST" 2>/dev/null; do
  sleep "$POLL_S"
  while IFS='|' read -r id name state reason; do
    [ "$state" = PENDING ] || { unset "SEEN[$id]"; continue; }
    SEEN[$id]="${SEEN[$id]:-$SECONDS}"
    if [ $((SECONDS - SEEN[$id])) -ge "$PENDING_S" ]; then
      STUCK="job $id ($name) pending $((SECONDS - SEEN[$id])) s: $reason"
    fi
  done < <(own_jobs)
  if [ -n "$STUCK" ]; then
    kill "$PYTEST"
    break
  fi
done
wait "$PYTEST"
rc=$?
PREFIXES=$(orcd_driver pool-prefixes --root "$ROOT")
sacct -u "$USER" -S "$STARTED" -X -n -P -o JobID,JobName,Partition,NodeList,State \
  | awk -F'|' -v p="$(echo $PREFIXES)" "$OWN" > "$OUT/workers.txt"
HERE="$(hostname -s)"
OTHER=$(awk -F'|' -v here="$HERE" '$4 != "" && $4 != "None assigned" && $4 != here { n++ } END { print n + 0 }' "$OUT/workers.txt")
WORKERS=$(wc -l < "$OUT/workers.txt")
if [ -n "$STUCK" ]; then
  printf '{"pass": false, "failed": ["pool worker pending in queue: %s"], "coordinator": "%s", "worker_jobs": %s}\n' \
    "$STUCK" "$HERE" "$WORKERS" > "$WORK/verdict.json"
else
  PASS=false
  [ "$rc" = 0 ] && [ "$OTHER" -ge 1 ] && PASS=true
  printf '{"pass": %s, "pytest_rc": %s, "coordinator": "%s", "worker_jobs": %s, "workers_on_other_nodes": %s}\n' \
    "$PASS" "$rc" "$HERE" "$WORKERS" "$OTHER" > "$WORK/verdict.json"
fi
tail -n 1 "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
