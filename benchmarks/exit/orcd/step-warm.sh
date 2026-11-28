#!/bin/bash
# Step warm: warm-pool measurements on a CPU node, at the head SHA (`benchmarks/scale/warm_pool.py`). For fake.echo and
# signal.resample: SMALL (default 100) and LARGE (default 10000) items with one job per record, and SMALL items with
# JOBS (default 8) jobs per record, each run alone into a cache root of its own, its pool workers processes of this
# allocation. Each run records queue-to-claim wait, each pool worker's peak RSS and per-job time.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-warm --output="$WORK_ROOT/orcd-warm-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,SMALL,LARGE,JOBS] \
#          step-warm.sh
# Results in $WORK_ROOT/results/orcd-warm-<job>/: one <task>-<items>-<jobs>.json per run, runs.log, verdict.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. Its rows, per task: `wait`, the median wait at SMALL
# items under the profile's pool.poll_s; `peak`, the largest worker peak at LARGE within RSS_RATIO of SMALL; `slope`,
# the per-job slope from 1 to JOBS jobs under the interquartile range of per-job time at 1 job. A failing row is a pydra
# follow-up (phase-4 plan, Task 0 Step 5), so read the rows, not only the verdict.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup warm "" local
SMALL="${SMALL:-100}"
LARGE="${LARGE:-10000}"
JOBS="${JOBS:-8}"
RSS_RATIO=1.2 # the phase-4 plan's bound on peak growth (Task 0 Step 5)
ECHO_VARY='salt="s0","s1","s2","s3","s4","s5","s6","s7"'
RESAMPLE_VARY='target_rate=8000,11025,16000,22050,24000,32000,44100,48000'
set +e
measure() { # TASK PARAMS VARY ITEMS JOBS
  local name="$1-$4-$5"
  echo "run $name: start $(date +%T)"
  SENSELAB_CACHE="$WORK/cache-$name" uv run --no-sync python benchmarks/scale/warm_pool.py run --profile "$PROFILE" \
    --task "$1" --params "$2" --vary "$3" --items "$4" --jobs "$5" --data "$WORK/data" --out "$OUT/$name.json" \
    2>&1 | tail -n 1
  echo "run $name: status ${PIPESTATUS[0]} end $(date +%T)"
}
{
  for items_jobs in "$SMALL 1" "$LARGE 1" "$SMALL $JOBS"; do
    set -- $items_jobs
    PYTHONPATH="benchmarks/scale/fake_stack${PYTHONPATH:+:$PYTHONPATH}" \
      measure fake.echo '{"salt": "x"}' "$ECHO_VARY" "$1" "$2"
    measure signal.resample '{"target_rate": 8000}' "$RESAMPLE_VARY" "$1" "$2"
  done
} 2>&1 | tee "$OUT/runs.log"
uv run --no-sync python benchmarks/scale/warm_pool.py verdict --small "$SMALL" --large "$LARGE" --jobs "$JOBS" \
  --rss-ratio "$RSS_RATIO" "$OUT"/*.json > "$WORK/verdict.json"
cat "$WORK/verdict.json"
grep -q '"pass": true' "$WORK/verdict.json"
