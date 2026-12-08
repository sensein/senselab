#!/bin/bash
# Step datapath: the coordinator's cost per job at three recording lengths, on a CPU node, at the head SHA
# (`benchmarks/datapath/coordinator_cost.py`, config `benchmarks/datapath/datapath.yaml`). Each length runs alone, in a
# process of its own, into a cache root of its own, its pool workers processes of this allocation.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-datapath --output="$WORK_ROOT/orcd-datapath-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,REQUIRE_CONSTANT=1] \
#          step-datapath.sh
# Results in $WORK_ROOT/results/orcd-datapath-<job>/: one len-<s>.json per length, runs.log, table.md, verdict.json.
# PASS: every length's run finished; with REQUIRE_CONSTANT=1, also per-job payload and read bytes constant across the
# lengths. The table is the evidence either way.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_setup datapath "" local
CONFIG=benchmarks/datapath/datapath.yaml
BENCH=benchmarks/datapath/coordinator_cost.py
set +e
{
  for length in $(uv run --no-sync python "$BENCH" lengths --config "$CONFIG"); do
    echo "run $length: start $(date +%T)"
    SENSELAB_CACHE="$WORK/cache-$length" uv run --no-sync python "$BENCH" run --profile "$PROFILE" --config "$CONFIG" \
      --length-s "$length" --root "$WORK/run-$length" --out "$OUT/len-$length.json" 2>&1 | tail -n 1
    echo "run $length: status ${PIPESTATUS[0]} end $(date +%T)"
  done
} 2>&1 | tee "$OUT/runs.log"
uv run --no-sync python "$BENCH" verdict --config "$CONFIG" ${REQUIRE_CONSTANT:+--require-constant} "$OUT"/len-*.json \
  > "$OUT/judged.txt"
rc=$?
head -n -1 "$OUT/judged.txt" | tee "$OUT/table.md"
tail -n 1 "$OUT/judged.txt" > "$WORK/verdict.json"
cat "$WORK/verdict.json"
exit "$rc"
