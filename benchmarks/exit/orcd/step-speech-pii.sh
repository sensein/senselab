#!/bin/bash
# Step speech-pii (Task 29c), on a typed GPU node (ALLOC_GUARD, the orcd-remote allocation guard, run first).
# MODE=memory: `text.pii_spans` on backend $BACKEND (transformers or vllm) alone, the pinned model on real weights,
#   the card's used memory sampled every second; its peak is $OUT/peak.json and the worker's request peaks
#   $OUT/request-peak.json (`pii_spans_memory_test.py`). R-268: the transformers path must show at most 40 GiB.
# MODE=usecase: the `speech_pii` pipeline on the public CC-BY clip of benchmarks/manifests/wikitongues-simon-cumbrian.yaml
#   with `text.pii_spans` on stack $BACKEND; what it found is $OUT/evidence.json, the card's peak $OUT/peak.json.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G --time=04:00:00 \
#          --job-name=orcd-speech-pii --output="$WORK_ROOT/orcd-speech-pii-%j.out" \
#          --export=ALL,MODE=<memory|usecase>,BACKEND=<transformers|vllm>,ALLOC_GUARD=<guard>,SHA=<40-hex>,SHARED_HF=<hub cache>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-speech-pii.sh
# Results in $WORK_ROOT/results/orcd-speech-pii-<job>/: pytest.log, junit.xml, peak.json, nvidia-smi.csv and the
# evidence file of the mode. PASS: the last line is one JSON verdict with "pass": true, exit 0.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need ALLOC_GUARD SHARED_HF MODE BACKEND
"$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
nvidia-smi -L
orcd_setup speech-pii "gpu" local
export SENSELAB_CACHE="$WORK/cache"
export HF_HOME="$SHARED_HF"
if [ "$MODE" = usecase ]; then
  CLIP=$(uv run --no-sync python -c '
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
m = DataManifest.load("benchmarks/manifests/wikitongues-simon-cumbrian.yaml")
print(next(iter(fetch(m, cache_root=default_cache_root()).values())))')
  export SPEECH_PII_CLIP="$CLIP" SPEECH_PII_RESULTS="$OUT/evidence.json" SPEECH_PII_STACK="$BACKEND"
  TEST=packages/senselab/tests/pipelines/speech_pii_usecase_test.py
else
  export PII_SPANS_BACKEND="$BACKEND" PII_SPANS_PEAK="$OUT/request-peak.json"
  TEST=packages/senselab/tests/text/tasks/pii_spans/pii_spans_memory_test.py
fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 1 > "$OUT/nvidia-smi.csv" &
SAMPLER=$!
set +e
uv run --no-sync pytest "$TEST" -m "usecase or env or model or gpu" -p no:cacheprovider -q -rfEsx --durations=10 \
  --timeout=7200 --basetemp="$WORK/pytest-speech-pii" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
kill "$SAMPLER"
uv run --no-sync python -c '
import json, sys
rows = [line.split(",") for line in open(sys.argv[1]) if line.strip()]
print(json.dumps({"peak_used_mib": max(int(r[0]) for r in rows), "total_mib": int(rows[0][1])}))' "$OUT/nvidia-smi.csv" | tee "$OUT/peak.json"
cat "$OUT/evidence.json" "$OUT/request-peak.json" 2>/dev/null
orcd_driver suite --out "$WORK/verdict.json" --tier gpu --junit "$OUT/junit.xml" --status "$STATUS"
