#!/bin/bash
# Step localize-events (Task 29h). CLASS=cpu, run first: the pinned Qwen3-Omni processor alone, in the locked
# `vllm-video` env on a CPU node, on one small window's frames and audio as the backend's request names them
# (`localize_events_env_test.py`, no weights). CLASS=gpu: backend `vllm` of `video.localize_events` (Qwen3-Omni in
# vLLM's engine, locked `vllm-video` env) on a typed GPU node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the logic, contract
# and env tests of the task and of `signal.merge_windows`, the member parity against 1.x at #636's head, the generated
# batch-invariance case, and the `localize_events` pipeline over the synthetic clips of #636's design plus one public
# CC-BY clip with a planted event, its matched counts at tIoU 0.5 written to $OUT/conditions.json, and events after a gap
# in the frame times, their counts in $OUT/uneven.json, and videos too long for one request, in $OUT/split.json. The device's used memory is sampled
# every second while the tests run; its peak is $OUT/peak.json.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:<type>:1 --cpus-per-task=8 --mem=96G --time=04:00:00 \
#          --job-name=orcd-localize --output="$WORK_ROOT/orcd-localize-%j.out" \
#          --export=ALL,ALLOC_GUARD=<guard>,SHA=<40-hex>,REF_1X_SHA=<40-hex>,SHARED_HF=<hub cache>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-localize-events.sh
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=32G --time=01:00:00 --job-name=orcd-localize-cpu \
#          --output="$WORK_ROOT/orcd-localize-cpu-%j.out" \
#          --export=ALL,CLASS=cpu,SHA=<40-hex>,SHARED_HF=<hub cache>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-localize-events.sh
# Results in $WORK_ROOT/results/orcd-localize-events-<job>/: pytest.log, junit.xml, conditions.json, peak.json,
# nvidia-smi.csv. PASS: the last line is one JSON verdict with "pass": true, exit 0.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
if [ "${CLASS:-gpu}" = cpu ]; then
  orcd_need SHARED_HF
  orcd_setup localize-events-cpu "cpu" local
  export SENSELAB_CACHE="$WORK/cache"
  export HF_HOME="$SHARED_HF"
  set +e
  uv run --no-sync pytest packages/senselab/tests/video/localize_events_env_test.py -m "env or model" -p no:cacheprovider \
    -q -rfEsx --timeout=1800 --basetemp="$WORK/pytest-localize" -o log_cli=true --log-cli-level=WARNING \
    --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
  STATUS=${PIPESTATUS[0]}
  orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
  exit
fi
orcd_need ALLOC_GUARD REF_1X_SHA SHARED_HF
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
"$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
nvidia-smi -L
orcd_setup localize-events "gpu" local
export SENSELAB_CACHE="$WORK/cache"
export HF_HOME="$SHARED_HF"
# The pipeline's `video.standardize` runs in its locked pixi `ffmpeg` env: `pixi` from its pinned release, as
# step-standardize.sh fetches it.
PIXI_VERSION="${PIXI_VERSION:-0.49.0}"
PIXI_SHA256="${PIXI_SHA256:-a9ca484f187a006f1ac850bea1ce465dd0941c73a8b9f0458787a5557e665a2c}"
PIXI_DIR="$WORK/pixi"
mkdir -p "$PIXI_DIR"
uv run --no-sync python -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
  "https://github.com/prefix-dev/pixi/releases/download/v$PIXI_VERSION/pixi-x86_64-unknown-linux-musl.tar.gz" "$PIXI_DIR/pixi.tgz"
echo "$PIXI_SHA256  $PIXI_DIR/pixi.tgz" | sha256sum -c - || exit 2
tar -xzf "$PIXI_DIR/pixi.tgz" -C "$PIXI_DIR"
export PATH="$PIXI_DIR:$PATH" PIXI_CACHE_DIR="$WORK_ROOT/pixi-cache"
pixi --version | tee "$OUT/pixi.txt"
git fetch -q origin "$REF_1X_SHA"
mkdir -p "$WORK/ref-1x"
git archive "$REF_1X_SHA" src/senselab/video/tasks/event_localization | tar -x -C "$WORK/ref-1x"
export LOCALIZE_1X_DIR="$WORK/ref-1x/src/senselab/video/tasks/event_localization"
CC_CLIP=$(uv run --no-sync python -c '
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
m = DataManifest.load("benchmarks/manifests/big-buck-bunny-360p-10s.yaml")
print(next(iter(fetch(m, cache_root=default_cache_root()).values())))')
export LOCALIZE_CLIPS="$WORK/clips" LOCALIZE_RESULTS="$OUT/conditions.json" LOCALIZE_UNEVEN_RESULTS="$OUT/uneven.json" LOCALIZE_SPLIT_RESULTS="$OUT/split.json"
uv run --no-project --with "av==19.1.0" --with numpy python benchmarks/localize_events_clips.py "$LOCALIZE_CLIPS" --cc "$CC_CLIP"
cp "$LOCALIZE_CLIPS/manifest.json" "$OUT/manifest.json"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 1 > "$OUT/nvidia-smi.csv" &
SAMPLER=$!
TESTS=(packages/senselab/tests/video/localize_events_test.py packages/senselab/tests/video/localize_events_parity_test.py
  packages/senselab/tests/video/localize_events_env_test.py
  packages/senselab/tests/signal/merge_windows_test.py packages/senselab/tests/pipelines/localize_events_pipeline_test.py
  packages/senselab/tests/video/localize_events_usecase_test.py packages/senselab/tests/video/localize_events_uneven_model_test.py
  packages/senselab/tests/video/localize_events_split_model_test.py
  "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_video.localize_events/vllm]")
set +e
uv run --no-sync pytest "${TESTS[@]}" -m "logic or contract or env or usecase or gpu or model" -p no:cacheprovider -q \
  -rfEsx --durations=25 --timeout=7200 --basetemp="$WORK/pytest-localize" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
kill "$SAMPLER"
uv run --no-sync python -c '
import json, sys
rows = [line.split(",") for line in open(sys.argv[1]) if line.strip()]
print(json.dumps({"peak_used_mib": max(int(r[0]) for r in rows), "total_mib": int(rows[0][1])}))' "$OUT/nvidia-smi.csv" | tee "$OUT/peak.json"
cat "$OUT/conditions.json" 2>/dev/null
orcd_driver suite --out "$WORK/verdict.json" --tier gpu --junit "$OUT/junit.xml" --status "$STATUS"
