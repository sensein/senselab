#!/bin/bash
# Step crop-video: `signal.windows`, `signal.crop` and `multimodal.demux` over a `Video` and its clips, their `pyav`
# backends in the locked `av` env, on a CPU node: the logic, contract and env tests of the touched files, the 1.x parity
# of the frame-sampling rule (MARK_1X), the cost of the clip digest per minute of 720p30 video and a crop's per-item time
# and memory at 1 and 100 items. No model, no GPU, no dataset. At most 900 s per test. Never `-n`.
# Submit (placeholders, P-28; the partition comes from the site profile and `orcd_submit.py --plan`):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 --job-name=orcd-crop-video \
#          --output="$WORK_ROOT/orcd-crop-video-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" step-crop-video.sh
# Results in $WORK_ROOT/results/orcd-crop-video-<job>/: pytest.log, junit.xml, frame_sampling.json, frame_digest_cost.json,
# crop_scale.json, cpu.txt.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. Numbers it must show: the independent digest of every
# clip equal to its frames_root, the MP4 and the Matroska clip of one span with one frames_root at 25 and 30 fps, 13 of 13
# frame-sampling cases equal to 1.x, 1800 frames in frame_digest_cost.json and 0 failed items in crop_scale.json.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
MARK_1X="${MARK_1X:-5807154f8cb21f676d2a61e23038b3128a61e492}"
export SYNC_ARGS="${SYNC_ARGS:---locked --group dev --group benchmarks --group test}"
orcd_setup crop-video "" local
export SENSELAB_CACHE="$WORK/cache"
mkdir -p "$WORK/tmp"
export TMPDIR="$WORK/tmp"
git fetch -q "${REF_1X_SRC:-https://github.com/sensein/senselab}" feat/video-ssl-embeddings
git cat-file -e "$MARK_1X^{commit}"
git show "$MARK_1X:src/senselab/video/tasks/ssl_embeddings/api.py" > "$WORK/ssl_embeddings_api_1x.py"
export SENSELAB_FRAME_DIGEST_COST="$OUT/frame_digest_cost.json" SENSELAB_CROP_SCALE="$OUT/crop_scale.json"
(lscpu | grep -i "model name") | tee "$OUT/cpu.txt"
set +e
uv run --no-sync python benchmarks/exit/frame_sampling_1x.py --source "$WORK/ssl_embeddings_api_1x.py" | tee "$OUT/frame_sampling.json"
SAMPLING=${PIPESTATUS[0]}
MARKS="logic or contract or env or model"
uv run --no-sync pytest packages/senselab/tests/signal/video_pyav_env_test.py packages/senselab/tests/signal/crop_video_test.py \
  packages/senselab/tests/signal/windows_video_test.py packages/senselab/tests/signal/crop_test.py \
  packages/senselab/tests/signal/windows_test.py packages/senselab/tests/signal/crop_video_runtime_test.py \
  packages/senselab/tests/multimodal \
  packages/senselab-core/tests/runtime/blobs_test.py packages/senselab-core/tests/kernel/media_test.py \
  packages/senselab-core/tests/kernel/sequenced_test.py packages/senselab-core/tests/runtime/execution/video_inputs_test.py \
  packages/senselab-core/tests/testing/contracts_test.py \
  -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-crop-video" -o log_cli=true --log-cli-level=WARNING -o junit_family=xunit1 \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
if grep -E "^SKIPPED.*(video_pyav_env|demux_pyav_env)" "$OUT/pytest.log"; then
  echo "an env test skipped" >&2
  STATUS=1
fi
if [ "$SAMPLING" != 0 ]; then
  STATUS=1
fi
for measured in frame_digest_cost crop_scale; do
  if [ ! -s "$OUT/$measured.json" ]; then
    echo "$measured was not measured" >&2
    STATUS=1
  fi
done
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
