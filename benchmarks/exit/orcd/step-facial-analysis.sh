#!/bin/bash
# Step facial-analysis: `video.tiles` (`opencv`), `video.face_landmarks` (`mediapipe`), `video.gaze` (host) and
# `video.facial_affect` (`pyfeat`) in their locked envs on the pinned models, over a call made of a photograph in the
# repository, against 1.x.
# TIER=cpu, on a CPU node: the logic, contract, env and usecase tests on the cpu device.
# TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the same tests on cuda, and
# the generated batch-invariance cases of the three backends.
# The locks `opencv`, `mediapipe-face` and `pyfeat` are made first and committed (scripts/lock_envs.py), and their
# license records (scripts/check_licenses.py).
# The usecase test runs 1.x live: REF_1X_SHA (40-hex, on alpha) is cloned and `uv sync`ed in its own checkout, whose
# interpreter runs benchmarks/video_facial_golden_1x.py and builds 1.x's own MediaPipe and py-feat envs.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 --job-name=orcd-face-cpu \
#          --output="$WORK_ROOT/orcd-face-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-facial-analysis.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=03:00:00 \
#          --job-name=orcd-face-gpu --output="$WORK_ROOT/orcd-face-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-facial-analysis.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-facial-analysis-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# The summary prints each passing test's output (-rP), which carries the largest differences from 1.x.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup facial-analysis-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup facial-analysis-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" fetch -q origin "$REF_1X_SHA" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
export VIDEO_FACIAL_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
VIDEO=packages/senselab/tests/video
TESTS=("$VIDEO"/{tile_rows,tile_frames,tiles,face_landmarks,gaze,facial_affect,facial_analysis_env}_test.py
  packages/senselab/tests/multimodal/frames_scan_test.py packages/senselab/tests/signal/crop_video_runtime_test.py
  packages/senselab-core/tests/testing/contracts_test.py packages/senselab/tests/env_group_locks_test.py
  packages/senselab/tests/env_licenses_test.py packages/senselab/tests/worker_modules_test.py
  packages/senselab/tests/api_test.py)
if [ "$TIER" = gpu ]; then
  for backend in video.tiles/opencv video.face_landmarks/mediapipe video.facial_affect/pyfeat; do
    TESTS+=("packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_$backend]")
  done
fi
MARKS="logic or contract or env or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsxP --durations=25 \
  --timeout=1800 --basetemp="$WORK/pytest-facial-analysis" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
