#!/bin/bash
# Step face-embeddings: `video.face_boxes` (`mediapipe` and `yunet`, each in its locked env) and `video.face_embeddings` (`sface`) in their locked
# `opencv-face` env on the pinned YuNet and SFace weights, over videos made of a public portrait (NASA) that the tests
# fetch, against 1.x. On a CPU node: the models have no other device. It runs the logic, contract, env and usecase tests
# and the generated batch-invariance cases. A portrait that cannot be fetched fails the step.
# Both models are refused by default: the test that goes through the public call accepts them by their ids.
# The lock `opencv-face` is made first and committed (scripts/lock_envs.py), and its license records
# (scripts/check_licenses.py).
# The usecase test runs 1.x live: REF_1X_SHA (40-hex, on alpha) is cloned and `uv sync`ed in its own checkout, whose
# interpreter runs benchmarks/video_face_embeddings_golden_1x.py.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=01:30:00 --job-name=orcd-face-emb \
#          --output="$WORK_ROOT/orcd-face-emb-%j.out" \
#          --export=ALL,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-face-embeddings.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-face-embeddings-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# The summary prints each passing test's output (-rP): the largest differences from 1.x; which heights of a face
# are found at each `tile_width`; and what is found of a face that the edge cuts.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
export HF_HUB_DISABLE_TELEMETRY=1
export SENSELAB_FACE_PORTRAIT_REQUIRED=1
orcd_setup face-embeddings "" local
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
# 1.x downloads with urllib, and uv's CPython finds no root certificates on some nodes: it alone is given certifi's.
PYTHON_1X="$WORK/checkout-1x/.venv/bin/python"
export VIDEO_FACIAL_1X_PYTHON="$WORK/python-1x"
cat > "$VIDEO_FACIAL_1X_PYTHON" <<WRAPPER
#!/bin/bash
export SSL_CERT_FILE="$("$PYTHON_1X" -c 'import certifi; print(certifi.where())')"
export SENSELAB_CACHE="$WORK/cache-1x"
exec "$PYTHON_1X" "\$@"
WRAPPER
chmod +x "$VIDEO_FACIAL_1X_PYTHON"
TESTS=(packages/senselab/tests/video/face_{boxes,boxes_mediapipe,embeddings,embeddings_env}_test.py packages/senselab/tests/env_licenses_test.py
  "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_sface]"
  "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_video.face_boxes/mediapipe]"
  "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_yunet]")
uv run --no-sync pytest "${TESTS[@]}" -m "logic or contract or env or usecase or gpu or model" -p no:cacheprovider \
  -q -rfEsxP --durations=25 --timeout=1800 --basetemp="$WORK/pytest-face-embeddings" \
  -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "${PIPESTATUS[0]}"
