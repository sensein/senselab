#!/bin/bash
# Step video-embeddings (Task 29f): the `transformers` backend of `video.embeddings` in its locked `video-transformers`
# env on the pinned default model (V-JEPA 2 ViT-L, fpc64, 256 px), over a public CC-BY clip, against 1.x of PR #646.
# TIER=cpu, on a CPU node: the logic, contract, env and usecase tests of packages/senselab/tests/video on the cpu device.
# TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the same tests on cuda,
# the generated batch-invariance case of the backend, and the peak device memory of one clip of the model's own 64
# frames, written to $OUT/peak.json.
# TIER=batch, on a typed H100 node as gpu: the generated batch-invariance case and the env tests of embeddings_env_test.py
# alone, without 1.x; if all pass, the run's record for `batch_invariance` in data/catalogue.yaml is printed and written
# to $OUT/batch_evidence.json.
# The usecase test compares three clips of the clip file with a live 1.x run: REF_1X_SHA (the head of PR #646, 40-hex,
# pushed) is cloned and `uv sync`ed in its own checkout, whose interpreter runs benchmarks/video_ssl_embeddings_golden_1x.py.
# Each test is bounded at 1800 s: it runs 1.x and loads a 300 M-parameter model. Never `-n`.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 --job-name=orcd-vemb-cpu \
#          --output="$WORK_ROOT/orcd-vemb-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-video-embeddings.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=04:00:00 \
#          --job-name=orcd-vemb-gpu --output="$WORK_ROOT/orcd-vemb-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-video-embeddings.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=01:30:00 \
#          --job-name=orcd-vemb-batch --output="$WORK_ROOT/orcd-vemb-batch-%j.out" \
#          --export=ALL,TIER=batch,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-video-embeddings.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-video-embeddings-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log, peak.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# The summary prints each passing test's output (-rP), which carries the parity differences.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
TIER="${TIER:?TIER is cpu, gpu or batch}"
if [ "$TIER" != batch ]; then
  orcd_need REF_1X_SHA
  [[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
fi
case "$TIER" in
  cpu) orcd_setup video-embeddings-cpu "" local ;;
  gpu | batch)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup "video-embeddings-$TIER" "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu, gpu or batch" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
export SENSELAB_VIDEO_EMBEDDINGS_PEAK="$OUT/peak.json"
set +e
if [ "$TIER" != batch ]; then
  {
    git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
      git -C "$WORK/checkout-1x" fetch -q origin "$REF_1X_SHA" &&
      git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
      [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
      (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
  } 2>&1 | tee "$OUT/sync-1x.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
  export VIDEO_SSL_EMBEDDINGS_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
fi
TESTS=(packages/senselab/tests/video/embeddings_test.py packages/senselab/tests/video/embeddings_model_test.py
  packages/senselab/tests/video/embeddings_env_test.py packages/senselab/tests/video/embeddings_parity_test.py
  packages/senselab/tests/multimodal/frames_pixels_test.py)
CASE="packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_video.embeddings/transformers]"
case "$TIER" in
  gpu) TESTS+=("$CASE") ;;
  batch) TESTS=("$CASE" packages/senselab/tests/video/embeddings_env_test.py) ;;
esac
MARKS="logic or contract or env or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsxP --durations=25 \
  --timeout=1800 --basetemp="$WORK/pytest-video-embeddings" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
if [ "$TIER" = batch ] && [ "$STATUS" = 0 ]; then
  uv run --no-sync python - "$OUT/junit.xml" <<'PY' | tee "$OUT/batch_evidence.json"
import json
import os
import sys
from xml.etree import ElementTree

from senselab._api.packaged import CATALOGUE, env_lock
from senselab_core.kernel.declare import REGISTRY, backend_label
from senselab_core.runtime.catalogue import BatchEvidence, backend_params_digest
from senselab_core.runtime.envs import lock_file_sha

cases = [c for c in ElementTree.parse(sys.argv[1]).iter("testcase") if c.get("classname").endswith("batch_invariance_test")]
if len(cases) != 1 or any(child.tag in {"skipped", "failure", "error"} for child in cases[0]):
    sys.exit("the generated batch-invariance case did not run and pass, so there is no record")
[backend] = [b for b in REGISTRY.backends("video.embeddings") if b.name == "transformers"]
run = BatchEvidence(
    backend=backend_label(REGISTRY, backend),
    backend_version=backend.version,
    model=CATALOGUE.backend_entry(backend).revision,
    env_lock=lock_file_sha(env_lock(backend)),
    device="cuda",
    backend_params=backend_params_digest(backend.params()),
    sha=os.environ["SHA"],
    job=os.environ["SLURM_JOB_ID"],
    verdict="pass",
)
print(json.dumps(run.model_dump(mode="json")))
PY
  [ "${PIPESTATUS[0]}" = 0 ] || STATUS=1
fi
[ "$TIER" = cpu ] || TIER=gpu
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
