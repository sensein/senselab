#!/bin/bash
# Step speakers (Task 20c): `audio.speaker_enrollment`, `audio.speaker_similarity` and the centring tasks against 1.x on LibriSpeech, and the
# batch-invariance run of each backend. TIER=cpu, on a CPU node: the logic, contract and usecase tests of
# packages/senselab/tests/audio/tasks/embedding_centring/, speaker_enrollment/, speaker_similarity/ and speaker_parity/ on the cpu device.
# TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the same tests on cpu and
# cuda, then the generated batch-invariance case of each backend.
# The usecase tests compare the first utterances of three LibriSpeech test-clean speakers with a live 1.x run: REF_1X_SHA
# is a commit of alpha (40-hex, pushed; default c4bb902b71725dd758dfad92b9f6fc182c71fef6, the 1.x parent of the Task 1
# mark), cloned and `uv sync`ed in its own checkout, whose interpreter runs benchmarks/speaker_enrollment_golden_1x.py. A
# checkout that cannot import `senselab.audio.tasks.speaker_embeddings.api` (a 2.x commit) is refused with exit 3.
# At most 900 s per test. Never `-n`.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 \
#          --job-name=orcd-speakers-cpu --output="$WORK_ROOT/orcd-speakers-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-speakers.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
#          --time=04:00:00 --job-name=orcd-speakers-gpu --output="$WORK_ROOT/orcd-speakers-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-speakers.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-speakers-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# Numbers it must show, on every device run: the enrolment on 1.x's window vectors, the verification score of 1.x's own
# pair embeddings and the centred cosine, each within the run config's `score` threshold; the end-to-end enrolment
# (elementwise) and the end-to-end verification scores, each within its `embedding` threshold.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
REF_1X_SHA="${REF_1X_SHA:-c4bb902b71725dd758dfad92b9f6fc182c71fef6}"
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup speakers-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup speakers-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
export SPEAKER_ENROLLMENT_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
"$SPEAKER_ENROLLMENT_1X_PYTHON" -c "import senselab.audio.tasks.speaker_embeddings.api" || { echo "REF_1X_SHA is not a 1.x commit" >&2; exit 3; }
TESTS=(
  packages/senselab/tests/audio/tasks/embedding_centring
  packages/senselab/tests/audio/tasks/speaker_enrollment
  packages/senselab/tests/audio/tasks/speaker_similarity
  packages/senselab/tests/audio/tasks/speaker_parity
)
if [ "$TIER" = gpu ]; then
  TESTS+=(
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_audio.speaker_enrollment/numpy]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_audio.speaker_similarity/numpy]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_audio.embedding_mean/numpy]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_audio.embedding_centre/numpy]"
  )
fi
MARKS="logic or contract or env or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-speakers" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
