#!/bin/bash
# Step align (Task 19): the `qwen-asr` backend of `audio.speech_to_text` and the `qwen-aligner`, `mms` and
# `pasketti-phonetic` backends of `audio.align` against 1.x on LibriSpeech, and the batch-invariance run of each backend.
# TIER=cpu, on a CPU node: the logic, contract, env, limits and usecase tests of
# packages/senselab/tests/audio/tasks/speech_to_text/qwen_asr_backend_test.py and
# .../forced_alignment/{qwen_aligner,mms,pasketti_phonetic}_backend_test.py and align_parity_test.py on the cpu device; the
# `qwen-asr` env is built from its lock on first use. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote
# allocation guard, run first): the same tests on cpu and cuda, then the generated batch-invariance case of each backend.
# The usecase tests compare the first LibriSpeech test-clean utterances with a live 1.x run: REF_1X_SHA is a commit of
# alpha (40-hex, pushed; default c4bb902b71725dd758dfad92b9f6fc182c71fef6, the 1.x parent of the Task 1 mark), cloned and
# `uv sync`ed in its own checkout, whose interpreter runs benchmarks/align_golden_1x.py; 1.x builds its own `qwen-asr`
# subprocess env on first use. A checkout that cannot import `senselab.audio.tasks.speech_to_text.qwen` and
# `senselab.audio.tasks.forced_alignment.forced_alignment` (a 2.x commit) is refused with exit 3 before pytest. All five
# models are public: no HF_TOKEN is needed. The 1.x run is bound to the pinned commits by a job-private Hugging Face home.
# At most 3600 s per test. Never `-n`.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=48G --time=08:00:00 \
#          --job-name=orcd-align-cpu --output="$WORK_ROOT/orcd-align-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-align.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
#          --time=08:00:00 --job-name=orcd-align-gpu --output="$WORK_ROOT/orcd-align-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-align.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-align-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# Numbers it must show, on cpu and on cuda, as junit properties: every Qwen3-ASR and pasketti-word text equal to 1.x's
# (`max_wer` 0) with each word boundary within one 80 ms frame of 1.x's (`max_start_frames`, `max_end_frames`), the Qwen3
# aligner's and MMS's word boundaries within one frame (80 ms and 20 ms) of 1.x's, the pasketti-word error rate against
# the reference text (`wer_against_the_reference`) and pasketti-phonetic's word count and boundaries recorded; on spans
# cut inside the first words of `6930-75918-0000` (frames 45-175, 35-72 and 0-70), each backend leaves a word the span
# cuts with no span, places every other word within its bound of the MMS word at its index (`CUT_FRAMES`: 1, 6 and 4
# frames for `mms`, `qwen-aligner` and `pasketti-phonetic`) and places none outside the span (the usecase test asserts
# it; the words are junit properties); pasketti-phonetic's words follow the 1.x MMS words at their index within
# `EDGE_FRAMES` when silence is added to or cut from the clip, only the first and last word of the recording having no
# span (`max_edge_frames_to_mms` is the worst measured); the
# `test_batch_invariant` cases of the four backends pass on cuda.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
REF_1X_SHA="${REF_1X_SHA:-c4bb902b71725dd758dfad92b9f6fc182c71fef6}"
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup align-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup align-gpu "gpu:h100,svc:h100" local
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
export QWEN_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
"$QWEN_1X_PYTHON" -c "import senselab.audio.tasks.speech_to_text.qwen, senselab.audio.tasks.forced_alignment.forced_alignment" ||
  { echo "REF_1X_SHA is not a 1.x commit" >&2; exit 3; }
TESTS=(
  packages/senselab/tests/audio/tasks/speech_to_text/qwen_asr_backend_test.py
  packages/senselab/tests/audio/tasks/forced_alignment/qwen_aligner_backend_test.py
  packages/senselab/tests/audio/tasks/forced_alignment/mms_backend_test.py
  packages/senselab/tests/audio/tasks/forced_alignment/pasketti_phonetic_backend_test.py
  packages/senselab/tests/audio/tasks/forced_alignment/align_parity_test.py
)
if [ "$TIER" = gpu ]; then
  TESTS+=(
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_qwen-asr]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_qwen-aligner]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_mms]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_pasketti-phonetic]"
  )
fi
MARKS="logic or contract or env or limits or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=3600 --basetemp="$WORK/pytest-align" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
