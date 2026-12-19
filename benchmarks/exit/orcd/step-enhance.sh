#!/bin/bash
# Step enhance (Task 17): the `sepformer` backend of `audio.enhance` and the `brouhaha` backend of `audio.scene_quality`
# against 1.x on LibriSpeech, and the batch-invariance run of each backend. TIER=cpu, on a CPU node: the logic, contract,
# env and usecase tests of packages/senselab/tests/audio/tasks/enhancement/ and .../scene_quality/ on the cpu device; the
# speechbrain and brouhaha envs are built from their locks on first use. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the
# orcd-remote allocation guard, run first): the same tests on cpu and cuda, then the generated batch-invariance case of
# each backend. The usecase tests compare the first LibriSpeech test-clean utterances with a live 1.x run: REF_1X_SHA is a
# commit of alpha (40-hex, pushed; default c4bb902b71725dd758dfad92b9f6fc182c71fef6, the 1.x parent of the Task 1 mark),
# cloned and `uv sync`ed in its own checkout, whose interpreter runs benchmarks/enhance_scene_golden_1x.py; 1.x builds its
# own Brouhaha subprocess env on first use. A checkout that cannot import `senselab.audio.tasks.speech_enhancement` and
# `senselab.audio.tasks.scene_quality` (a 2.x commit) is refused with exit 3 before pytest. pyannote/brouhaha is gated:
# HF_TOKEN, or ~/.cache/huggingface/token, is required (the step exits 2 without it) and names an account that accepted its conditions.
# At most 900 s per test. Never `-n`.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 \
#          --job-name=orcd-enhance-cpu --output="$WORK_ROOT/orcd-enhance-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-enhance.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G \
#          --time=04:00:00 --job-name=orcd-enhance-gpu --output="$WORK_ROOT/orcd-enhance-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-enhance.sh
# TIER=cpu-peak, on a CPU node of at least 64G (`--mem=64G`, the 60 s case peaks near 30 GB): only the CPU peak of one segment
# at 5, 10, 20, 30, 45 and 60 s (junit properties `cpu_peak_gb_<s>s`); no 1.x checkout. Number it must show: every peak
# at most `segment_memory_gb(s)`; the test fails otherwise.
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-enhance-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# Numbers it must show: every enhanced sample within the run config's `samples` threshold of 1.x's, and every Brouhaha
# frame count equal to 1.x's with its values within the `value` threshold, on cpu and on cuda.
# It also records the device peak of one SepFormer segment of 5, 10, 15, 16, 20, 30, 45 and 60 s on the H100 (junit
# properties `peak_bytes_<s>s`, with `allocated_bytes_<s>s`, the loaded model, to read the peak above it). Number it
# must show: the peak above the loaded model is at most `segment_memory_gb(s)` at every length; the test fails otherwise.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set and ~/.cache/huggingface/token is empty: pyannote/brouhaha is gated, so it must name an account that accepted its conditions" >&2; exit 2; }
REF_1X_SHA="${REF_1X_SHA:-c4bb902b71725dd758dfad92b9f6fc182c71fef6}"
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu, cpu-peak or gpu}"
case "$TIER" in
  cpu | cpu-peak) orcd_setup "enhance-$TIER" "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup enhance-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu, cpu-peak or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
if [ "$TIER" != cpu-peak ]; then
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
export ENHANCE_1X_PYTHON="$WORK/checkout-1x/.venv/bin/python"
"$ENHANCE_1X_PYTHON" -c "import senselab.audio.tasks.speech_enhancement, senselab.audio.tasks.scene_quality" ||
  { echo "REF_1X_SHA is not a 1.x commit" >&2; exit 3; }
fi
TESTS=(packages/senselab/tests/audio/tasks/enhancement packages/senselab/tests/audio/tasks/scene_quality)
KEYWORD=()
if [ "$TIER" = cpu-peak ]; then
  TESTS=(packages/senselab/tests/audio/tasks/enhancement/enhancement_speechbrain_backend_test.py)
  KEYWORD=(-k test_cpu_peak_of_one_segment)
fi
if [ "$TIER" = gpu ]; then
  TESTS+=(
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_sepformer]"
    "packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_brouhaha]"
  )
fi
MARKS="logic or contract or env or limits or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" "${KEYWORD[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-enhance" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
