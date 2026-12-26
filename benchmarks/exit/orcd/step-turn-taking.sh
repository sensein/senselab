#!/bin/bash
# Step turn-taking (issue 797): `signal.mask_by_label`, `audio.backchannels`, `audio.turn_taking` (backend `maai`) and
# `audio.turn_taking_events`. TIER=cpu, on a CPU node: their logic, contract, env, limits and usecase tests; the maai env
# is built from its lock on first use, and the usecase test compares two dyads made of LibriSpeech test-clean speakers
# with a live 1.x run. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the
# env and limits tests and the generated batch-invariance case of `maai`. TIER=speed: benchmarks/turn_taking_speed.py,
# 1.x and 2.x in turns on 600 s of audio in one allocation, on SPEED_DEVICE (cpu, the default, or cuda with one GPU);
# ask for the CPUs both may use, at least 3. REF_1X_SHA is a commit of alpha (40-hex,
# pushed; default 156acfc2a3befcca4d38fb44d240e61bd89c0ca5), cloned and `uv sync`ed in its own checkout, whose
# interpreter runs benchmarks/turn_taking_golden_1x.py; 1.x builds its own MaAI subprocess env on first use. A checkout
# that cannot import `senselab.audio.tasks.turn_taking_projection` is refused with exit 3 before pytest. The models are
# not gated; the node needs to reach Hugging Face and dl.fbaipublicfiles.com. At most 900 s per test. Never `-n`.
# Needs the committed lock of the maai env and its licence records.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-turn-taking-cpu --output="$WORK_ROOT/orcd-turn-taking-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-turn-taking.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=32G \
#          --time=01:00:00 --job-name=orcd-turn-taking-gpu --output="$WORK_ROOT/orcd-turn-taking-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-turn-taking.sh
#   sbatch --dependency=afterok:<prepare job> --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 \
#          --job-name=orcd-turn-taking-speed --output="$WORK_ROOT/orcd-turn-taking-speed-%j.out" \
#          --export=ALL,TIER=speed,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" \
#          step-turn-taking.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default `--locked`),
# TORCH_INDEX_1X (the torch index of 1.x on a GPU; default cu128).
# Results in $WORK_ROOT/results/orcd-turn-taking-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log; speed.json.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored;
# for TIER=speed, the median of 2.x is at most that of 1.x and, on the CPU, every frame is 1.x's.
# Numbers TIER=cpu must show (junit properties): `max_abs_difference` 0.0, and at least one of each event per dyad.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
REF_1X_SHA="${REF_1X_SHA:-156acfc2a3befcca4d38fb44d240e61bd89c0ca5}"
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu, gpu or speed}"
TESTS=(packages/senselab/tests/audio/tasks/turn_taking packages/senselab/tests/signal/mask_by_label_test.py)
MARKS="logic or contract or env or limits or usecase"
case "$TIER" in
  cpu)
    orcd_setup turn-taking-cpu "" local
    P=packages/senselab/tests; K=packages/senselab-core/tests
    TESTS+=($P/api_test.py $P/code_versions_record_test.py $P/env_licenses_test.py $P/env_group_locks_test.py $P/worker_modules_test.py $P/packaged_catalogue_test.py $P/batch_evidence_test.py $K/testing $K/kernel/declare_test.py $K/lint/consolidation_inventory_test.py)
    ;;
  speed)
    if [ "${SPEED_DEVICE:-cpu}" != cpu ]; then
      orcd_need ALLOC_GUARD
      "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    fi
    orcd_setup turn-taking-speed "" local
    ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup turn-taking-gpu "gpu:h100,svc:h100" local
    MARKS="env or limits or gpu"
    TESTS+=("packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_maai]")
    ;;
  *) echo "TIER is cpu, gpu or speed" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
if [ "$TIER" != gpu ]; then
  {
    git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
      git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
      [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
      (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked})
  } 2>&1 | tee "$OUT/sync-1x.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
  # The 1.x interpreter verifies certificates against certifi's roots.
  PYTHON_1X="$WORK/checkout-1x/.venv/bin/python"
  ROOTS_1X="$("$PYTHON_1X" -c 'import certifi; print(certifi.where())')"
  [ -s "$ROOTS_1X" ] || { echo "the 1.x checkout has no certifi bundle" >&2; exit 3; }
  export TURN_TAKING_1X_PYTHON="$WORK/python-1x"
  # On a GPU 1.x is told its torch index, as its CUDA probe cannot read these nodes' driver (#865); 2.x is not.
  INDEX_1X=
  [ "${SPEED_DEVICE:-cpu}" = cpu ] || INDEX_1X="SENSELAB_TORCH_INDEX_URL=${TORCH_INDEX_1X:-https://download.pytorch.org/whl/cu128}"
  printf '#!/bin/bash\nexec env SSL_CERT_FILE=%q %s %q "$@"\n' "$ROOTS_1X" "$INDEX_1X" "$PYTHON_1X" >"$TURN_TAKING_1X_PYTHON"
  chmod +x "$TURN_TAKING_1X_PYTHON"
  "$TURN_TAKING_1X_PYTHON" -c "import senselab.audio.tasks.turn_taking_projection" ||
    { echo "REF_1X_SHA is not a 1.x commit" >&2; exit 3; }
fi
if [ "$TIER" = speed ]; then
  uv run --no-sync python benchmarks/turn_taking_speed.py --python-1x "$TURN_TAKING_1X_PYTHON" --profile "$PROFILE" \
    --device "${SPEED_DEVICE:-cpu}" --out "$OUT/speed.json" 2>&1 | tee "$OUT/speed.log"
  STATUS=${PIPESTATUS[0]}
  PASS=true FAILED=
  [ "$STATUS" = 0 ] || PASS=false FAILED="\"2.x is slower, a frame differs or a run failed (exit $STATUS)\""
  printf '{"pass": %s, "failed": [%s], "checks": 1}\n' "$PASS" "$FAILED" | tee "$WORK/verdict.json"
  exit "$STATUS"
fi
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-turn-taking" -o log_cli=true --log-cli-level=WARNING -o junit_family=xunit1 \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
