#!/bin/bash
# Step contacts: whom each packaged backend tries to reach once its model is cached, offline and online
# (`packages/senselab/tests/contacts_test.py`), after the control that a contact from any code is seen.
# TIER=cpu, on a CPU node: every backend that runs on the CPU, there. TIER=gpu, on a typed H100 node (ALLOC_GUARD, the
# orcd-remote allocation guard, run first): every backend, on cuda where it can.
# SELECT (pytest -k, default all) splits the backends over jobs, for example "vllm" and "not vllm".
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=16 --mem=96G --time=06:00:00 --job-name=orcd-contacts-cpu \
#          --output="$WORK_ROOT/orcd-contacts-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,HF_TOKEN,SELECT] \
#          step-contacts.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=128G --time=04:00:00 \
#          --job-name=orcd-contacts-gpu --output="$WORK_ROOT/orcd-contacts-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,HF_TOKEN,SELECT] \
#          step-contacts.sh
# Results in $WORK_ROOT/results/orcd-contacts-<tier>-<job>/: pytest.log (the contacts of each backend), junit.xml.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: the control passed, tests ran, none failed.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
TIER="${TIER:?TIER is cpu or gpu}"
case "$TIER" in
  cpu) orcd_setup contacts-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup contacts-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
TESTS=packages/senselab/tests/contacts_test.py
uv run --no-sync pytest "$TESTS::test_a_contact_from_any_code_is_recorded" -m "env and model" -p no:cacheprovider -q
set +e
uv run --no-sync pytest "$TESTS" -m "logic or (env and model)" ${SELECT:+-k "$SELECT"} -p no:cacheprovider -q -rfEsxP \
  --durations=25 --basetemp="$WORK/pytest-contacts" --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "contacts-$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
