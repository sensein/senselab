#!/bin/bash
# Step contacts: whom each packaged backend tries to reach once its model is cached, offline and online
# (`packages/senselab/tests/contacts_test.py`), after the control that a contact from any code is seen.
# TIER=cpu, on a CPU node: every backend that runs on the CPU, there. TIER=gpu, on a node with a GPU of GPU_MODEL (default
# H100; ALLOC_GUARD, the orcd-remote allocation guard, run first): every backend, on cuda where it can. An H100 has no
# video encoder, so `nvenc` needs its own job on another type, such as GPU_MODEL=L40S with SELECT=nvenc.
# SELECT (pytest -k, default all) splits the backends over jobs: "vllm", and "not vllm and not numpy and not nvenc",
# whose rest runs on the CPU anyway. Each backend is watched for `HOLD_S` more. Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=16 --mem=96G --time=06:00:00 --job-name=orcd-contacts-cpu \
#          --output="$WORK_ROOT/orcd-contacts-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC"[,HF_TOKEN,SELECT] \
#          step-contacts.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=128G --time=06:00:00 \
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
    nvidia-smi -L | grep -q "${GPU_MODEL:=H100}" || { echo "this allocation has no $GPU_MODEL" >&2; exit 2; }
    orcd_setup contacts-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
orcd_pixi
TESTS=packages/senselab/tests/contacts_test.py
set +e
uv run --no-sync pytest "$TESTS" -m "logic or env" \
  ${SELECT:+-k "test_a_contact or ($SELECT)"} -p no:cacheprovider -q -rfEsxP --durations=25 --timeout=1800 \
  --basetemp="$WORK/pytest-contacts" -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier "contacts-$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
