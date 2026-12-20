#!/bin/bash
# Step demux (Task 29b): `multimodal.demux` and its `pyav` backend in the locked `av` env, and the Video kernel type, on a
# CPU node: the logic, contract and env tests of packages/senselab/tests/multimodal/ (the env is built from its lock on
# first use; PyAV on a synthetic AVI and on a container whose audio starts a quarter second after its video; the
# generated batch-invariance case of the backend on its env; the license the env's FFmpeg libraries report). No model,
# no GPU, no dataset. The root env is synced without the torch extra (SYNC_ARGS, default `--locked --group dev --group
# benchmarks --group test`): nothing here imports torch. At most 900 s per test. Never `-n`.
# Submit (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 --job-name=orcd-demux \
#          --output="$WORK_ROOT/orcd-demux-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" step-demux.sh
# Results in $WORK_ROOT/results/orcd-demux-<job>/: pytest.log, junit.xml.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# Numbers it must show: the demuxed audio of the AVI equal to the samples the writer put in it, the offset container's audio
# 4000 samples after 2000 zeros, and the junit property `av_version` stating the FFmpeg library license of the Linux wheel.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
export SYNC_ARGS="${SYNC_ARGS:---locked --group dev --group benchmarks --group test}"
orcd_setup demux "" local
export SENSELAB_CACHE="$WORK/cache"
set +e
MARKS="logic or contract or env or model"
uv run --no-sync pytest packages/senselab/tests/multimodal packages/senselab-core/tests/runtime/video_io_test.py \
  packages/senselab-core/tests/runtime/execution/video_inputs_test.py packages/senselab-core/tests/kernel/media_test.py \
  packages/senselab-worker/tests/container_test.py packages/senselab-worker/tests/chunked_test.py \
  -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-demux" -o log_cli=true --log-cli-level=WARNING -o junit_family=xunit1 \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "$STATUS"
