#!/bin/bash
# Step standardize (Task 29d): `video.standardize` in its locked pixi `ffmpeg` env. TIER=cpu runs the logic, contract and
# env tests of packages/senselab/tests/video, the batch-invariance case of `libx264` and the 1.x parity of `libx264`;
# TIER=gpu runs the NVENC tests (gpu-marked) on a node with an NVIDIA GPU of a type that has NVENC (not H100 or A100).
# The env is built from its committed pixi lock on first use. `pixi` is downloaded into the job's directory from a pinned
# release (PIXI_VERSION, PIXI_SHA256) The 1.x package at the mark (MARK_1X, the commit of
# members.yaml's `provisional` entry for C-49) is extracted from GitHub's branch it is on. Each run writes the sha256
# of every clip's output to $OUT/digests.json with the CPU model; `benchmarks/exit/standardize_compare.py` compares the
# files of two CPU jobs. At most 900 s per test. Never `-n`. The env tests run on the locked build (SENSELAB_FFMPEG_BIN is
# its prefix's bin), and the step fails if any of them skips.
# Submit (placeholders, P-28; the partition and GPU type come from the site profile and `orcd_submit.py --plan`):
#   sbatch --partition="$PARTITION" --cpus-per-task=8 --mem=32G --time=02:00:00 [--gres=gpu:<type>:1] --job-name=orcd-standardize \
#          --output="$WORK_ROOT/orcd-standardize-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC" step-standardize.sh
# Results in $WORK_ROOT/results/orcd-standardize-<job>/: pytest.log, junit.xml, digests.json, cpu.txt.
# PASS: the last line is one JSON verdict with "pass": true, exit 0. Numbers it must show: the digest of every clip of
# `libx264` equal across the two CPU jobs, the NVENC outputs passing their check, and the parity tests passing.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
TIER="${TIER:?TIER is not set: cpu or gpu}"
source "$SCRIPTS_DIR/lib.sh"
PIXI_VERSION="${PIXI_VERSION:-0.49.0}"
PIXI_SHA256="${PIXI_SHA256:-a9ca484f187a006f1ac850bea1ce465dd0941c73a8b9f0458787a5557e665a2c}"
MARK_1X="${MARK_1X:-4e2a823766190d43a848b0b79f74aea76cc9efc4}"
export SYNC_ARGS="${SYNC_ARGS:---locked --group dev --group benchmarks --group test}"
orcd_setup standardize "" local
export SENSELAB_CACHE="$WORK/cache"
PIXI_DIR="$WORK/pixi"
mkdir -p "$PIXI_DIR"
uv run --no-sync python -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
  "https://github.com/prefix-dev/pixi/releases/download/v$PIXI_VERSION/pixi-x86_64-unknown-linux-musl.tar.gz" "$PIXI_DIR/pixi.tgz"
echo "$PIXI_SHA256  $PIXI_DIR/pixi.tgz" | sha256sum -c -
tar -xzf "$PIXI_DIR/pixi.tgz" -C "$PIXI_DIR"
export PATH="$PIXI_DIR:$PATH" PIXI_CACHE_DIR="$WORK_ROOT/pixi-cache"
pixi --version | tee "$OUT/pixi.txt"
LOCKS="packages/senselab/src/senselab/data/env_locks"
mkdir -p "$WORK/ffmpeg-env"
cp "$LOCKS/ffmpeg.pixi.toml" "$WORK/ffmpeg-env/pixi.toml"
cp "$LOCKS/ffmpeg.pixi.lock" "$WORK/ffmpeg-env/pixi.lock"
pixi install --locked --manifest-path "$WORK/ffmpeg-env/pixi.toml"
export SENSELAB_FFMPEG_BIN="$WORK/ffmpeg-env/.pixi/envs/default/bin"
"$SENSELAB_FFMPEG_BIN/ffmpeg" -hide_banner -version | head -1 | tee "$OUT/ffmpeg.txt"
git fetch -q origin feat/video-standardize-encoding
git cat-file -e "$MARK_1X^{commit}"
mkdir -p "$WORK/mark1x"
git archive "$MARK_1X" src/senselab/video/tasks/standardize_encoding | tar -x -C "$WORK/mark1x"
export SENSELAB_1X_STANDARDIZE="$WORK/mark1x/src/senselab/video/tasks/standardize_encoding"
export SENSELAB_STANDARDIZE_DIGESTS="$OUT/digests.json"
(lscpu | grep -i "model name"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true) | tee "$OUT/cpu.txt"
set +e
if [ "$TIER" = cpu ]; then
  MARKS="(logic or contract or env or model) and not gpu"
  TESTS="packages/senselab/tests/video packages/senselab-core/tests/runtime/blobs_test.py packages/senselab-core/tests/runtime/envs_pixi_test.py"
else
  MARKS="(env or model) and gpu"
  TESTS="packages/senselab/tests/video"
fi
uv run --no-sync pytest $TESTS \
  -m "$MARKS" -p no:cacheprovider -q -rfEsx --durations=25 \
  --timeout=900 --basetemp="$WORK/pytest-standardize" -o log_cli=true --log-cli-level=WARNING -o junit_family=xunit1 \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
if grep -q "ffmpeg and ffprobe built with libx264 needed" "$OUT/pytest.log"; then
  echo "the env tests skipped: the locked ffmpeg was not found" >&2
  STATUS=1
fi
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
