#!/bin/bash
# Step face-people: whether `video.face_embeddings` (`sface`, in its locked `opencv-face` env, pinned YuNet and SFace
# weights) puts pictures of one person closer than pictures of different people. On a CPU node: the model has no other
# device. The 30 pictures of ten people are NASA's, by address and sha256 in
# packages/senselab/tests/video/data/face_people.yaml; the test fetches them (116 MB from images-assets.nasa.gov).
# A picture that cannot be fetched, or whose sha256 is another, fails the step; no other is taken in its place.
# The pictures, their videos and the vectors are all under $WORK and deleted at the end, also when a test fails; only
# the log with labels, cosines, medians and face heights is kept. A job that is killed cannot do it: delete its $WORK.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=4 --mem=16G --time=00:45:00 --job-name=orcd-face-people \
#          --output="$WORK_ROOT/orcd-face-people-%j.out" \
#          --export=ALL,SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-face-people.sh
# Results in $WORK_ROOT/results/orcd-face-people-<job>/: pytest.log, junit.xml.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# The summary prints the test's output, passed or failed: the distributions, each label's medians, the pairs of one
# person by the years between, every overlapping pair.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
export HF_HUB_DISABLE_TELEMETRY=1
export SENSELAB_FACE_PEOPLE_REQUIRED=1
orcd_setup face-people "" local
export SENSELAB_CACHE="$WORK/cache"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
forget_the_pictures() {
  local rc=$?
  set +e
  rm -rf "$WORK/pytest-face-people" "$TMPDIR" "$SENSELAB_CACHE"
  (exit "$rc")
  orcd_exit
}
trap forget_the_pictures EXIT
set +e
uv run --no-sync pytest packages/senselab/tests/video/face_people_test.py -m "logic or contract or env" \
  -p no:cacheprovider -q -rfEsxP --tb=short --timeout=1800 --basetemp="$WORK/pytest-face-people" \
  -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
orcd_driver suite --out "$WORK/verdict.json" --tier cpu --junit "$OUT/junit.xml" --status "${PIPESTATUS[0]}"
