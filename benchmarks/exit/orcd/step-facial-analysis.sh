#!/bin/bash
# Step facial-analysis: `video.tiles` (`opencv`), `video.face_landmarks` (`mediapipe`), `video.gaze` (host) and
# `video.facial_affect` (`pyfeat`) in their locked envs on the pinned models, over a call made of a photograph in the
# repository, against 1.x.
# TIER=cpu, on a CPU node: the logic, contract, env and usecase tests on the cpu device.
# TIER=gpu, on a typed H100 node (ALLOC_GUARD, the orcd-remote allocation guard, run first): the same tests on cuda, and
# the generated batch-invariance cases of the three backends.
# The locks `opencv`, `mediapipe-face` and `pyfeat` are made first and committed (scripts/lock_envs.py), and their
# license records (scripts/check_licenses.py).
# The usecase test runs 1.x live: REF_1X_SHA (40-hex, on alpha) is cloned and `uv sync`ed in its own checkout, whose
# interpreter runs benchmarks/video_facial_golden_1x.py and builds 1.x's own MediaPipe and py-feat envs.
# Submit after step-prepare.sh (placeholders, P-28):
#   sbatch --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=32G --time=03:00:00 --job-name=orcd-face-cpu \
#          --output="$WORK_ROOT/orcd-face-cpu-%j.out" \
#          --export=ALL,TIER=cpu,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-facial-analysis.sh
#   sbatch --partition="$GPU_PARTITION" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G --time=03:00:00 \
#          --job-name=orcd-face-gpu --output="$WORK_ROOT/orcd-face-gpu-%j.out" \
#          --export=ALL,TIER=gpu,ALLOC_GUARD=<guard>,SHA=<40-hex>,REF_1X_SHA=<40-hex>,WORK_ROOT="$WORK_ROOT",SCRIPTS_DIR="$SCRIPTS_DIR",PROFILE_SRC="$PROFILE_SRC",HF_TOKEN \
#          step-facial-analysis.sh
# Optional: REF_1X_SRC (clone source of the 1.x checkout; default CHECKOUT_SRC, else GitHub), SYNC_ARGS_1X (default
# `--locked --all-extras`).
# Results in $WORK_ROOT/results/orcd-facial-analysis-<tier>-<job>/: pytest.log, junit.xml, sync-1x.log; on the GPU tier
# also affect-memory.json, pytest-memory.log and junit-memory.xml.
# PASS: the last line is one JSON verdict with "pass": true, exit 0: pytest exited 0, tests ran, none failed or errored.
# The summary prints each passing test's output (-rP), which carries the largest differences from 1.x.
SCRIPTS_DIR="${SCRIPTS_DIR:?SCRIPTS_DIR is not set}"
source "$SCRIPTS_DIR/lib.sh"
orcd_need REF_1X_SHA
[[ "$REF_1X_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "REF_1X_SHA is a 40-hex commit" >&2; exit 2; }
TIER="${TIER:?TIER is cpu or gpu}"
export HF_HUB_DISABLE_TELEMETRY=1
MEDIAPIPE_1X=mediapipe==0.10.33
case "$TIER" in
  cpu) orcd_setup facial-analysis-cpu "" local ;;
  gpu)
    orcd_need ALLOC_GUARD
    "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
    nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    orcd_setup facial-analysis-gpu "gpu:h100,svc:h100" local
    ;;
  *) echo "TIER is cpu or gpu" >&2; exit 2 ;;
esac
export SENSELAB_CACHE="$WORK/cache"
set +e
{
  git clone -q "${REF_1X_SRC:-${CHECKOUT_SRC:-https://github.com/sensein/senselab}}" "$WORK/checkout-1x" &&
    git -C "$WORK/checkout-1x" fetch -q origin "$REF_1X_SHA" &&
    git -C "$WORK/checkout-1x" checkout -q --detach "$REF_1X_SHA" &&
    [ "$(git -C "$WORK/checkout-1x" rev-parse HEAD)" = "$REF_1X_SHA" ] &&
    (cd "$WORK/checkout-1x" && env -u VIRTUAL_ENV -u PYTHONPATH uv sync ${SYNC_ARGS_1X:---locked --all-extras})
} 2>&1 | tee "$OUT/sync-1x.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "the 1.x checkout did not sync" >&2; exit 3; }
# 1.x runs through a wrapper that gives it alone certifi's root certificates (it downloads with urllib, and uv's CPython
# finds none on some nodes) and its own env directory, where three packages are replaced. Its torchvision, PyPI's
# build beside a torch from the index of the host's CUDA, becomes the build of that torch. Its torchcodec, which neither
# version decodes with, becomes an empty package. Its mediapipe 1.1.1, which sends usage figures to Google,
# becomes the release 2.x runs on. What the affect worker imports is then loaded, and run on the device of the tier.
# On the GPU tier the wrapper names the torch index: 1.x looks for "CUDA Version:" in nvidia-smi's output, newer drivers
# print "CUDA UMD Version:", and 1.x then installs the CPU build.
PYTHON_1X="$WORK/checkout-1x/.venv/bin/python"
export VIDEO_FACIAL_1X_PYTHON="$WORK/python-1x"
cat > "$VIDEO_FACIAL_1X_PYTHON" <<WRAPPER
#!/bin/bash
export SSL_CERT_FILE="$("$PYTHON_1X" -c 'import certifi; print(certifi.where())')"
export SENSELAB_VENV_CACHE="$WORK/venvs-1x"
$( [ "$TIER" = gpu ] && echo "export SENSELAB_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128" )
exec "$PYTHON_1X" "\$@"
WRAPPER
chmod +x "$VIDEO_FACIAL_1X_PYTHON"
ENVS_1X=$("$VIDEO_FACIAL_1X_PYTHON" -c '
from senselab.utils.subprocess_venv import ensure_venv, venv_python
from senselab.video.tasks.facial_analysis import backends as b

for name, needs, python in (
    (b.PYFEAT_VENV, b.PYFEAT_REQUIREMENTS, b.PYFEAT_PYTHON),
    (b.MEDIAPIPE_VENV, b.MEDIAPIPE_REQUIREMENTS, b.MEDIAPIPE_PYTHON),
):
    print("env", venv_python(ensure_venv(name, needs, python_version=python)))
' | sed -n "s/^env //p")
{ read -r PYFEAT_1X; read -r LANDMARKS_1X; } <<< "$ENVS_1X"
read -r TORCH_BUILD TORCHVISION_1X <<< "$("$PYFEAT_1X" -c '
import importlib.metadata as m

print(m.version("torch").partition("+")[2], m.version("torchvision").partition("+")[0])')"
uv pip install --python "$PYFEAT_1X" --no-deps --index-url "https://download.pytorch.org/whl/$TORCH_BUILD" \
  "torchvision==$TORCHVISION_1X+$TORCH_BUILD" &&
  uv pip uninstall --python "$PYFEAT_1X" torchcodec &&
  "$PYFEAT_1X" -c '
import pathlib
import sys
import sysconfig

package = pathlib.Path(sysconfig.get_path("purelib"), "torchcodec")
package.mkdir(exist_ok=True)
(package / "__init__.py").touch()
(package / "decoders.py").write_text("VideoDecoder = None\n")

import torch
import feat
import av
import safetensors.torch
import torchvision
from feat.detector_v2 import Detectorv2
from feat.face_detectors.Retinaface.Retinaface_test import Retinaface
from feat.multitask.inference import MultitaskModel

on = "cuda" if sys.argv[1] == "gpu" else "cpu"
box = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=on)
assert torchvision.ops.nms(box, box[:, 2], 0.5).tolist() == [0]
print("affect env of 1.x:", torch.__version__, torchvision.__version__, on)
' "$TIER" &&
  uv pip install --python "$LANDMARKS_1X" --no-deps "$MEDIAPIPE_1X" &&
  "$LANDMARKS_1X" -c 'import importlib.metadata as m, sys; sys.exit(m.version("mediapipe") != sys.argv[1])' "${MEDIAPIPE_1X#*==}" ||
  { echo "the envs of 1.x were not made as this step needs them" >&2; exit 3; }
VIDEO=packages/senselab/tests/video
TESTS=("$VIDEO"/{tile_rows,tile_frames,tiles,face_landmarks,gaze,facial_affect,facial_analysis_env,facial_rotated_env}_test.py
  packages/senselab/tests/multimodal/frames_pixels_test.py
  packages/senselab/tests/multimodal/frames_visit_at{,_env}_test.py packages/senselab/tests/signal/crop_video_runtime_test.py
  packages/senselab-core/tests/testing/contracts_test.py packages/senselab/tests/env_group_locks_test.py
  packages/senselab/tests/env_licenses_test.py packages/senselab/tests/worker_modules_test.py
  packages/senselab/tests/api_test.py)
if [ "$TIER" = gpu ]; then
  for backend in opencv video.face_landmarks/mediapipe pyfeat; do
    TESTS+=("packages/senselab/tests/batch_invariance_test.py::test_batch_invariant[test_batch_invariant_$backend]")
  done
fi
MARKS="logic or contract or env or usecase or gpu or model"
uv run --no-sync pytest "${TESTS[@]}" -m "$MARKS" -p no:cacheprovider -q -rfEsxP --durations=25 \
  --timeout=1800 --basetemp="$WORK/pytest-facial-analysis" -o log_cli=true --log-cli-level=WARNING \
  --junitxml="$OUT/junit.xml" 2>&1 | tee "$OUT/pytest.log"
STATUS=${PIPESTATUS[0]}
# The affect worker's memory on 3 to 60 minutes of video and on frames and tiles of other shapes, whether or not a test
# above failed.
if [ "$TIER" = gpu ]; then
  SENSELAB_FACIAL_AFFECT_MEMORY="$OUT/affect-memory.json" uv run --no-sync pytest \
    "$VIDEO/facial_analysis_env_test.py::test_the_memory_of_affect_is_written_for_long_calls_and_other_shapes" -m "$MARKS" \
    -p no:cacheprovider -q -rfEsxP --timeout=7200 --basetemp="$WORK/pytest-affect-memory" \
    -o log_cli=true --log-cli-level=WARNING --junitxml="$OUT/junit-memory.xml" 2>&1 | tee "$OUT/pytest-memory.log"
  MEMORY_STATUS=${PIPESTATUS[0]}
  [ -s "$OUT/affect-memory.json" ] || { echo "the affect worker's memory was not measured"; MEMORY_STATUS=1; }
  [ "$STATUS" != 0 ] || STATUS=$MEMORY_STATUS
fi
orcd_driver suite --out "$WORK/verdict.json" --tier "$TIER" --junit "$OUT/junit.xml" --status "$STATUS"
