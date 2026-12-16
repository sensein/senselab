#!/bin/bash
# Pitch-tracker benchmark on ORCD: one script, one STEP per job.
#
# Every job needs, in its --export: STEP, CAMPAIGN (a campaign directory on scratch holding `checkout/`, a GitHub
# clone detached at SHA), SHA (40-hex, pushed) and DATA_ROOT (the datasets directory: `ptdb/` and `keele/`).
#   STEP=data       (a transfer partition) download both archives into DATA_ROOT, verify their published checksums
#                   and keep the source pages they were fetched under. Needs no checkout.
#   STEP=env        pull the pinned python image to $CAMPAIGN/python-3.13-bookworm.sif, build $CAMPAIGN/venv inside
#                   it from requirements.txt (hashes required) and fetch the PENN checkpoint at its pinned revision.
#   STEP=run        TIER=cpu-light|cpu-neural|gpu. Array task N runs line N of `bench.py tasks TIER` (cpu-light adds
#                   the laryngograph pass as its last line); without an array every line runs in turn. Each
#                   (tracker, device, dataset) is its own process, so its peak memory is its own. cpu-neural runs the
#                   first PER_SPEAKER (default 5) PTDB recordings of each speaker. TIER=gpu needs ALLOC_GUARD (the
#                   orcd-remote allocation guard) and an H100.
#   STEP=aggregate  score every run: $CAMPAIGN/results/results.{csv,md}.
#   FCPE study (fcpe_study.py): STEP=run TIER=fcpe-study (array 0-1: FCPE on CPU over both corpora, then the
#   laryngograph pass), STEP=fcpe-threshold, STEP=fcpe-praat (array 0-7: corpus x range rule), STEP=fcpe-report.
# Optional, for a cluster smoke: LIMIT (recordings per dataset), RUNS_DIR and RESULTS_DIR (default under $CAMPAIGN).
# Array sizes: cpu-light 0-9 (nine trackers and the laryngograph pass), cpu-neural 0-4; gpu runs as one job.
# Placeholders only (P-28). Example:
#   sbatch -p "$PARTITION" -c 2 --mem=16G -t 4:00:00 --array=0-9 -o "$CAMPAIGN/logs/%x-%A_%a.out" \
#          --export=ALL,STEP=run,TIER=cpu-light,CAMPAIGN="$CAMPAIGN",SHA=<40-hex>,DATA_ROOT="$DATA_ROOT" \
#          "$CAMPAIGN/checkout/benchmarks/pitch_trackers/orcd_step.sh"
set -eo pipefail
umask 027
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
for v in STEP DATA_ROOT; do [ -n "${!v:-}" ] || { echo "$v is not set" >&2; exit 2; }; done

PTDB_URL="https://www2.spsc.tugraz.at/databases/PTDB-TUG"
PTDB_PAGE="https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html"
KEELE_URL="https://zenodo.org/api/records/3920591/files/KEELE.zip/content"
KEELE_MD5="f5a87014bad14744660b90187de7d43f"
KEELE_RECORD="https://zenodo.org/api/records/3920591"
# The wheels need glibc >= 2.34 (torbi) and the cluster runs glibc 2.28: every Python step runs in this image.
IMAGE="docker://python@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3" # 3.13-slim-bookworm

if [ "$STEP" = data ]; then
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p "$DATA_ROOT/ptdb" "$DATA_ROOT/keele"
  cd "$DATA_ROOT/ptdb"
  curl -fsSL -o SPEECH_DATA_ZIPPED.zip.md5 "$PTDB_URL/SPEECH_DATA_ZIPPED.zip.md5"
  curl -fsSL -o SPEECH_DATA_ZIPPED.zip.sha1 "$PTDB_URL/SPEECH_DATA_ZIPPED.zip.sha1"
  curl -fsSL -o "source-page-$stamp.html" "$PTDB_PAGE"
  curl -fsSL -o "PTDB-TUG_REPORT.pdf" "$PTDB_URL/DOCUMENTATION/PTDB-TUG_REPORT.pdf"
  curl -fsSL -o "SPEAKER-PROFILES.txt" "$PTDB_URL/DOCUMENTATION/SPEAKER-PROFILES.txt"
  curl -fsSL --retry 3 -C - -o SPEECH_DATA_ZIPPED.zip "$PTDB_URL/SPEECH_DATA_ZIPPED.zip"
  [ "$(md5sum SPEECH_DATA_ZIPPED.zip | cut -d' ' -f1)" = "$(cut -d' ' -f1 SPEECH_DATA_ZIPPED.zip.md5)" ] || { echo "PTDB md5 mismatch" >&2; exit 3; }
  [ "$(sha1sum SPEECH_DATA_ZIPPED.zip | cut -d' ' -f1)" = "$(cut -d' ' -f1 SPEECH_DATA_ZIPPED.zip.sha1)" ] || { echo "PTDB sha1 mismatch" >&2; exit 3; }
  cd "$DATA_ROOT/keele"
  curl -fsSL -o "zenodo-record-$stamp.json" "$KEELE_RECORD"
  curl -fsSL --retry 3 -o KEELE.zip "$KEELE_URL"
  [ "$(md5sum KEELE.zip | cut -d' ' -f1)" = "$KEELE_MD5" ] || { echo "Keele md5 mismatch" >&2; exit 3; }
  ls -l "$DATA_ROOT"/ptdb "$DATA_ROOT"/keele
  echo "data: verified"
  exit 0
fi

for v in CAMPAIGN SHA; do [ -n "${!v:-}" ] || { echo "$v is not set" >&2; exit 2; }; done
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "SHA is not a 40-hex commit" >&2; exit 2; }
CHECKOUT="$CAMPAIGN/checkout"
[ "$(git -C "$CHECKOUT" rev-parse HEAD)" = "$SHA" ] || { echo "checkout is not $SHA" >&2; exit 2; }
BENCH="$CHECKOUT/benchmarks/pitch_trackers"
SIF="$CAMPAIGN/python-3.13-bookworm.sif"
export HF_HOME="$CAMPAIGN/hf" UV_CACHE_DIR="${UV_CACHE_DIR:-$CAMPAIGN/uv-cache}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export APPTAINER_CACHEDIR="$CAMPAIGN/apptainer-cache"
# Compute nodes carry apptainer only as a module.
source /etc/profile.d/modules.sh 2>/dev/null || true
command -v apptainer > /dev/null || module load "${APPTAINER_MODULE:-apptainer/1.4.2}"
NV=()
[ "${TIER:-}" = gpu ] && NV=(--nv)
# box CMD...: CMD inside the pinned container (the venv's interpreter exists only there).
box() { apptainer exec "${NV[@]}" -B /orcd "$SIF" "$@"; }
py() { box "$CAMPAIGN/venv/bin/python" -I "$@"; }
echo "sha: $SHA job: ${SLURM_JOB_ID:-local} task: ${SLURM_ARRAY_TASK_ID:-all} partition: ${SLURM_JOB_PARTITION:-} cpus: ${SLURM_CPUS_PER_TASK:-}"

case "$STEP" in
  env)
    rm -rf "$CAMPAIGN/venv" "$SIF"
    apptainer -q pull "$SIF" "$IMAGE"
    box "$HOME/.local/bin/uv" venv -q -p /usr/local/bin/python3.13 "$CAMPAIGN/venv"
    box env VIRTUAL_ENV="$CAMPAIGN/venv" "$HOME/.local/bin/uv" pip sync -q --require-hashes "$BENCH/requirements.txt"
    py -c "
import huggingface_hub, sys
sys.path.insert(0, '$BENCH')
import trackers
print(huggingface_hub.hf_hub_download(trackers.PENN_REPO, trackers.PENN_FILE, revision=trackers.PENN_REVISION))"
    py "$BENCH/bench.py" tasks gpu
    box env VIRTUAL_ENV="$CAMPAIGN/venv" "$HOME/.local/bin/uv" pip freeze > "$CAMPAIGN/venv-freeze.txt"
    echo "env: ready"
    ;;
  run)
    TIER="${TIER:?TIER is cpu-light, cpu-neural or gpu}"
    if [ "$TIER" = gpu ]; then
      [ -n "${ALLOC_GUARD:-}" ] || { echo "ALLOC_GUARD is not set" >&2; exit 2; }
      "$HOME/.local/bin/uv" run --quiet "$ALLOC_GUARD" || exit 1
      nvidia-smi -L | grep -q H100 || { echo "this allocation has no H100" >&2; exit 2; }
    fi
    mapfile -t TASKS < <(py "$BENCH/bench.py" tasks "$TIER")
    case "$TIER" in cpu-light | fcpe-study) TASKS+=("lx cpu") ;; esac
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
      [ "$SLURM_ARRAY_TASK_ID" -lt "${#TASKS[@]}" ] || { echo "array task $SLURM_ARRAY_TASK_ID: tier has ${#TASKS[@]}" >&2; exit 2; }
      TASKS=("${TASKS[$SLURM_ARRAY_TASK_ID]}")
    fi
    RUNS="${RUNS_DIR:-$CAMPAIGN/runs}"
    limit=(${LIMIT:+--limit "$LIMIT"})
    for task in "${TASKS[@]}"; do
      read -r tracker device <<< "$task"
      if [ "$tracker" = lx ]; then
        for ds in keele ptdb; do py "$BENCH/bench.py" lx --dataset "$ds" --data-root "$DATA_ROOT/$ds" --out "$RUNS" "${limit[@]}"; done
        continue
      fi
      py "$BENCH/bench.py" selfcheck --tracker "$tracker" --device "$device" --out "$RUNS"
      for ds in keele ptdb; do
        subset=()
        [ "$TIER" = cpu-neural ] && [ "$ds" = ptdb ] && subset=(--per-speaker "${PER_SPEAKER:-5}")
        py "$BENCH/bench.py" run --dataset "$ds" --tracker "$tracker" --device "$device" \
          --data-root "$DATA_ROOT/$ds" --out "$RUNS" "${subset[@]}" "${limit[@]}"
      done
    done
    echo "run: done ${TASKS[*]}"
    ;;
  fcpe-threshold)
    py "$BENCH/fcpe_study.py" threshold --data-root "$DATA_ROOT" --runs "${RUNS_DIR:-$CAMPAIGN/runs}" \
      --out "${RESULTS_DIR:-$CAMPAIGN/results}"
    ;;
  fcpe-praat)
    mapfile -t RULES < <(py "$BENCH/fcpe_study.py" rules)
    i="${SLURM_ARRAY_TASK_ID:?fcpe-praat runs as an array}"
    n=${#RULES[@]}
    [ "$i" -lt $((2 * n)) ] || { echo "array task $i: fcpe-praat has $((2 * n))" >&2; exit 2; }
    ds=(ptdb keele)
    py "$BENCH/fcpe_study.py" praat --dataset "${ds[$((i / n))]}" --rule "${RULES[$((i % n))]}" \
      --data-root "$DATA_ROOT" --runs "${RUNS_DIR:-$CAMPAIGN/runs}" --out "${RESULTS_DIR:-$CAMPAIGN/results}" \
      ${LIMIT:+--limit "$LIMIT"}
    ;;
  fcpe-report)
    py "$BENCH/fcpe_study.py" report --data-root "$DATA_ROOT" --runs "${RUNS_DIR:-$CAMPAIGN/runs}" \
      --out "${RESULTS_DIR:-$CAMPAIGN/results}"
    ;;
  aggregate)
    py "$BENCH/bench.py" aggregate --data-root "$DATA_ROOT" --runs "${RUNS_DIR:-$CAMPAIGN/runs}" \
      --out "${RESULTS_DIR:-$CAMPAIGN/results}"
    ;;
  *) echo "STEP is data, env, run, aggregate, fcpe-threshold, fcpe-praat or fcpe-report" >&2; exit 2 ;;
esac
