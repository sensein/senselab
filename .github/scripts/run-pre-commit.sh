#!/usr/bin/env bash
# Runs every pre-commit hook on every file: the two duplicate-code hooks each beside the run of the others.
set -euo pipefail
apart=(duplicate-code-src duplicate-code-tests)
logs=$(mktemp -d)
uv run --no-sync pre-commit install-hooks
pids=()
for alias in "${apart[@]}"; do
  uv run --no-sync pre-commit run "$alias" --all-files > "$logs/$alias" 2>&1 &
  pids+=($!)
done
status=0
SKIP=$(IFS=,; echo "${apart[*]}") uv run --no-sync pre-commit run --all-files || status=1
for i in "${!apart[@]}"; do
  wait "${pids[$i]}" || status=1
  cat "$logs/${apart[$i]}"
done
exit "$status"
