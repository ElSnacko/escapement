#!/usr/bin/env bash
# Snapshot the current runs/ into a dated, tracked archive under experiments/.
# Run this when you want a durable copy of the experimental data in git (runs/
# itself is gitignored to avoid bloating every commit).
set -euo pipefail
cd "$(dirname "$0")/.."

ts=$(date +%Y%m%d_%H%M%S)
out="experiments/runs_${ts}.tar.gz"
mkdir -p experiments
# Exclude '_'-prefixed directories under runs/ (e.g. runs/_bench) so bench
# artifacts never enter git snapshots.
excludes=()
while IFS= read -r -d '' d; do
  excludes+=(--exclude="$d")
done < <(find runs -mindepth 1 -type d -name '_*' -prune -print0)
tar ${excludes[@]+"${excludes[@]}"} -czf "$out" runs/
echo "wrote $out  ($(du -h "$out" | cut -f1))"
echo "next:  git add $out && git commit -m \"Snapshot run data $ts\""
