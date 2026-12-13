#!/usr/bin/env bash
# Use the same seeds and worker count for each method. Run after training ends.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PREFIX=${PREFIX:-rb}
runs=()
for run in full no_wheels privileged no_history no_heightmap; do
  name="${PREFIX}_$run"
  if [[ ! -s "proj2/out/runs/$name/policy.pt" ]]; then
    echo "Missing checkpoint for $name. Check its training log." >&2
    exit 1
  fi
  runs+=("$name")
done
python -u proj2/eval.py --mission primary --rebound-aware \
  --baseline --tuned --fraction 0.7 --adaptive --terrain --runs "${runs[@]}" \
  --workers "${EVAL_WORKERS:-16}" --episodes "${EPISODES:-200}" \
  --out "proj2/out/eval/$PREFIX" --plot "$@"
