#!/usr/bin/env bash
# Five CPU experiments on the 16-core / 32-thread lab PC.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HOURS=${HOURS:-14}
HOPS=${HOPS:-400000}
W=${W:-6}
BATCH=${BATCH:-1024}
PREFIX=${PREFIX:-rb}
runs=(full no_wheels privileged no_history no_heightmap)
flags=("" --no-wheels --privileged --no-history --no-heightmap)
mkdir -p proj2/out/runs
python -c 'from proj2.train import EnvConfig; assert EnvConfig(rebound_aware=True).rebound_aware'
for run in "${runs[@]}"; do
  if [[ -e "proj2/out/runs/${PREFIX}_$run" ]]; then
    echo "Run already exists. Choose a new PREFIX to keep its checkpoints." >&2
    exit 1
  fi
done
pids=()
for i in "${!runs[@]}"; do
  name="${PREFIX}_${runs[$i]}"
  args=(--name "$name" --mission primary --rebound-aware --workers "$W" --hours "$HOURS" --hops "$HOPS" --batch "$BATCH")
  if [[ -n "${flags[$i]}" ]]; then args+=("${flags[$i]}"); fi
  nohup python -u proj2/train.py "${args[@]}" > "proj2/out/runs/$name.out" 2>&1 </dev/null &
  pids+=("$!")
  echo "Started $name (PID $!)"
done
if [[ "${WAIT_FOR_RUNS:-0}" == 1 ]]; then
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  exit "$status"
fi
