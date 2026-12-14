#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. Pass partition/account options to all waves.
options=("$@")
for seed in 0 1 2; do
    result=$(sbatch --parsable ${options[@]+"${options[@]}"} --array=0-20 residual.sbatch "$seed")
    id=${result%%;*}
    [[ $id =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $result" >&2; exit 1; }
    echo "Seed $seed submitted as array $id"
    options=("$@" "--dependency=after:$id")
done
