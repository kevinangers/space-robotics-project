#!/usr/bin/env bash
#SBATCH --job-name=bennu-sweep
#SBATCH --array=0-20
#SBATCH --cpus-per-task=18
#SBATCH --mem=32G
#SBATCH --time=09:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
row=$SLURM_ARRAY_TASK_ID
seed=${1:-0}
[[ $seed =~ ^[012]$ ]] || exit 2
# Each row is one configuration, repeated at seeds 0, 1, 2.
labels=(base noise lr mid low high scale entropy batch epochs nohm nohist joint scratch_base scratch_lr scratch_full scratch_batch scratch_nohm scratch_nohist scratch_small scratch_priv)
std=(0.60653066 .15 0.60653066 .15 .10 .20 .375 .15 .15 .15 .15 .15 .15 .60 .60 .30 .30 .30 .30 .30 .30)
lr=1e-4
batch=1024
mb=256
epochs=8
save=32
scale=.25
ent=.003
extra=(--mission primary)
(( row >= 13 )) || extra+=(--residual)
case $row in
  0|1|13) lr=3e-4 ;;
  2|12) ;;
  3|4|5|14|15) extra+=(--target-kl .015) ;;
  6) scale=.10; extra+=(--target-kl .015) ;;
  7) ent=0; extra+=(--target-kl .015) ;;
  8|16) batch=4096; mb=1024; save=8; extra+=(--target-kl .015) ;;
  9) epochs=4; extra+=(--target-kl .015) ;;
  10|17) extra+=(--target-kl .015 --no-heightmap) ;;
  11|18) extra+=(--target-kl .015 --no-history) ;;
  19) extra+=(--target-kl .015 --no-heightmap --no-history) ;;
  20) extra+=(--target-kl .015 --privileged) ;;
  *) exit 2 ;;
esac
name="sweep_${labels[row]}_s${seed}"
stop=$(TZ=America/New_York date -d '2026-12-14 12:00' +%s)
hours=$(python -c "import time; print(($stop-time.time()-300)/3600)")
python -c "import sys; sys.exit(0 if $hours > 0.5 else 'too close to noon ET')"
mkdir -p proj2/out/runs
mkdir "proj2/out/runs/$name"
srun python -u proj2/train.py --name "$name" --seed "$seed" \
  --rebound-aware --workers "$((SLURM_CPUS_PER_TASK-2))" --hours "$hours" --hops 500000 \
  --init-std "${std[row]}" --lr "$lr" --batch "$batch" --minibatch "$mb" --epochs "$epochs" \
  --residual-scale "$scale" --ent-coef "$ent" --save-every "$save" --video-every 0 "${extra[@]}"
