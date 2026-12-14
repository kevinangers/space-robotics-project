# Cluster jobs: residual PPO runs (instructions for the agent)

## Goal and deadline

Kevin presents this project on **Monday, December 14, 2026**, not before 2 PM US Eastern.
All training must **stop by 12:00 US Eastern** that day, leaving time for evaluation.
Time spent in the queue counts, so the job script computes `--hours` when the job starts.

On the lab PC, PPO from scratch reaches only 1-5% success. The `tuned` hand-coded
baseline reached 58% (60 scenarios on training sites). `--residual` makes the policy
output a correction to `tuned`, so training starts near the baseline. The question for
these runs: **does a trained residual policy, run without exploration noise, beat
`tuned` on the held-out sites?** Report the answer either way.

Already running on the lab PC, do not duplicate: residual, full observations, seed 0
(`rb3_residual`).

## Rules

- CPU only. Do not request a GPU.
- Do not train or evaluate on a login node. Use the scheduler.
- Check the scheduler, partitions, time limits and core counts first (`sinfo`,
  `scontrol show partition`), and tell Kevin what you will request before submitting.
- Do not reuse a run name. `train.py` overwrites `log.csv` and `policy.pt`.
- Do not change `env.py`, the mission or the reward for runs 1-4, or they stop being
  comparable with the lab run.

## Environment setup

Needs Linux and Python 3.12. From the repository root:

```bash
git clone git@github.com:kevinangers/space-robotics-project.git
cd space-robotics-project
git checkout residual-cluster

python3.12 -m venv .venv        # or: uv venv --python 3.12 --seed .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==4.1.0 numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 \
            pillow==13.0.0 imageio==2.38.2 imageio-ffmpeg==0.8.2
```

If there is no Python 3.12, look for a module (`module avail python`) or install
[uv](https://docs.astral.sh/uv/), which downloads it. If compute nodes have no internet,
create the environment on a node that does, on a shared filesystem.

Check the setup (under a minute, on a compute node):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd proj2
python - <<'EOF'
import dataclasses, numpy as np
from env import BennuHopEnv, EnvConfig
cfg = EnvConfig(rebound_aware=True, residual=True, independent_episodes=True)
a = BennuHopEnv(cfg, seed=0)
b = BennuHopEnv(dataclasses.replace(cfg, residual=False), seed=0)
for e in (a, b):
    e.reset(seed=5000, blocked=False)
ra = a.step(np.zeros(5))[1]
rb = b.step(b.tuned_action())[1]
assert np.isclose(ra, rb), (ra, rb)
print("OK: zero correction equals the tuned baseline")
EOF
cd ..
```

## Runs, in priority order

| # | Name | Extra flags | Why |
|---|---|---|---|
| 1 | `cl_res_s1` | `--seed 1` | second seed for the headline result |
| 2 | `cl_res_s2` | `--seed 2` | third seed |
| 3 | `cl_res_nohm` | `--no-heightmap` | does the heightmap help on a base that works? |
| 4 | `cl_res_nohist` | `--no-history` | does hop history help? |

If only some can run, take them in this order.

## Job script (Slurm)

Save as `train_residual.sbatch` in the repository root. Adjust partition, account and
core count to the cluster. Use `--workers` = cores - 2.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=bennu-res
#SBATCH --array=1-4
#SBATCH --cpus-per-task=18
#SBATCH --mem=32G
#SBATCH --time=11:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

names=(cl_res_s1 cl_res_s2 cl_res_nohm cl_res_nohist)
flags=("--seed 1" "--seed 2" "--no-heightmap" "--no-history")
i=$((SLURM_ARRAY_TASK_ID - 1))

stop=$(TZ=America/New_York date -d "2026-12-14 12:00" +%s)
hours=$(python -c "import time; print(round(($stop - time.time()) / 3600, 3))")
python -c "import sys; sys.exit(0 if $hours > 0.5 else 'too close to the deadline')"
[[ -e proj2/out/runs/${names[$i]} ]] && { echo "run exists"; exit 1; }
mkdir -p proj2/out/runs

# --video-every 0: rendering needs a GPU/EGL, which CPU nodes do not have
srun python -u proj2/train.py --name "${names[$i]}" --residual --mission primary \
  --rebound-aware --workers $((SLURM_CPUS_PER_TASK - 2)) --hours "$hours" \
  --hops 400000 --batch 1024 --video-every 0 ${flags[$i]}
```

Set `--time` to at least the hours left until 12:00 Eastern, within the partition's
limit. If the limit is shorter, the job is killed: `policy.pt` is saved after every
update, so the result is still usable. Without Slurm, run the same `python` command
under `nohup` with the same environment variables.

## Monitoring

About 15 minutes after the jobs start:

```bash
tail -n 1 slurm-bennu-res-*.out
```

Expect lines with `upd`, `success` and `hops/s`. For scale, the lab PC does about
5.5 hops/s with 10 workers. Training success includes exploration noise, so it is lower
than evaluation success and must not be compared with the 58% baseline.

## Evaluation (start by 12:00 Eastern, on a compute node with 16+ cores)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u proj2/eval.py --mission primary --rebound-aware --tuned --fraction 0.7 \
  --runs cl_res_s1 cl_res_s2 cl_res_nohm cl_res_nohist \
  --workers 16 --episodes 200 --out proj2/out/eval/cluster --plot
```

List only runs that have a `policy.pt`. Policies are evaluated without exploration
noise. How long this takes has not been measured; if it is slow, use `--episodes 100`.

## What to send back

```bash
tar czf cluster_results.tar.gz proj2/out/eval/cluster \
  proj2/out/runs/cl_*/{config.json,log.csv,policy.pt}
```

`proj2/out/` is not tracked by git, so give Kevin the archive's full path to copy.
With it, report: success rate and median final distance for each run and for `tuned`
(from the eval output), the hops each run reached, and anything that failed.

## Optional, only after runs 1-4 are training: curriculum from scratch

An experiment, not needed for the talk. `train.py` cannot yet do it: it has no way to
start from a saved policy or to set goal distance and tolerance. Add `--init-from
<policy.pt>`, `--goal-range LO HI`, `--tolerance`, `--deadline` and `--blocked-frac` on
a separate branch, with unchanged defaults, then train without `--residual`:

| Stage | Goal distance | Tolerance | Time limit | Blocked routes |
|---|---|---|---|---|
| 1. Aim | 0.3-1 m | 0.3 m | off | 0 |
| 2. Reach | 1-2 m | 0.2 m | off | 0.25 |
| 3. Full mission | 1-3 m | 0.15 m | 2700 s | 0.5 |

The landing risk penalty (`risk_cost`) is 0 by default, so nothing rewards gentle or
safe touchdowns. Changing it is a separate experiment.
