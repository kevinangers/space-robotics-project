# PPO sweep for residual-cluster at f48cb0f

Use this array in place of the four training jobs in proj2/CLUSTER.md. Follow its environment and scheduler setup. Confirm partition, CPU availability, memory, account and wall time before submitting. The example requests 18 CPUs and 32 GB per task, with a five-minute buffer before noon Eastern on Dec 14, 2026. The 500k hop cap is a ceiling. Compare runs at common hop counts. No GPU or video.

```bash
bash submit_sweep.sh
```

The launcher submits three 21-task arrays. Each array waits on Slurm's after dependency for the entire preceding array to start. Later seeds can appear pending immediately. A started job may still fail. Check logs for actual training progress. If submission fails midway, keep the printed IDs and submit only missing arrays using sbatch --array=0-20 --dependency=after:PREVIOUS_ID residual.sbatch SEED. For seed 0 alone run sbatch residual.sbatch 0. Pass account or partition flags to the launcher as needed.

Rows 0–12 use residual PPO. Rows 13–20 learn from scratch. All use the primary mission, rebound-aware wheels, physical noise and the original reward. Default batch/minibatch is 1024/256, 8 epochs, entropy coefficient .003 and residual scale .25. The target KL check stops further epochs after a full rollout estimate reaches .015. It cannot undo an overshoot. The old kl column averages signed estimates during optimization. end_kl is measured after the last epoch when the check is enabled.

| Task | Label | Initial std | LR | KL check | Additional change |
|---|---|---:|---:|---|---|
| 0 | base | .60653 | 3e-4 | off | original control |
| 1 | noise | .15 | 3e-4 | off | |
| 2 | lr | .60653 | 1e-4 | off | |
| 12 | joint | .15 | 1e-4 | off | |
| 3 | mid | .15 | 1e-4 | on | midpoint |
| 4 | low | .10 | 1e-4 | on | first choice |
| 5 | high | .20 | 1e-4 | on | |
| 6 | scale | .375 | 1e-4 | on | scale .10 for similar initial dispersion with smaller maximum corrections |
| 7 | entropy | .15 | 1e-4 | on | entropy coefficient 0 |
| 8 | batch | .15 | 1e-4 | on | 4096/1024, same nominal minibatches per epoch |
| 9 | epochs | .15 | 1e-4 | on | 4 epochs |
| 10 | nohm | .15 | 1e-4 | on | omit heightmap from actor |
| 11 | nohist | .15 | 1e-4 | on | omit history from actor |
| 13 | scratch_base | .60 | 3e-4 | off | full observations |
| 14 | scratch_lr | .60 | 1e-4 | on | |
| 15 | scratch_full | .30 | 1e-4 | on | |
| 16 | scratch_batch | .30 | 1e-4 | on | 4096/1024 |
| 17 | scratch_nohm | .30 | 1e-4 | on | omit heightmap |
| 18 | scratch_nohist | .30 | 1e-4 | on | omit history |
| 19 | scratch_small | .30 | 1e-4 | on | omit both |
| 20 | scratch_priv | .30 | 1e-4 | on | privileged actor |

## Selection

On compute nodes, keep evaluation worker count fixed across methods because it changes scenario seeds. Use separate output directories per checkpoint. To evaluate a saved checkpoint, pass its exact filename with --checkpoint and one run per command. Numbered checkpoints are saved about every 32,768 hops, with small differences from asynchronous collection. Avoid reading policy.pt during training.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Example after training. Repeat for the other labels.
python proj2/eval.py --validation --mission primary --rebound-aware --workers 16 \
  --episodes 200 --tuned --fraction .7 --runs sweep_mid_s{0,1,2} --out proj2/out/screen
```

Screen near 98k hops and again at a common later checkpoint. Compare the shared seed 0 first if later waves are incomplete. Rank configurations by mean deterministic success across seeds on the same 200 validation scenarios. Check median distance, blocked/clear success and deadline failures. Confirm the leading configuration on a larger validation set (e.g. 600 episodes, including the first 200). Reserve time for final evaluation. The fixed validation seed is separate from the pilot. For the final comparison, freeze the configuration and checkpoint rule, then omit --validation and switch --out to proj2/out/final. Run tuned and all three selected seeds on the same 600+ held-out episodes. Report each seed and wins/losses relative to tuned. For an interval on the mean difference, bootstrap scenario indices jointly across all three policies and tuned, preserving the blocked/clear split. Report training-seed variation separately.

## Fixed-controller pilot

Run `python proj2/noise_pilot.py` on a compute node. With 40 matched training-site scenarios, zero-mean Gaussian perturbations in all five action dimensions and scale .25, observed success was 24/40 at zero std, 7/40 at .60653, 24/40 at .10 and 18/40 at .20. Parallel scheduling can change which random perturbation goes to which worker. This measures exploration damage, not learning.
