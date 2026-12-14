# Project 2: terrain-aware hopping on Bennu (RL)

Learning hop policies for local navigation (goals 1–3 m away, six hops, 45 simulated minutes) on rough,
hazardous asteroid terrain, under uncertain contact physics. Builds on the Project 1
simulator in the repo root (`gravity.py`, `rotating.py`, `hop.py`, `assets/bennu*.stl`),
which is left unchanged.

| file | what |
|---|---|
| `terrain.py` | 16 m × 16 m, 5 cm MuJoCo heightfield on the full 49k-face shape model, with fBm regolith, power-law boulders (N(>D) ∝ D^-2.9) and clusters of fractured rock outcrops, all in the one heightfield used for contact, rendering and sensing. `patch.contact_risk`: local relief within 10 cm (scaled from 0 at 9 cm to 1 at 21 cm); `patch.hazard`: the highest-relief cells plus 15 cm. Randomized for training. |
| `rover.py` | 10 cm, 1 kg cube with 3 reaction wheels (2 mN·m). Hops capped at 7 mm/s. A PD controller on the wheels tracks a commanded touchdown attitude in flight; off on the ground. `python proj2/rover.py` runs one hop with and without wheels and checks angular momentum. |
| `env.py` | Semi-MDP (one step = one hop until settled). Action: landing point on the heightmap (±2 m), elevation, touchdown tilt and yaw; speed comes from the nominal ballistic model. Observations: goal, gravity in the body frame, 4 m noisy heightmap, hop history, fractions of hops and time remaining; the critic also gets the true parameters. Reward: progress − 0.05/hop − 0.1 per 10 simulated min + 5 at rest within 15 cm − 5 for leaving the patch or timing out, or − 1 for exhausting either resource. `EnvConfig` holds the ablation switches.  |
| `train.py` | PPO, asymmetric actor-critic, CPU, async workers. `--no-wheels / --no-heightmap / --no-history / --privileged / --no-noise`, `--hours` limit. Output: `out/runs/<name>/` (log.csv, checkpoints). |
| `render_policy.py` | Videos of a trained policy or checkpoint on fixed missions → `out/runs/<name>/videos/`. `train.py` runs it in the background every `--video-every` updates (default 20; 0 turns it off). `--all` renders any checkpoints without a video. |
| `eval.py` | Held-out sites: `--baseline`, `--terrain`, `--creep`, `--runs <names>`, `--ood` (parameters outside the training ranges), `--plot` → `out/eval/<mission>/fig_p2_results.png`. Reports success on blocked vs clear goals and landing-spot roughness. |
| `run_lab.sh` | Starts the 5 training runs on the lab machine. |
| `render_p2.py` | `sim` / `compare` / `episode` / `terrain` → `out/` (wheels comparison, baseline episode, terrain figure) |
| `render_hazards.py` | `sim` / `render` → `out/p2_hazards.mp4`: blind baseline vs terrain-aware heuristic, same start and goal, with a hazard in between |
| `hud.py` | Telemetry panels on the videos (font: IBM Plex Mono in `fonts/`, SIL Open Font License) |

### Mission and terrain

The primary task is time-limited relocation. Reach a point within 15 cm in the
patch plane and settle by 2,700 simulated seconds using at most six hops.
Any resting orientation counts. Placement and settling before the first launch
are outside the clock. Mid-flight crossings never count. A hop cut short by the
clock ends the mission and its reported final distance is measured at cutoff.
The time and hop budgets are design assumptions. Nominal gravity includes
the polyhedron field and rotation. Friction, restitution, actuation, terrain
and sensing remain randomized.

Each training reset requests a blocked route with probability 0.5. The sampler
retries within the requested class. Evaluation alternates clear and blocked
missions in the saved order. The direct ground track of a blocked route
crosses high relief and rises at least 15 cm above the endpoint chord somewhere
along the line. Clear routes avoid the buffered high-relief mask. Obstructions
can be jumped. Every blocked case has a lateral waypoint with less than 3.5 cm
local height standard deviation and two clear ground tracks. This checks
geometry only. It does not certify a feasible sequence of launches. The actor
receives neither waypoint nor route label. Rejection sampling can bias the
accepted distance distribution, especially for short blocked routes.

The terrain generator varies rubble exposure over meter scales, forming low
smooth pockets, sloped transitions and rubble fields. Clusters of neighboring
outcrops create gaps and passes. All features share one collision heightfield.

Use `--mission` in both train.py and eval.py. The primary mission is the default.
The first seven options form the incremental classical experiment.

| Preset | Change from preceding row |
|---|---|
| original | 1–2 m, 20 cm tolerance, gravity ×0.8–1.2, six hops, no mission clock, original sampler |
| nominal | Fix the gravity scale at 1 |
| timed | Add the 45-minute limit |
| accurate | Tighten tolerance to 15 cm |
| longer | Extend the target range to 1–3 m |
| clustered | Add clustered outcrops and variable regolith exposure |
| primary | Enforce verified clear and blocked routes |
| precision | Primary settings with 0.5–1.5 m targets |
| local | Primary settings with 1.5–3 m targets |
| extended | Primary settings with 3–5 m targets |

### Controllers and comparisons

The tuned controller multiplies the goal vector by a fixed fraction before
action clipping. Calibration compares 0.55, 0.70, 0.85 and 1.00 on the same
training-site episodes. Highest success wins, then lowest mean elapsed time.
The adaptive controller estimates a range multiplier from the projection of
the last four observed displacements onto their commanded vectors, with a
prior of one and bounds of 0.65–2. It divides the next goal vector by that
estimate. The terrain heuristic uses the true surface to rank candidate
landings and steepen hops. Its information advantage matters when comparing
it to policies with noisy local maps.

    python proj2/eval.py --tune --episodes 20 --workers 10 --out proj2/out/mission_eval
    python proj2/eval.py --baseline --adaptive --tuned --terrain --episodes 40 --workers 10 --out proj2/out/mission_eval
    python proj2/eval.py --tuned --fraction 0.7 --episodes 40 --workers 10 --out proj2/out/mission_eval/fixed70
    for stage in original nominal timed accurate longer clustered; do
        python proj2/eval.py --baseline --mission "$stage" --episodes 20 --workers 10 --out proj2/out/mission_eval
    done
    python proj2/mission_report.py
    python proj2/plot_routes.py

The report checks that all five controller runs share identical starting
scenarios and writes controllers.csv, episodes.csv and stages.csv in
`proj2/out/mission_eval/`. The first 20 primary episodes are used in the
incremental table to match the other stage sample sizes. The route figure
shows geometric alternatives for the first two primary episodes.

For longer experiments and policy evaluation, use the same mission for
training and evaluation or explicitly label the change as a transfer test.

    python proj2/eval.py --baseline --gravity-stress --episodes 40 --workers 10
    python proj2/train.py --name primary_full --mission primary --workers 10
    python proj2/eval.py --runs primary_full --baseline --episodes 200 --workers 10

Calibration is stored in the mission's training subfolder. Use `--tuned --fraction 0.7` with a separate output directory to test a prespecified controller. Keep
the worker count fixed for paired evaluation. Check start, goal, site, friction,
restitution and gravity arrays before pairing. Mission changes can change the
drawn geometry. Results include per-hop distance (padded with the last value),
bounce counts, total simulated seconds, peak relief and horizontal drift from
the first recorded touchdown to rest (NaN for missing or interrupted landings).
The bounce detector requires a 3 cm rise, so very small hops may lack a recorded
touchdown. Older checkpoints load with their original input keys and cannot
observe the new budgets. Train a fresh model to exploit them.

### Physics-based navigation

The rover can recover from steep contacts. Terrain relief affects scenario selection
and diagnostics. By default only progress, action count, time and mission outcomes
affect reward. Set `EnvConfig(risk_cost=0.5)` to study an additional soft penalty
on peak contact relief. Neither mode terminates on relief alone.

The classical policy re-aims after each settled hop. It uses the goal displacement
in the patch plane, scaling both components together if either exceeds 2 m.
At 45° elevation the commanded launch speed is sqrt(normal gravity × range),
limited to 0.5–7 mm/s before actuation noise. Gravity uses the nominal polyhedron
and rotation model. Reaction wheels target a face-down attitude aligned with the
patch plane and yaw along the launch heading. No heightmap or bounce prediction
enters this calculation.

    python proj2/test_hazards.py
    python proj2/render_outcrops.py sim render
    python proj2/eval.py --baseline --episodes 200 --workers 10 --out proj2/out/physics_eval

The MP4 shows a separate fixed demo at 10° N, 160° E with nominal gravity,
restitution and friction both 0.5, and randomized launch spin only.
The blue line tracks the rover and the green ring marks the configured goal tolerance (15 cm in new renders).

Evaluation uses fresh seeded scenarios for each episode. Use the same worker count
across policies to pair outcomes in the saved arrays.

Notes:
- Sites: `env.SITES` are gentle (the rover slides at steep ones, e.g. Project 1's 30° N, 0° E). The last two are held out for evaluation. Demo site: 10° N, 160° E.
- Bennu's spin cancels about half of gravity at these sites (effective 1–5 × 10⁻⁵ m/s²), so a 7 mm/s hop rises up to ~2 m and flies up to ~2 m.
- Actuation errors (`rover.ActuationNoise`, 1σ): launch speed 5%, launch angles 2°, launch spin 0.02 rad/s, wheel torque 10%, attitude knowledge 1°.
- Cost: ~1 s of CPU per hop. The step size follows the gap to the terrain (up to 0.1 s in flight, 5 ms contact steps near the ground). "Settled" = < 3 mm and < 1° over 20 s.
- Out-of-distribution evaluation (`eval.py --ood`): restitution 0.85–0.95, friction 0.9–1.2, gravity ×1.2–1.4. Use `--gravity-stress` separately to vary gravity from 0.8× to 1.2×.
- Gravity: the polyhedron field is non-uniform but known; the primary task holds the mass scale fixed.

### Lab PC quick start

Use Bash on Linux or WSL, starting in the project root. Tested locally with
Python 3.12. CPU PyTorch is sufficient. No display is needed for training.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r proj2/requirements.txt
    python proj2/test_hazards.py

Optional one-update check of all five configurations with separate names:

    PREFIX=smoke W=1 BATCH=8 HOPS=8 WAIT_FOR_RUNS=1 bash proj2/run_lab.sh
    PREFIX=smoke EVAL_WORKERS=2 EPISODES=2 bash proj2/eval_lab.sh

Launch the full suite and automatically evaluate after every training process exits successfully:

    nohup bash -c 'WAIT_FOR_RUNS=1 bash proj2/run_lab.sh && bash proj2/eval_lab.sh' > lab.log 2>&1 < /dev/null &
    tail -f lab.log proj2/out/runs/rb_full.out

The individual logs appear after startup. Ctrl-C stops tail only. To run the two
phases separately use `bash proj2/run_lab.sh`, then `bash proj2/eval_lab.sh` once
all five logs end with "done". The default suite is for a 16-core, 32-thread PC.
Five trainers use six workers each. Set W=2 on a smaller machine. HOURS=14
and HOPS=400000 are independent limits per policy. Evaluation runs afterward and
takes extra time. A checkpoint is written after every 1,024-hop update. There is
no automatic resume. To start another suite set and export a new PREFIX before
training and use that same PREFIX for evaluation.

The lab scripts explicitly enable rebound-aware control for the full policy,
privileged policy, no-history and no-heightmap ablations and the classical
controllers. The no-wheels policy disables wheel control. Standalone train.py
and eval.py retain their old defaults, so pass --rebound-aware to both when
running them directly. Evaluation runs 200 held-out episodes per method with
16 workers, comparing all five policies with direct aim, fixed 70% aim,
adaptive aim and the terrain heuristic. The fixed 70% controller is the
prespecified comparison, not a new calibration. Outputs go to
`proj2/out/runs/rb_*/` and `proj2/out/eval/rb/primary/rebound/`. Use
`bash proj2/eval_lab.sh --gravity-stress` or `bash proj2/eval_lab.sh --ood`
for additional stress tests.

### Touchdown-only replays

With the primary benchmark and original replays present, run

    python proj2/render_baselines.py sim --touchdown-only
    python proj2/render_baselines.py render --touchdown-only

These write to `out/touchdown_replays/`. Guidance tracks the commanded
attitude until the first physical recontact after liftoff on each hop.
Motor commands then stay at zero through rebounds until the next commanded
launch. Wheel momentum is retained during the passive phase. The existing
between-hop despin approximation is unchanged. The default simulation
continues stabilizing during rebounds. The same five scenarios use the
original classical controller, so later commands depend on where it settles.

### Rebound-aware replays

    python proj2/render_baselines.py sim --rebound-aware
    python proj2/render_baselines.py render --rebound-aware

The five matched classical missions write to `out/rebound_replays/`. For
other simulations set `EnvConfig(rebound_aware=True)` with wheels enabled
and touchdown-only mode off. Initial guidance is unchanged. After landing,
enable stabilization only with at least 2 s since contact, 2 cm of chassis
clearance and a predicted 15 s free of contact. Recheck every control update.
The predictor samples every 3 s using current velocity, constant acceleration
and changes in terrain height along the projected ground track. It approximates
the footprint and uses simulator state. It does not predict future tumbling.
The video indicators come from the guidance switch log. The thresholds are
experimental. The default remains continuous stabilization.

### Constant-rate dynamics review

After producing the rebound-aware traces, run these commands in order.

    python proj2/render_fixed.py
    python proj2/check_rebound_motion.py
    python proj2/fixed_report.py

The last step uses ffmpeg and ffprobe. Both reels use 24 fps with a stationary
camera per case and no pauses. The mission reel advances 2.5 simulation seconds
per frame. The first-contact reel advances 1/24 s per frame and interpolates
the logged positions and quaternions (roughly 0.1 s samples near contact).
The close-up starts at −5 s and ends at +20 s relative to first detected
contact. Face tilt uses the nearest cube face relative to the patch plane.
Distance from impact is the 3D displacement of the rover center. The rotation
plot uses simulated angular velocities and physical contact counts from matched
replays at the solver batch boundaries. Brief contacts between samples may be
missed. Outputs are in `out/rebound_replays/fixed/`.
