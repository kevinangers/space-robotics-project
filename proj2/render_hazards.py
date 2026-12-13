"""
Video of the hazard terrain (rock outcrops, high relief): the same start and goal, with
a hazard on the straight line between them, side by side.

    left   classical baseline (env.baseline_action): aim the ballistic landing point at the
           goal, 45 deg, re-aim after every hop. Blind to the terrain.
    right  terrain-aware heuristic (env.terrain_action): pick smooth landing points away
           from high relief, steepen the hop to clear rocks on the way.

    python proj2/render_hazards.py sim         search the demo terrain for a start/goal pair
                                            where the baseline fails and the heuristic succeeds
    python proj2/render_hazards.py render      -> proj2/out/p2_hazards.mp4   (add --preview for stills)

Same environment as training (env.BennuHopEnv, 6-hop budget), at the demo site 10 N 160 E with
nominal gravity, e 0.5, mu 0.5 and no actuation noise.
"""
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rover import ActuationNoise, demo_site                                  # noqa: E402
from terrain import TerrainPatch                                             # noqa: E402
from env import BennuHopEnv, EnvConfig, HISTORY, HAZARD_MARGIN                # noqa: E402
import render_p2 as R                                                        # noqa: E402
import hud                                                                   # noqa: E402

OUT = R.OUT
RUNS = os.path.join(OUT, "p2_hazards_runs.npz")
PATCH = os.path.join(OUT, "patch_hazards.npz")
E, MU = 0.5, 0.5
SPIN_SD = 0.02


def make_env(patch):
    env = BennuHopEnv(EnvConfig(noise=ActuationNoise.none()), seed=0)
    env.reset()                                   # builds the simulator on a random patch
    env.sim.set_patch(patch)
    env.sim.set_contact(E, MU)
    env.sim.gravity = env.base_gravity
    env.e, env.mu, env.g_scale = E, MU, 1.0
    return env


def episode(env, start, goal, policy, seed=0):
    rng = np.random.default_rng(seed)
    env.sim.place(*start)
    env.sim.settle()
    env.goal, env.k, env.goal_blocked = np.asarray(goal, float), 0, True
    env.elapsed = 0.0
    env.start = env._xy().copy()
    env.history = np.zeros((HISTORY, 9))
    hops, info, done = [], {}, False
    while not done:
        env.sim.launch_spin = rng.normal(0, SPIN_SD, 3)
        _, _, done, info = env.step(getattr(env, policy)())
        hops.append(env.last_result)
    return hops, info


def simulate():
    patch = demo_site()
    env = make_env(patch)
    rng = np.random.default_rng(1)
    print(f"demo patch: {patch.hazard.sum() * patch.cell ** 2:.1f} m2 of high relief")
    for attempt in range(3000):
        start = rng.uniform(-3, 3, 2)
        ang = rng.uniform(0, 2 * np.pi)
        goal = start + rng.uniform(1.4, 2.0) * np.array([np.cos(ang), np.sin(ang)])
        line = start + np.linspace(0.2, 0.8, 13)[:, None] * (goal - start)
        if (patch.in_hazard(*start, HAZARD_MARGIN + 0.2) or patch.in_hazard(*goal, HAZARD_MARGIN)
                or not any(patch.in_hazard(*q) for q in line) or np.max(np.abs(goal)) > 5):
            continue
        base, bi = episode(env, start, goal, "baseline_action")
        print(f"  try {attempt}: baseline {'success' if bi['success'] else 'fail'} after {len(base)} hops "
              f"({bi['distance']:.2f} m)", flush=True)
        if bi["success"]:
            continue
        terr, ti = episode(env, start, goal, "terrain_action")
        print(f"           heuristic {'success' if ti['success'] else 'fail'} after {len(terr)} hops "
              f"({ti['distance']:.2f} m)", flush=True)
        if ti["success"]:
            store = {}
            R.pack("base", base, store)
            R.pack("terr", terr, store)
            store.update(start=start, goal=goal, base_hops=len(base), terr_hops=len(terr),
                         base_dist=bi["distance"], base_outcome=bi["outcome"])
            patch.save(PATCH)
            np.savez_compressed(RUNS, **store)
            print(f"wrote {RUNS}")
            return
    raise SystemExit("no start/goal pair found")


def render(preview=False):
    saved = np.load(RUNS)
    patch = TerrainPatch.load(PATCH)
    w, h, gap = 960, 1080, 8
    model = R.build_model(patch, w, h)
    times = R.frame_times([(saved[f"{k}_t"], saved[f"{k}_r"], saved[f"{k}_q"]) for k in ("base", "terr")],
                          75 * R.FPS)
    goal = saved["goal"]
    views = [R.View(model, patch, saved, "base", times, w, h, (0.95, 0.45, 0.2),
                    "Baseline: Blind to Terrain", goal=goal),
             R.View(model, patch, saved, "terr", times, w, h, (0.3, 0.7, 1.0),
                    "Terrain-Aware Heuristic", goal=goal)]
    reason = {"deadline": "Time Limit", "budget": "Budget Used", "left_patch": "Left Patch",
              "timeout": "Timeout", "settled": "Budget Used"}[str(saved["base_outcome"])]
    views[0].final_state = f"{reason}, {float(saved['base_dist']):.2f} m Short"
    views[1].final_state = "Goal Reached"

    def frame(i):
        out = Image.new("RGB", (2 * w + gap, h))
        out.paste(views[0].render(i), (0, 0))
        out.paste(views[1].render(i), (w + gap, 0))
        rows = [("High Relief", "≥21 cm span"),
                ("Time Limit", "45 min"), ("Hop Budget", "6")]
        hud.telemetry_panel(out, R.MARGIN, h - R.MARGIN - hud.panel_height(len(rows)), R.PANEL_WIDTH,
                            "Hazards", rows)
        return out
    R.write_video(os.path.join(OUT, "p2_hazards.mp4"), frame, len(times), preview)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "sim" in args or not os.path.exists(RUNS):
        simulate()
    if "render" in args:
        render("--preview" in args)
