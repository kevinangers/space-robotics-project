"""
Video of a trained policy (or an intermediate checkpoint) on fixed missions.

    python proj2/render_policy.py --run rb_full                          latest policy.pt
    python proj2/render_policy.py --run rb_full --checkpoint policy_20480.pt
    python proj2/render_policy.py --run rb_full --all                    every checkpoint without a video
    add --preview to write a few still frames instead of a video

The same --seed gives the same terrain, start, goal and contact parameters for every
checkpoint of a run, so videos can be compared directly. The policy acts with its mean
action, as in eval.py. Episodes alternate clear and blocked routes. Training sites are
used unless --held-out is given.

Writes proj2/out/runs/<run>/videos/<checkpoint>.mp4 and appends each mission's result to
videos/results.csv. train.py runs this in the background (--video-every).
"""
import argparse
import csv
import dataclasses
import glob
import os
import re
import sys
import tempfile

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")               # headless; set before mujoco loads

import numpy as np                                          # noqa: E402
import imageio.v2 as imageio                                # noqa: E402
import torch                                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_p2 as R                                       # noqa: E402
from env import BennuHopEnv, TEST_SITES                     # noqa: E402
from train import RUNS, load_policy                         # noqa: E402

WIDTH, HEIGHT = 1280, 720
COLOR = (0.3, 0.7, 1.0)


def rollout(model, cfg, seed, blocked):
    """One deterministic mission. Returns (patch, saved arrays, goal, final info)."""
    env = BennuHopEnv(cfg)
    obs = env.reset(seed=seed, blocked=blocked)
    start = env.start.copy()
    hops, done = [], False
    while not done:
        obs, _, done, info = env.step(np.clip(model.act(obs, deterministic=True)[0], -1, 1))
        hops.append(env.last_result)
    saved = {}
    R.pack("ep", hops, saved)
    info["start"] = start
    return env.sim.patch, saved, env.goal, info


def render_mission(writer, patch, saved, goal, info, title, seconds, preview_path):
    model = R.build_model(patch, WIDTH, HEIGHT)
    times = R.frame_times([(saved["ep_t"], saved["ep_r"], saved["ep_q"])], int(seconds * R.FPS))
    view = R.View(model, patch, saved, "ep", times, WIDTH, HEIGHT, COLOR, title, goal=goal)
    view.final_state = "Goal Reached" if info["success"] else f"Failed, {info['distance']:.2f} m Short"
    n = len(times)
    if preview_path:
        for i in (0, n // 2, n - 1):
            imageio.imwrite(f"{preview_path}_{i}.png", np.asarray(view.render(i)))
    else:
        for i in range(n):
            frame = np.asarray(view.render(i))
            for _ in range(int(R.HOLD_SECONDS * R.FPS) if i == n - 1 else 1):
                writer.append_data(frame)
    view.renderer.close()


def render_checkpoint(run_dir, checkpoint, args):
    model, cfg = load_policy(run_dir, checkpoint)
    if args.held_out:
        cfg = dataclasses.replace(cfg, sites=tuple(TEST_SITES))
    out = os.path.join(run_dir, "videos")
    os.makedirs(out, exist_ok=True)
    name = os.path.splitext(checkpoint)[0] + ("_heldout" if args.held_out else "")
    path = os.path.join(out, name + ".mp4")
    partial = os.path.join(out, name + ".partial.mp4")
    hops = re.fullmatch(r"policy_(\d+)\.pt", checkpoint)
    label = f"{int(hops[1]):,} Training Hops" if hops else "Latest Policy"

    writer = None if args.preview else imageio.get_writer(partial, fps=R.FPS, quality=8, macro_block_size=8)
    rows = []
    # build_model writes mesh files; keep them private so concurrent renders do not collide
    with tempfile.TemporaryDirectory() as scratch:
        R.OUT, R.FARFIELD = scratch, os.path.join(scratch, "farfield.stl")
        for k in range(args.episodes):
            blocked = bool(k % 2)
            patch, saved, goal, info = rollout(model, cfg, args.seed + k, blocked)
            result = "success" if info["success"] else "fail"
            rows.append([checkpoint, args.seed + k, "blocked" if blocked else "clear", result,
                         info["hops"], f"{info['distance']:.3f}", f"{info['elapsed']:.0f}"])
            print(f"{checkpoint} mission {k + 1}: {result}, {info['hops']} hops, "
                  f"{info['distance']:.2f} m from goal", flush=True)
            render_mission(writer, patch, saved, goal, info, label, args.seconds,
                           os.path.join(out, f"{name}_m{k + 1}") if args.preview else None)
    if writer is None:
        print(f"wrote previews in {out}")
        return
    writer.close()
    os.replace(partial, path)                               # no half-written videos

    log = os.path.join(out, "results.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["checkpoint", "seed", "route", "result", "hops", "final_dist_m", "sim_seconds"])
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name in out/runs/, or a run directory")
    ap.add_argument("--checkpoint", default="policy.pt")
    ap.add_argument("--all", action="store_true", help="every policy_<hops>.pt that has no video yet")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--seconds", type=float, default=20.0, help="maximum video length per mission")
    ap.add_argument("--held-out", action="store_true", help="use the evaluation sites")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    run_dir = args.run if os.path.isdir(args.run) else os.path.join(RUNS, args.run)

    checkpoints = [args.checkpoint]
    if args.all:
        found = [os.path.basename(p) for p in glob.glob(os.path.join(run_dir, "policy_*.pt"))]
        suffix = "_heldout" if args.held_out else ""
        checkpoints = [c for c in sorted(found, key=lambda c: int(re.findall(r"\d+", c)[0]))
                       if not os.path.exists(os.path.join(run_dir, "videos", c[:-3] + suffix + ".mp4"))]
    for checkpoint in checkpoints:
        render_checkpoint(run_dir, checkpoint, args)


if __name__ == "__main__":
    main()
