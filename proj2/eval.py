"""
Evaluate the classical baseline and trained policies on held-out sites (proposal Exp. 2),
optionally with contact/gravity parameters outside the training ranges (Exp. 3).

    python proj2/eval.py --baseline --creep --terrain --episodes 200 --workers 10
    python proj2/eval.py --runs full no_wheels privileged --episodes 200 --workers 10
    python proj2/eval.py --runs full --baseline --ood           (out-of-distribution parameters)
    python proj2/eval.py --plot                                 figure from everything in out/eval/

Every method sees the same sequence of sites, terrains, starts, goals and parameters
(same seeds), though episodes diverge once the rover's actions differ. Policies act
deterministically (mean action). Results: proj2/out/eval/<mission>/<name>[_ood].npz, a summary
table on stdout, and (--plot) the mission folder’s fig_p2_results.png.
"""
import argparse
import dataclasses
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env import EnvConfig, ParallelEnvs, TEST_SITES, TRAIN_SITES, MISSIONS   # noqa: E402

OUT = os.path.join(HERE, "out", "eval")
RUNS = os.path.join(HERE, "out", "runs")
EVAL_SEED = 777_000
# Exp. 3: outside the training ranges e in [0.2, 0.8], mu in [0.2, 0.9], nominal gravity
# Out-of-distribution directions that keep the rover bound to the surface: Bennu's spin
# cancels most of gravity at these near-equatorial sites, and below ~0.75x gravity the net
# pull at the test sites is ~zero or outward (the rover drifts off whatever it does);
# friction below the training minimum of 0.2 lets it slide off the slopes. So: bouncier,
# stickier, denser.
OOD = dict(e_range=(0.85, 0.95), mu_range=(0.9, 1.2), g_scale_range=(1.2, 1.4))


def evaluate(name, cfg, act_fn, episodes, workers):
    """Run `episodes` episodes. act_fn(obs) -> action, or "baseline" / "creep" for the
    built-in heuristics (computed inside the workers)."""
    # Match scenarios across policies even when their episode lengths differ.
    workers = min(workers, episodes)
    cfg = dataclasses.replace(cfg, independent_episodes=True)
    envs = ParallelEnvs(workers, cfg, seed=EVAL_SEED)
    obs = envs.reset()
    per_worker = [(episodes + workers - 1 - i) // workers for i in range(workers)]
    done_count = [0] * workers
    elapsed = np.zeros(workers)
    peak = np.zeros(workers)
    bounces = np.zeros(workers, dtype=int)
    traces = [[] for _ in range(workers)]
    drift = [[] for _ in range(workers)]
    rough = []                                      # roughness of every landing spot
    results = []
    t0 = time.time()

    def send(i):
        envs.step_async(i, act_fn if isinstance(act_fn, str) else act_fn(obs[i]))

    active = set(range(workers))
    for i in active:
        send(i)
    while active:
        for i, (nobs, r, done, info) in envs.wait():
            elapsed[i] += info["sim_time"]
            peak[i] = max(peak[i], info["peak_risk"])
            bounces[i] += info["bounces"]
            traces[i].append(info["distance"])
            if info["outcome"] in ("settled", "budget"):
                rough.append(info["land_rough"])
            drift[i].append(info["drift"])
            if done:
                results.append(dict(index=done_count[i]*workers + i, success=info["success"], fail=info["fail"], hops=info["hops"],
                                    start=info["start"], goal=info["goal"], site=info["site"], drift=drift[i],
                                    seconds=elapsed[i], peak=peak[i], bounces=bounces[i],
                                    outcome=info["outcome"], blocked=info["blocked"],
                                    final=info["distance"], trace=traces[i], e=info["e"], mu=info["mu"],
                                    g_scale=info["g_scale"]))
                traces[i] = []
                drift[i] = []
                elapsed[i] = peak[i] = bounces[i] = 0
                if len(results) % 10 == 0:
                    print(f"{len(results)}/{episodes} episodes", flush=True)
                done_count[i] += 1
            obs[i] = nobs
            if done_count[i] < per_worker[i]:
                send(i)
            else:
                active.discard(i)
    envs.close()
    results.sort(key=lambda r: r["index"])
    succ = np.array([r["success"] for r in results])
    blk = np.array([r["blocked"] for r in results])
    hops = np.array([r["hops"] for r in results])
    final = np.array([r["final"] for r in results])
    fail = np.array([r["fail"] for r in results])
    L = max(len(r["trace"]) for r in results)
    trace = np.full((len(results), L), np.nan)
    for k, r in enumerate(results):
        trace[k, :len(r["trace"])] = r["trace"]
        trace[k, len(r["trace"]):] = r["trace"][-1]          # stays where it stopped
    os.makedirs(OUT, exist_ok=True)
    if cfg.strict_routes:
        assert blk.sum() == int(episodes * cfg.blocked_goal_frac)
    if cfg.deadline is not None:
        assert max(r["seconds"] for r in results) <= cfg.deadline + 1e-6
    np.savez(os.path.join(OUT, f"{name}.npz"),
             tolerance=cfg.tolerance, deadline=cfg.deadline or np.inf, aim_fraction=cfg.aim_fraction,
             start=[r["start"] for r in results], goal=[r["goal"] for r in results],
             site=[r["site"] for r in results],
             drift=[np.pad(r["drift"], (0, L-len(r["drift"])), constant_values=np.nan) for r in results],
             outcome=[r["outcome"] for r in results], success=succ, hops=hops, final=final, fail=fail, trace=trace,
             sim_time=[r["seconds"] for r in results], peak_risk=[r["peak"] for r in results],
             bounces=[r["bounces"] for r in results], workers=workers, seed=EVAL_SEED,
             e=[r["e"] for r in results], mu=[r["mu"] for r in results],
             g_scale=[r["g_scale"] for r in results], land_rough=np.array(rough), blocked=blk)
    outcomes = [r["outcome"] for r in results]
    hs = f"{hops[succ].mean():4.1f}" if succ.any() else "n/a"
    print(f"{name:24s} success {succ.mean():5.1%}  hops to success {hs}  "
          f"final dist median {np.median(final):.2f} m  failures {fail.mean():5.1%}  "
          f"[blocked {succ[blk].mean() if blk.any() else np.nan:.0%} / clear {succ[~blk].mean() if (~blk).any() else np.nan:.0%}]  "
          f"landing roughness median {100 * np.median(rough):.1f} cm "
          f"(deadline {outcomes.count('deadline')}, budget {outcomes.count('budget')}, left patch {outcomes.count('left_patch')}, "
          f"timeout {outcomes.count('timeout')}; {len(results)} episodes, {(time.time() - t0) / 60:.1f} min)",
          flush=True)
    return float(succ.mean()), float(np.mean([r["seconds"] for r in results]))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted(f for f in os.listdir(OUT) if f.endswith(".npz"))
    groups = [("nominal mission", [f for f in files if not f.endswith(("_ood.npz", "_gravity.npz"))]),
              ("gravity stress", [f for f in files if f.endswith("_gravity.npz")]),
              ("out of distribution", [f for f in files if f.endswith("_ood.npz")])]
    groups = [(g, fs) for g, fs in groups if fs]
    fig, axes = plt.subplots(len(groups), 2, figsize=(7.0, 2.8 * len(groups)), squeeze=False,
                             constrained_layout=True)
    for row, (title, fs) in enumerate(groups):
        ax_bar, ax_tr = axes[row]
        names, rates, errs = [], [], []
        for k, f in enumerate(fs):
            d = np.load(os.path.join(OUT, f))
            name = f.replace("_ood", "").replace("_gravity", "").replace(".npz", "")
            p, n = d["success"].mean(), len(d["success"])
            names.append(name)
            rates.append(p)
            errs.append(1.96 * np.sqrt(p * (1 - p) / n))          # 95% interval
            tr = d["trace"]
            x = np.arange(1, tr.shape[1] + 1)
            med = np.nanmedian(tr, axis=0)
            ax_tr.plot(x, med, marker="o", ms=3, label=name, color=f"C{k}")
            ax_tr.fill_between(x, np.nanpercentile(tr, 25, axis=0), np.nanpercentile(tr, 75, axis=0),
                               color=f"C{k}", alpha=0.15)
        ax_bar.bar(range(len(names)), rates, yerr=errs, color=[f"C{k}" for k in range(len(names))], capsize=3)
        ax_bar.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=7)
        ax_bar.set(ylabel="mission success", ylim=(0, 1), title=f"({'abc'[row]}) success, {title}")
        ax_tr.axhline(float(d["tolerance"]), color="k", lw=0.8, ls="--")
        ax_tr.set(xlabel="hop", ylabel="distance to goal [m]", title="distance after each hop (median, IQR)")
        ax_tr.legend(fontsize=6)
        for ax in (ax_bar, ax_tr):
            ax.grid(alpha=0.3)
    path = os.path.join(OUT, "fig_p2_results.png")
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run names in out/runs/")
    ap.add_argument("--checkpoint", default="policy.pt")
    ap.add_argument("--mission", choices=MISSIONS, default="primary")
    ap.add_argument("--rebound-aware", action="store_true", help="use rebound control for baselines and wheeled policies")
    ap.add_argument("--gravity-stress", action="store_true", help="randomize gravity scale 0.8–1.2")
    ap.add_argument("--tune", action="store_true", help="select aim fraction on matched training sites")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--fraction", type=float, help="override training-site calibration")
    ap.add_argument("--baseline", action="store_true", help="classical ballistic aim-and-re-aim")
    ap.add_argument("--creep", action="store_true", help="fixed 15 cm hops at the goal")
    ap.add_argument("--terrain", action="store_true", help="terrain-aware landing-site heuristic")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--ood", action="store_true", help="parameters outside the training ranges")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", default=OUT, help="evaluation directory")
    ap.add_argument("--validation", action="store_true", help="fresh scenarios on training sites")
    args = ap.parse_args()
    if args.validation:
        global EVAL_SEED
        EVAL_SEED = 873421
        args.out = os.path.join(args.out, "validation")
    if args.episodes <= 0 or args.workers <= 0:
        ap.error("Episodes and workers must be positive.")
    OUT = os.path.join(args.out, args.mission)
    if args.rebound_aware:
        OUT = os.path.join(OUT, "rebound")
    if args.ood and args.gravity_stress:
        ap.error("choose one stress test")
    suffix = "_ood" if args.ood else "_gravity" if args.gravity_stress else ""
    # Apply the same mission settings to all methods, including old checkpoints.
    mission = dataclasses.replace(EnvConfig(rebound_aware=args.rebound_aware), **MISSIONS[args.mission])
    extra = {key: getattr(mission, key) for key in ("goal_range", "deadline", "tolerance",
             "g_scale_range", "structured", "strict_routes", "max_hops", "blocked_goal_frac")}
    extra["sites"] = tuple(TRAIN_SITES if args.validation else TEST_SITES)
    if args.ood:
        extra.update(OOD)
    if args.gravity_stress:
        extra["g_scale_range"] = (0.8, 1.2)
    calibration = os.path.join(OUT, "training")
    if args.tune:
        os.makedirs(calibration, exist_ok=True)
        scores = {}
        for fraction in (0.55, 0.7, 0.85, 1.0):
            cfg = dataclasses.replace(mission, sites=tuple(TRAIN_SITES), aim_fraction=fraction)
            scores[fraction] = evaluate(f"training/aim_{fraction}", cfg, "tuned", args.episodes, args.workers)
        best = max(scores, key=lambda f: (scores[f][0], -scores[f][1]))
        with open(os.path.join(calibration, "aim.json"), "w") as f:
            json.dump(dict(fraction=best, success_and_seconds=scores), f, indent=2)
        print("Training-site aim fraction", best)
    if args.tuned:
        if args.fraction is None:
            calibration_path = os.path.join(calibration, "aim.json")
            if not os.path.isfile(calibration_path):
                ap.error("Run --tune for this mission or specify --fraction.")
            with open(calibration_path) as f:
                args.fraction = json.load(f)["fraction"]
        if not 0 < args.fraction <= 1:
            ap.error("Aim fraction must be in (0, 1].")
        extra["aim_fraction"] = args.fraction
    for method in ("baseline", "tuned", "adaptive", "terrain", "creep"):
        if getattr(args, method):
            evaluate(method + suffix, dataclasses.replace(mission, **extra), method,
                     args.episodes, args.workers)
    if args.runs:
        from train import load_policy
        for run in args.runs:
            model, cfg = load_policy(os.path.join(RUNS, run), args.checkpoint)
            if args.rebound_aware and cfg.use_wheels:
                cfg = dataclasses.replace(cfg, rebound_aware=True, touchdown_only=False)
            act = lambda o, m=model: np.clip(m.act(o, deterministic=True)[0], -1, 1)   # noqa: E731
            evaluate(run + suffix, dataclasses.replace(cfg, **extra), act, args.episodes, args.workers)
    if args.plot:
        plot()


if __name__ == "__main__":
    main()
