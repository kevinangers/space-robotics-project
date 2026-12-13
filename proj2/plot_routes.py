"""Show the geometry checks for the first two primary benchmark scenarios."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from env import BennuHopEnv, EnvConfig, TEST_SITES
from eval import EVAL_SEED


def plot_routes():
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.3), facecolor="#10171f")
    fig.subplots_adjust(left=.055, right=.975, top=.795, bottom=.17, wspace=.12)
    fig.text(.055, .925, "Bennu   /   Route selection", weight="bold", color="white", size=18)
    fig.text(.055, .862, "Two held-out scenarios     •     Shaded terrain at 5 cm resolution     •     Axes in meters",
             color="#b6c7d4", size=11)
    env = BennuHopEnv(EnvConfig(sites=tuple(TEST_SITES)))
    for worker, ax in enumerate(axes):
        seed = int(np.random.default_rng(EVAL_SEED + 1000*worker).integers(1 << 60))
        env.reset(seed=seed, blocked=bool(worker))
        patch = env.sim.patch
        shade = LightSource(azdeg=315, altdeg=34).hillshade(patch.heights[::-1], dx=patch.cell, dy=patch.cell)
        hs = patch.half_size + patch.cell / 2
        ax.imshow(shade, extent=(-hs,hs,-hs,hs), cmap="gray", vmin=-0.08, vmax=1.3)
        mid = (env.start + env.goal)/2
        ax.set_xlim(mid[0]-2,mid[0]+2)
        ax.set_ylim(mid[1]-2,mid[1]+2)
        ax.tick_params(colors="#afc3d2", labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if env.detour is not None:
            ax.plot(*np.array([env.start, env.detour, env.goal]).T, color="#61ecff", lw=2.2)
            ax.scatter(*env.detour, s=70, c="#61ecff", marker="D", edgecolor="black", zorder=4)
        ax.plot(*np.array([env.start, env.goal]).T, color="#ffbb54", lw=2.3, ls="--")
        ax.scatter(*env.start, s=92, marker="s", color="white", edgecolor="black", zorder=4)
        ax.add_patch(plt.Circle(env.goal, env.cfg.tolerance, fill=False, lw=3, color="#92ff88", zorder=5))
        label = "Obstructed" if worker else "Clear"
        ax.set_title(f"{label}   /   {np.linalg.norm(env.goal-env.start):.2f} m", loc="left", color="white", weight="bold")
    for x, color, label in [(.055,"white","■  Start"),(.19,"#92ff88","○  Goal region"),
                            (.40,"#ffbb54","– –  Direct route"),(.64,"#61ecff","◆  Candidate landing site")]:
        fig.text(x,.087,label,color=color,weight="bold",size=11)
    fig.text(.055,.035,"Lines show ground tracks checked by the sampler. Actual flight and settling depend on the controller and contact dynamics.",
             color="#b6c7d4", size=9)
    out = Path(__file__).parent / "out" / "mission_eval"
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "routes.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_routes()
