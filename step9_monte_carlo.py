"""
Step 9 (Experiment 3): how contact uncertainty propagates into hop outcomes.

The Experiment 2 hop on rotating Bennu (30 N, 2 cm/s, 45 deg, toward east) is repeated N_RUNS
times with random surface properties and random initial attitude:
    restitution e ~ U[0.2, 0.8],  friction mu ~ U[0.1, 0.9],  attitude ~ uniform random rotation
The launch is identical, so every run follows the same first flight; all spread comes from
what happens at and after the first touchdown.

Runs in parallel, one simulator per worker process.

    python step9_monte_carlo.py              writes exp3_results.npz and fig3_monte_carlo.png (~8 min)
    python step9_monte_carlo.py --plot-only  re-plot from exp3_results.npz
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool

N_RUNS = 50
SEED = 0
BENNU_MASS = 7.329e10
MESH_FILE = "assets/bennu_3000.stl"
LAT, LON = 30.0, 0.0
SPEED, ELEVATION, AZIMUTH = 0.02, 45.0, 0.0      # same hop as Experiment 2
E_RANGE, MU_RANGE = (0.2, 0.8), (0.1, 0.9)


def random_quaternion(rng):
    """Uniformly random rotation (normalized 4D Gaussian)."""
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def init_worker():
    """Build one simulator per process (imports here so each worker loads its own MuJoCo)."""
    global sim, site, normal, v_launch
    from gravity import Polyhedron
    from rotating import BENNU_OMEGA
    from hop import HopSimulator, ConvexHullSurface
    gravity = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
    sim = HopSimulator("bennu.xml", gravity, BENNU_OMEGA, ConvexHullSurface(gravity.vertices))
    site, normal = sim.surface.site(LAT, LON)
    v_launch = sim.launch_velocity(normal, SPEED, ELEVATION, AZIMUTH)


def run_one(args):
    e, mu, quat = args
    sim.set_contact(restitution=e, friction=mu)
    res = sim.run_hop(site, normal, v_launch, quat=quat)
    first = res.touchdowns[0][1] if res.touchdowns else res.final_position
    return dict(outcome=res.outcome, duration=res.duration, n_bounces=res.n_bounces,
                first_touchdown=first, final_position=res.final_position)


def summarize_and_plot(path="exp3_results.npz"):
    d = np.load(path)
    e, mu, final, first = d["e"], d["mu"], d["final"], d["first"]
    outcomes, bounces, durations, east, north = d["outcomes"], d["bounces"], d["durations"], d["east"], d["north"]
    dist = np.linalg.norm(final, axis=1)
    moving = outcomes == "timeout"            # still moving when max_time (4 h) ran out
    rest = ~moving

    # --- Summary ------------------------------------------------------------------
    print("outcomes:", {str(o): int(np.sum(outcomes == o)) for o in np.unique(outcomes)})
    print(f"  still moving at 4 h: mu = {np.round(mu[moving], 2)}, e = {np.round(e[moving], 2)}")
    print(f"first touchdown spread (std of position): {np.linalg.norm(first.std(axis=0)):.2f} m "
          f"(identical first flight; only the launch attitude differs)")
    print(f"settled runs, distance from site: median {np.median(dist[rest]):.0f} m, "
          f"range {dist[rest].min():.0f}-{dist[rest].max():.0f} m, spread (std of position) "
          f"{np.linalg.norm(final[rest].std(axis=0)):.0f} m")
    print(f"settled runs, bounces: median {np.median(bounces[rest]):.0f}, "
          f"range {bounces[rest].min()}-{bounces[rest].max()}")
    print(f"settled runs, time to settle: median {np.median(durations[rest]) / 60:.0f} min, "
          f"range {durations[rest].min() / 60:.0f}-{durations[rest].max() / 60:.0f} min")
    print(f"settled runs, correlation of distance with e:  {np.corrcoef(e[rest], dist[rest])[0, 1]:+.2f}")
    print(f"settled runs, correlation of distance with mu: {np.corrcoef(mu[rest], dist[rest])[0, 1]:+.2f}")

    # --- Figure 3 ---------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    style = dict(vmin=0.1, vmax=0.9, cmap="viridis", s=18, linewidths=0.6)
    sc = ax1.scatter(final[rest] @ east, final[rest] @ north, c=mu[rest], edgecolors="k", **style)
    ax1.scatter(final[moving] @ east, final[moving] @ north, facecolors="none",
                edgecolors=plt.cm.viridis((mu[moving] - 0.1) / 0.8), **{**style, "cmap": None,
                "vmin": None, "vmax": None}, label="still moving at 4 h")
    ax1.plot(first @ east, first @ north, "kx", ms=5, label="1st touchdown")
    ax1.plot(0, 0, "k*", ms=8, label="launch site")
    ax1.set(xlabel="east [m]", ylabel="north [m]", title="(a) final positions")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.legend(fontsize=6.5, loc="upper left")
    fig.colorbar(sc, ax=ax1, label=r"friction $\mu$")
    sc2 = ax2.scatter(mu[rest], dist[rest], c=e[rest], cmap="plasma", vmin=0.2, vmax=0.8, s=18,
                      edgecolors="k", linewidths=0.3)
    ax2.set(xlabel=r"friction $\mu$", ylabel="rest distance from site [m]",
            title="(b) distance traveled (settled runs)")
    fig.colorbar(sc2, ax=ax2, label="restitution $e$")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.savefig("fig3_monte_carlo.png", dpi=200)
    print("wrote fig3_monte_carlo.png")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:              # re-plot saved results without re-simulating
        summarize_and_plot()
        sys.exit()

    rng = np.random.default_rng(SEED)
    e = rng.uniform(*E_RANGE, N_RUNS)
    mu = rng.uniform(*MU_RANGE, N_RUNS)
    quats = [random_quaternion(rng) for _ in range(N_RUNS)]

    workers = min(10, os.cpu_count())
    t0 = time.perf_counter()
    with Pool(workers, initializer=init_worker) as pool:
        results = []
        for k, r in enumerate(pool.imap(run_one, zip(e, mu, quats))):
            results.append(r)
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{N_RUNS} runs done ({time.perf_counter() - t0:.0f} s)")
    print(f"{N_RUNS} runs on {workers} workers in {time.perf_counter() - t0:.0f} s\n")

    # Local east/north frame at the launch site (same as Figure 2).
    init_worker()
    east = np.cross([0, 0, 1.0], normal); east /= np.linalg.norm(east)
    north = np.cross(normal, east)
    np.savez("exp3_results.npz", e=e, mu=mu,
             final=np.array([r["final_position"] for r in results]) - site,
             first=np.array([r["first_touchdown"] for r in results]) - site,
             outcomes=np.array([r["outcome"] for r in results]),
             bounces=np.array([r["n_bounces"] for r in results]),
             durations=np.array([r["duration"] for r in results]), east=east, north=north)
    summarize_and_plot()
