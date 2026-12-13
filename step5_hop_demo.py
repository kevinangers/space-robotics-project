"""
Step 5 demo: two hops from the same site on rotating Bennu, to exercise the outcome logic.
    1. a gentle hop that bounces and settles
    2. a fast hop that escapes

    python step5_hop_demo.py          writes hop_demo.png
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from gravity import Polyhedron
from rotating import BENNU_OMEGA
from hop import HopSimulator, ConvexHullSurface

BENNU_MASS = 7.329e10
MESH_FILE = "assets/bennu_3000.stl"

gravity = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
sim = HopSimulator("bennu.xml", gravity, BENNU_OMEGA, ConvexHullSurface(gravity.vertices))
sim.set_contact(restitution=0.5, friction=0.5)

site, normal = sim.surface.site(lat_deg=30, lon_deg=0)
print(f"launch site {site.round(1)} m, local gravity {np.linalg.norm(gravity.accel(site)):.2e} m/s^2\n")

hops = {"gentle (2 cm/s)": 0.02, "fast (25 cm/s)": 0.25}
results = {}
for name, speed in hops.items():
    v_launch = sim.launch_velocity(normal, speed, elevation_deg=45, azimuth_deg=0)
    t0 = time.perf_counter()
    res = sim.run_hop(site, normal, v_launch)
    results[name] = res
    print(f"{name}: {res.outcome} after {res.duration:.0f} s simulated "
          f"({time.perf_counter() - t0:.1f} s wall, {len(res.t)} steps), {res.n_bounces} bounces")
    for i, (t, r) in enumerate(res.touchdowns[:5]):
        print(f"   touchdown {i + 1}: t = {t:7.1f} s, {np.linalg.norm(r - site):6.2f} m from launch site")
    print(f"   final position {np.linalg.norm(res.final_position - site):.2f} m from launch site\n")

# --- Figure: height above the surface and speed against time -----------------
fig, axes = plt.subplots(2, 2, figsize=(8, 4.5), constrained_layout=True, sharex="col")
for col, (name, res) in enumerate(results.items()):
    height = [sim.surface.clearance(r) for r in res.r]
    speed = np.linalg.norm(res.v, axis=1)
    axes[0, col].plot(res.t / 60, height)
    for t, r in res.touchdowns:
        axes[0, col].axvline(t / 60, color="k", lw=0.5, alpha=0.4)
    axes[0, col].set(title=f"{name}: {res.outcome}", ylabel="height above surface [m]")
    axes[1, col].semilogy(res.t / 60, speed)
    axes[1, col].set(xlabel="time [min]", ylabel="speed [m/s]")
for ax in axes.flat:
    ax.grid(True, alpha=0.3)
fig.savefig("hop_demo.png", dpi=150)
print("wrote hop_demo.png")
