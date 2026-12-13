"""
Step 8 (Experiment 2): effect of irregular gravity and rotation on a hop.

The same hop (same site, same launch velocity vector) under four conditions:
    {sphere, Bennu} x {non-rotating, rotating}
"Sphere" = a sphere with Bennu's mass (point-mass gravity) whose radius passes exactly
through the launch site, so all four hops start from the same point. "Bennu" = the
polyhedron gravity and convex-hull collision of the shape model.

We report, relative to the sphere / non-rotating baseline: time of first touchdown, where
it lands, and where the rover finally comes to rest.

    python step8_gravity_rotation.py          writes fig2_gravity_rotation.png and
                                              exp2_trajectories.npz (for render_exp2.py)
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from gravity import Polyhedron, PointMass, G
from rotating import BENNU_OMEGA
from hop import HopSimulator, ConvexHullSurface, SphereSurface

BENNU_MASS = 7.329e10
MESH_FILE = "assets/bennu_3000.stl"
LAT, LON = 30.0, 0.0                    # launch site
SPEED, ELEVATION, AZIMUTH = 0.02, 45.0, 0.0   # 2 cm/s, 45 deg, toward local east
RESTITUTION, FRICTION = 0.5, 0.5

bennu_gravity = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
bennu_surface = ConvexHullSurface(bennu_gravity.vertices)
site, bennu_normal = bennu_surface.site(LAT, LON)
R_sphere = np.linalg.norm(site)

# Sphere scene: bennu.xml with the asteroid mesh swapped for a sphere of radius R_sphere.
bennu_xml = open("bennu.xml").read()
sphere_xml = bennu_xml.replace(
    '<geom name="asteroid" type="mesh" mesh="bennu" material="regolith" group="3"/>',
    f'<geom name="asteroid" type="sphere" size="{R_sphere}" material="regolith"/>')
assert sphere_xml != bennu_xml

# One launch velocity for all four runs, set from Bennu's local surface at the site.
v_launch = HopSimulator.launch_velocity(bennu_normal, SPEED, ELEVATION, AZIMUTH)

no_spin = np.zeros(3)
conditions = {
    "sphere, non-rotating": (sphere_xml, PointMass(G * BENNU_MASS), no_spin, SphereSurface(R_sphere)),
    "sphere, rotating":     (sphere_xml, PointMass(G * BENNU_MASS), BENNU_OMEGA, SphereSurface(R_sphere)),
    "Bennu, non-rotating":  ("bennu.xml", bennu_gravity, no_spin, bennu_surface),
    "Bennu, rotating":      ("bennu.xml", bennu_gravity, BENNU_OMEGA, bennu_surface),
}

print(f"launch site {site.round(1)} m (sphere radius {R_sphere:.1f} m), "
      f"launch velocity {v_launch.round(4)} m/s\n")
results, sims = {}, {}
for name, (xml, gravity, omega, surface) in conditions.items():
    sim = HopSimulator(xml, gravity, omega, surface)
    sim.set_contact(RESTITUTION, FRICTION)
    _, normal = surface.site(LAT, LON)
    t0 = time.perf_counter()
    results[name] = sim.run_hop(site, normal, v_launch)
    sims[name] = sim
    print(f"{name:22s} done in {time.perf_counter() - t0:5.1f} s wall")

# --- Table -----------------------------------------------------------------------
base = results["sphere, non-rotating"]
base_land = base.touchdowns[0][1]
print(f"\n{'condition':22s} {'1st touchdown':>13s} {'from site':>10s} {'vs baseline':>12s} "
      f"{'rest from site':>15s} {'bounces':>8s}  outcome")
for name, res in results.items():
    t_land, r_land = res.touchdowns[0]
    print(f"{name:22s} {t_land:11.0f} s {np.linalg.norm(r_land - site):8.1f} m "
          f"{np.linalg.norm(r_land - base_land):10.1f} m {np.linalg.norm(res.final_position - site):13.1f} m "
          f"{res.n_bounces:8d}  {res.outcome}")
print(f"\nfirst-touchdown time relative to baseline: "
      + ", ".join(f"{n}: {res.touchdowns[0][0] / base.touchdowns[0][0]:.2f}x" for n, res in results.items()))

# Save the trajectories so render_exp2.py can replay them without re-simulating.
# Keys: "<k>_t", "<k>_r", "<k>_q" for condition number k (in the order of `conditions`).
saved = {"names": np.array(list(results)), "site": site, "R_sphere": R_sphere}
for k, res in enumerate(results.values()):
    saved[f"{k}_t"], saved[f"{k}_r"], saved[f"{k}_q"] = res.t, res.r, res.q
    saved[f"{k}_touchdown_times"] = np.array([t for t, _ in res.touchdowns])
np.savez_compressed("exp2_trajectories.npz", **saved)
print("wrote exp2_trajectories.npz")


# --- Figure 2 ----------------------------------------------------------------------
# Local frame at the launch site: east, north, up (from Bennu's surface normal).
up = bennu_normal
east = np.cross([0, 0, 1.0], up); east /= np.linalg.norm(east)
north = np.cross(up, east)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
colors = {"sphere, non-rotating": "C0", "sphere, rotating": "C1",
          "Bennu, non-rotating": "C2", "Bennu, rotating": "C3"}
for name, res in results.items():
    d = res.r - site
    c = colors[name]
    # (a) ground track seen from above
    ax1.plot(d @ east, d @ north, color=c, lw=1, label=name)
    land = res.touchdowns[0][1] - site
    ax1.plot(land @ east, land @ north, "x", color=c, ms=6)
    rest = res.final_position - site
    ax1.plot(rest @ east, rest @ north, "o", color=c, ms=5, fillstyle="none")
    # (b) height above the surface during the first flight
    first = res.t <= res.touchdowns[0][0]
    height = np.array([sims[name].surface.clearance(r) for r in res.r[first]])
    ax2.plot(res.t[first] / 60, height, color=c, lw=1.2)
ax1.plot(0, 0, "k*", ms=8)
ax1.set(xlabel="east [m]", ylabel="north [m]", title="(a) ground track (x: 1st touchdown, o: rest)")
ax1.set_aspect("equal", adjustable="datalim")
ax1.legend(fontsize=6.5, loc="best")
ax2.set(xlabel="time [min]", ylabel="height above surface [m]", title="(b) first flight")
for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
fig.savefig("fig2_gravity_rotation.png", dpi=200)
print("wrote fig2_gravity_rotation.png")
