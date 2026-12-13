"""
Decimate the Bennu shape model so polyhedron gravity is fast enough to call every step.

The full STL (49k faces) costs ~7 ms per gravity call. Polyhedron cost grows with the
number of faces, so we simplify the mesh and use the SAME simplified mesh for both gravity
and MuJoCo collision. This script reports how much the gravity field changes, using the
full-resolution polyhedron as the reference.

    python make_bennu_mesh.py           writes assets/bennu_<N>.stl
"""
import time
import numpy as np
import fast_simplification
from gravity import Polyhedron, load_stl, save_stl, mesh_from_triangles

SOURCE = "assets/bennu.stl"     # in km
SCALE = 1000.0                  # km -> m
MASS = 7.329e10                 # kg (Scheeres et al. 2019)
TARGET_FACES = [1500, 3000, 6000]


full_v, full_f = mesh_from_triangles(load_stl(SOURCE, SCALE))
full = Polyhedron(full_v, full_f, density=1.0)
full = Polyhedron(full_v, full_f, density=MASS / full.volume)

# test points: 200 random directions, 1 m and 20 m above the full mesh's surface
rng = np.random.default_rng(0)
dirs = rng.normal(size=(200, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
def surface_radius(u, lo=150.0, hi=320.0):
    """Radius of the surface along unit direction u, by bisection on the inside test."""
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if full.inside(mid * u) else (lo, mid)
    return hi
surface_r = np.array([surface_radius(u) for u in dirs])
points = {h: (surface_r + h)[:, None] * dirs for h in (1.0, 20.0)}
a_full = {h: full.accel(p) for h, p in points.items()}

print(f"full mesh: {len(full_f)} faces, volume {full.volume:.4e} m^3, density {full.density:.0f} kg/m^3\n")
print("faces   ms/call  volume change | gravity change vs full mesh, max (mean)")
print("                               |      1 m above        20 m above")
for target in TARGET_FACES:
    v, f = fast_simplification.simplify(full_v, full_f, target_reduction=1 - target / len(full_f))
    body = Polyhedron(v, f, density=full.density)      # same density as the full model

    t0 = time.perf_counter()
    for _ in range(100):
        body.accel(points[1.0][0])
    ms = (time.perf_counter() - t0) / 100 * 1e3

    cols = []
    for h in (1.0, 20.0):
        rel = np.linalg.norm(body.accel(points[h]) - a_full[h], axis=1) / np.linalg.norm(a_full[h], axis=1)
        cols.append(f"{rel.max():.1e} ({rel.mean():.0e})")
    print(f"{len(f):5d}  {ms:7.2f}  {body.volume / full.volume - 1:+12.2%} | " + "".join(f"{c:>18}" for c in cols))
    save_stl(f"assets/bennu_{len(f)}.stl", v, f, SCALE)
