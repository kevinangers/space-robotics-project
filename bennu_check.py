"""
Bennu check: load bennu.xml, confirm the mesh sits where the STL says, build the
polyhedron gravity from the same STL, drop the rover onto the north pole, render frames.

    python bennu_check.py
"""
import numpy as np
import mujoco
import imageio.v3 as iio
from gravity import Polyhedron, PointMass, load_stl, G

BENNU_MASS = 7.329e10        # kg (Scheeres et al. 2019, GM = 4.892 m^3/s^2)
MESH_FILE = "assets/bennu_3000.stl"   # decimated by make_bennu_mesh.py; must match bennu.xml

model = mujoco.MjModel.from_xml_path("bennu.xml")
data = mujoco.MjData(model)
rover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover")
geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "asteroid")
mesh_id = model.geom_dataid[geom_id]

# --- 1. Is the mesh where the STL says? -------------------------------------
# MuJoCo re-centers mesh vertices on the mesh's own frame and compensates with the
# geom's pos/quat. Transform back to world and compare with the raw STL.
tri = load_stl(MESH_FILE, scale=1000.0)
mujoco.mj_forward(model, data)
adr, n = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
verts = model.mesh_vert[adr:adr + n] @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
stl_verts = tri.reshape(-1, 3)
print(f"mesh: {len(tri)} triangles, {n} vertices in MuJoCo")
print(f"  bbox min  MuJoCo {verts.min(0).round(2)}  STL {stl_verts.min(0).round(2)}")
print(f"  bbox max  MuJoCo {verts.max(0).round(2)}  STL {stl_verts.max(0).round(2)}")
assert np.allclose(verts.min(0), stl_verts.min(0), atol=0.01), "mesh moved!"

# --- 2. Gravity for the same shape ------------------------------------------
body = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
print(f"\npolyhedron: {len(body.faces)} faces, volume {body.volume:.4e} m^3, "
      f"density {body.density:.0f} kg/m^3, COM = {body.center_of_mass.round(2)} m")

# --- 3. Drop test onto the north pole ---------------------------------------
# Find the true mesh surface straight down from above the pole. (mj_ray hits the real
# triangles; collision uses the convex hull, which can sit up to ~9 m higher.)
geomid = np.zeros(1, dtype=np.int32)
top = mujoco.mj_ray(model, data, np.array([0, 0, 1000.0]), np.array([0, 0, -1.0]),
                    None, 1, rover_id, geomid)   # ignore the rover itself
z_surface = 1000.0 - top
print(f"north-pole surface at z = {z_surface:.2f} m")
g = body.accel([0, 0, z_surface])
print(f"  gravity there: {g.round(7)} m/s^2  (point mass would give {PointMass(G*BENNU_MASS).accel([0,0,z_surface])[2]:.2e})")

data.qpos[0:3] = [0, 0, z_surface + 1.0]   # 1 m above the surface (box center)
data.qvel[:] = 0
mujoco.mj_forward(model, data)
for _ in range(int(400 / model.opt.timestep)):            # 400 s
    data.xfrc_applied[rover_id, :3] = model.body_mass[rover_id] * body.accel(data.qpos[0:3])
    mujoco.mj_step(model, data)
height = data.qpos[2] - z_surface
print(f"after {data.time:.0f} s: box center {height:.3f} m above the true surface "
      f"(0.05 = resting on it; more = resting on the hull above it), "
      f"speed {np.linalg.norm(data.qvel[0:3]):.1e} m/s, contacts {data.ncon}, "
      f"inside body: {body.inside(data.qpos[0:3])}")

# --- 4. Render ---------------------------------------------------------------
with mujoco.Renderer(model, height=720, width=1280) as renderer:
    renderer.update_scene(data, camera="wide")
    iio.imwrite("bennu_wide.png", renderer.render())
    opt = mujoco.MjvOption()
    opt.geomgroup[2], opt.geomgroup[4] = 0, 1             # height colors instead of rock
    renderer.update_scene(data, camera="wide", scene_option=opt)
    iio.imwrite("bennu_wide_height.png", renderer.render())
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0                                  # hide the oversized marker
    renderer.update_scene(data, camera="chase", scene_option=opt)
    iio.imwrite("bennu_chase.png", renderer.render())
print("\nwrote bennu_wide.png, bennu_wide_height.png and bennu_chase.png")
