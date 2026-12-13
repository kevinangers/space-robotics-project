"""
Step 1 check: load the scene, inspect it, confirm the rover floats, render frames.

Run from the project folder (with the venv active):
    python step1_check.py
"""
import numpy as np
import mujoco
import imageio.v3 as iio

# --- 1. Load ---------------------------------------------------------------
# MjModel = everything that never changes (geometry, masses, options).
# MjData  = everything that changes during simulation (positions, velocities, forces, time).
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# --- 2. Inspect ------------------------------------------------------------
# Look things up by name instead of hard-coding indices.
rover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover")
jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rover_free")
qadr = model.jnt_qposadr[jnt_id]   # where this joint's coordinates start in qpos
vadr = model.jnt_dofadr[jnt_id]    # where its velocities start in qvel

print(f"MuJoCo {mujoco.__version__}")
print(f"bodies={model.nbody} (world + rover), nq={model.nq}, nv={model.nv}")
print(f"timestep={model.opt.timestep} s, gravity={model.opt.gravity}")
print(f"rover mass={model.body_mass[rover_id]:.3f} kg, "
      f"COM offset in body frame={model.body_ipos[rover_id]}")
# Free joint layout:
#   qpos[qadr:qadr+3]   position of the body origin, world frame
#   qpos[qadr+3:qadr+7] orientation quaternion (w, x, y, z)
#   qvel[vadr:vadr+3]   linear velocity, WORLD frame
#   qvel[vadr+3:vadr+6] angular velocity, BODY frame   <- easy to trip on
print(f"initial qpos={data.qpos[qadr:qadr+7]}")

# --- 3. Float test ---------------------------------------------------------
# With gravity off and no contact, the rover should move in a perfectly straight
# line at constant velocity, and keep spinning at a constant rate.
v0 = np.array([0.02, -0.01, 0.05])          # m/s
w0 = np.array([0.0, 0.0, 0.5])              # rad/s, body frame
data.qvel[vadr:vadr+3] = v0
data.qvel[vadr+3:vadr+6] = w0
mujoco.mj_forward(model, data)              # recompute derived quantities after editing state
p0 = data.qpos[qadr:qadr+3].copy()

T = 20.0
nsteps = int(round(T / model.opt.timestep))
for _ in range(nsteps):
    mujoco.mj_step(model, data)

p_expected = p0 + v0 * data.time
err = np.linalg.norm(data.qpos[qadr:qadr+3] - p_expected)
print(f"\nafter t={data.time:.2f} s:")
print(f"  position error vs straight line = {err:.2e} m")
print(f"  velocity now = {data.qvel[vadr:vadr+3]} (should equal {v0})")
print(f"  contacts = {data.ncon} (should be 0: rover is ~2 m above the surface)")
assert err < 1e-9 and data.ncon == 0, "float test failed"
print("  float test PASSED")

# --- 4. Offscreen render ---------------------------------------------------
# Renderer draws into an offscreen buffer; no window needed. Its size must fit
# inside <visual><global offwidth offheight> from the XML.
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

with mujoco.Renderer(model, height=720, width=1280) as renderer:
    # Wide shot: marker visible so you can find the rover.
    renderer.update_scene(data, camera="wide")
    iio.imwrite("step1_wide.png", renderer.render())

    # Close-up: hide geom group 1 (the marker) so we see the real 10 cm box.
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    renderer.update_scene(data, camera="chase", scene_option=opt)
    iio.imwrite("step1_chase.png", renderer.render())

print("\nwrote step1_wide.png and step1_chase.png")