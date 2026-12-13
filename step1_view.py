"""
Step 1 live viewer, using the *passive* viewer: YOUR loop steps the physics and the
viewer just draws. This is the pattern you'll need from Step 3 on, because every step
you'll write your own gravity force into data.xfrc_applied before calling mj_step.

On macOS the passive viewer must be launched with mjpython (installed with mujoco):
    mjpython step1_view.py

Viewer controls: left-drag rotate, right-drag pan, scroll zoom, double-click a body to
select it, press 1 to toggle the orange marker (geom group 1), [ and ] to cycle cameras,
Space to pause, Tab to show/hide the side panels.
"""
import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# give the rover a gentle drift and spin so you can see it float
data.qvel[0:3] = [0.05, 0.0, 0.1]   # m/s, world frame
data.qvel[3:6] = [0.3, 0.5, 0.0]    # rad/s, body frame

with mujoco.viewer.launch_passive(model, data) as viewer:
    # start the free camera looking at the rover from a few meters away
    viewer.cam.lookat[:] = data.qpos[0:3]
    viewer.cam.distance = 4.0
    viewer.cam.elevation = -20
    viewer.cam.azimuth = 90

    while viewer.is_running():
        t0 = time.time()

        # ---- (from Step 3 on) compute gravity here and write data.xfrc_applied ----

        mujoco.mj_step(model, data)
        viewer.cam.lookat[:] = data.qpos[0:3]   # keep the camera on the rover
        viewer.sync()                           # push the new state to the viewer

        # run at roughly real time
        dt = model.opt.timestep - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)