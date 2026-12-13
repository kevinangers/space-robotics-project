"""
Figure 1 (concept of operations): the nominal 2 cm/s hop on rotating Bennu.
    (a) the whole asteroid, with the hop region boxed
    (b) a zoomed render of the launch region showing the bouncing path
    (c) height above the surface along the path

    python make_fig_conops.py          writes fig_conops.png
"""
import numpy as np
import mujoco
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from gravity import Polyhedron
from rotating import BENNU_OMEGA
from hop import HopSimulator, ConvexHullSurface

BENNU_MASS = 7.329e10
MESH_FILE = "assets/bennu_3000.stl"
LAT, LON = 30.0, 0.0                       # same launch site and hop as Experiment 2
SPEED, ELEVATION, AZIMUTH = 0.02, 45.0, 0.0
RESTITUTION, FRICTION = 0.5, 0.5
COLOR = "#f28e2b"
SIZE = 720                                 # square renders, pixels

gravity = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
sim = HopSimulator("bennu.xml", gravity, BENNU_OMEGA, ConvexHullSurface(gravity.vertices))
sim.set_contact(RESTITUTION, FRICTION)
site, normal = sim.surface.site(LAT, LON)
hop = sim.run_hop(site, normal, sim.launch_velocity(normal, SPEED, ELEVATION, AZIMUTH))
print(f"{hop.outcome} after {hop.duration:.0f} s, {hop.n_bounces} touchdowns, "
      f"rest {np.linalg.norm(hop.final_position - site):.1f} m from site")


def thin(r, spacing):
    """Keep points at least `spacing` apart (the log has one point per timestep)."""
    keep = [r[0]]
    for p in r[1:]:
        if np.linalg.norm(p - keep[-1]) > spacing:
            keep.append(p)
    return np.array(keep + [r[-1]])


def render(lookat, view, distance, path_radius):
    """Render with the hop path drawn as scene geoms, so the asteroid occludes it.
    `view` points from the look-at point toward the camera. Returns the image and a
    function mapping world points to pixel coordinates for that camera."""
    model, data = sim.model, sim.data
    data.qpos[0:3] = hop.final_position
    mujoco.mj_forward(model, data)
    view = view / np.linalg.norm(view)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance = lookat, distance
    cam.azimuth = np.degrees(np.arctan2(-view[1], -view[0]))
    cam.elevation = np.degrees(np.arcsin(-view[2]))
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0                                 # hide the oversized rover marker
    rgba = np.array([int(COLOR[i:i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0], np.float32)

    with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
        scene = renderer.scene
        renderer.update_scene(data, camera=cam, scene_option=opt)
        for p0, p1 in zip(path[:-1], path[1:]):
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.zeros(9), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, path_radius, p0, p1)
            g.emission = 0.5
            scene.ngeom += 1
        image = renderer.render()
        c = scene.camera[0]
        pos, fwd, up = np.array(c.pos), np.array(c.forward), np.array(c.up)
        near, top, bottom, center = c.frustum_near, c.frustum_top, c.frustum_bottom, c.frustum_center
    right = np.cross(fwd, up)
    half_w = 0.5 * (top - bottom)

    def project(p):
        d = np.asarray(p) - pos
        x, y = near * (d @ right) / (d @ fwd), near * (d @ up) / (d @ fwd)
        return np.array([(x - center + half_w) / (2 * half_w) * SIZE,
                         (top - y) / (top - bottom) * SIZE])
    return image, project


path = thin(hop.r, 0.3)
mid = 0.5 * (site + hop.final_position)
n_mid = mid / np.linalg.norm(mid)
side = np.cross(hop.final_position - site, n_mid)
side *= np.sign(side[0]) / np.linalg.norm(side)        # from the sunlit (+x) side
# Both panels look from the same oblique direction, so (b) is a true zoom of the box in (a).
view = side + 0.35 * n_mid
WIDE_AT, WIDE_DIST = 0.8 * mid, 850.0
ZOOM_AT, ZOOM_DIST = mid + 2 * n_mid, 150.0
wide_img, wide_proj = render(WIDE_AT, view, WIDE_DIST, 2.0)
zoom_img, zoom_proj = render(ZOOM_AT, view, ZOOM_DIST, 0.3)

# --- figure ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
fig = plt.figure(figsize=(3.5, 3.2), constrained_layout=True)
grid = fig.add_gridspec(2, 2, height_ratios=[1.75, 1])
ax_wide, ax_zoom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
ax_h = fig.add_subplot(grid[1, :])

for ax, img, proj, title in ((ax_wide, wide_img, wide_proj, "(a) Bennu"),
                             (ax_zoom, zoom_img, zoom_proj, "(b) Launch region")):
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(title, loc="left")
    ax.plot(*proj(site), "*", ms=7, color="white", mec="black", mew=0.4)
    ax.plot(*proj(hop.final_position), "o", ms=4, color=COLOR, mec="white", mew=0.7)

# Box in (a) = the zoom camera's field of view, scaled by the ratio of camera distances.
wide_cam = WIDE_AT + WIDE_DIST * view / np.linalg.norm(view)
box = SIZE * ZOOM_DIST / np.linalg.norm(wide_cam - ZOOM_AT)
lo = wide_proj(ZOOM_AT) - box / 2
ax_wide.add_patch(Rectangle(lo, box, box, fill=False, ec="white", lw=0.7))
for y_wide, y_zoom in ((lo[1], 0), (lo[1] + box, SIZE)):
    fig.add_artist(ConnectionPatch((lo[0] + box, y_wide), (0, y_zoom), "data", "data",
                                   axesA=ax_wide, axesB=ax_zoom, color="0.5", lw=0.5))

# (c) height above the surface along the path
height = np.array([sim.surface.clearance(r) for r in hop.r]) - sim.surface.clearance(hop.r[0])
height = np.clip(height, 0, None)
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(hop.r, axis=0), axis=1))])
ax_h.plot(dist, height, color=COLOR, lw=1)
ax_h.plot(0, 0, "*", color="white", mec="black", mew=0.5, ms=7, clip_on=False)
ax_h.plot(dist[-1], 0, "o", color=COLOR, mec="black", mew=0.5, ms=4, clip_on=False)
ax_h.set(xlabel="distance traveled over the surface [m]", ylabel="height [m]",
         xlim=(0, dist[-1] * 1.02), ylim=(0, height.max() * 1.1))
ax_h.set_title("(c) Hopping rover trajectory", loc="left")
ax_h.grid(True, alpha=0.3, lw=0.4)
ax_h.spines[["top", "right"]].set_visible(False)

fig.savefig("fig_conops.png", dpi=300)
print("wrote fig_conops.png")
