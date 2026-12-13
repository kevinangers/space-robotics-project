"""
Follow-camera videos of the Experiment 2 hops, replayed from exp2_trajectories.npz.

Main view: a chase camera ~1.7 m behind and above the 10 cm rover, with the local "up"
direction kept vertical, so bounces, tumbling and sliding are visible.
Inset: the whole path on the asteroid, with an oversized marker and trail.

    python step8_gravity_rotation.py          (once, to save the trajectories)
    python render_follow.py                   all four conditions -> exp2_follow_<k>.mp4
    python render_follow.py 3                 only condition 3 (Bennu, rotating)
    python render_follow.py 3 --preview       a few still frames instead of a video

Notes on what is drawn:
  - Bennu's close-up surface is the CONVEX HULL of the mesh, because that is the surface
    MuJoCo collides with (the faceted mesh lies up to ~8 m below it in places, and the
    rover would look like it floats). The inset shows the faceted mesh.
  - Small pebbles are scattered along the path so motion is visible on the otherwise
    featureless surface. They are decoration only: they are not part of the simulation.
  - Time-lapse speed adapts: frames are spaced so the rover moves or turns a similar amount
    per frame. Quiet flight goes by fast, bounces and tumbling are slowed down.
"""
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull
from gravity import load_stl, save_stl, mesh_from_triangles

# --- Video settings -----------------------------------------------------------------
W, H = 1920, 1080               # main view
INSET_W, INSET_H = 560, 315     # path overview, top-right corner
FPS = 30
VIDEO_SECONDS = 45              # length of each video (plus a short hold at the end)
HOLD_SECONDS = 2.0
# Frame spacing: whichever needs more frames sets the pace.
MOVE_PER_FRAME = 0.05           # m the rover moves per frame
TURN_PER_FRAME = 5.0            # deg the rover rotates per frame
MAX_SIM_PER_FRAME = 20.0        # s of simulated time per frame, at most

# --- Camera and decoration --------------------------------------------------------------
CAM_BACK, CAM_UP = 1.6, 0.45    # m, chase camera offset behind / above the rover
AIM_ABOVE = 0.3                 # m, aim this far above the rover so the horizon is in view
CAM_SMOOTHING = 0.25            # 0..1, how quickly the camera catches up with the rover
TRAIL_WIDTH = 0.003             # m, trail in the main view
INSET_MARKER, INSET_TRAIL = 0.02, 0.004   # marker radius and trail width in the inset,
                                          # as fractions of the path size
PEBBLES_PER_M2 = 12
PEBBLE_SPREAD = 10.0            # m, pebbles are scattered this far around the path
PEBBLE_VIEW = 12.0              # m, only pebbles this close to the ground below the rover are drawn
COLORS = [(0.12, 0.47, 0.71), (1.0, 0.50, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)]  # as Fig. 2

MESH_FILE = "assets/bennu_3000.stl"
HULL_FILE = "assets/bennu_3000_hull.stl"
SPHERE_FILE = "assets/unit_sphere_1deg.stl"    # finely tessellated unit sphere, for drawing
FONT_BIG = ImageFont.load_default(size=40)
FONT_SMALL = ImageFont.load_default(size=28)

saved = np.load("exp2_trajectories.npz")
names = list(saved["names"])
site, R_sphere = saved["site"], float(saved["R_sphere"])


# --- Scene ---------------------------------------------------------------------------------
def write_hull_stl():
    """The convex hull of the Bennu mesh as an STL (km, like the source), with every
    triangle facing outward."""
    vertices, _ = mesh_from_triangles(load_stl(MESH_FILE, 1.0))
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    save_stl(HULL_FILE, vertices, faces)


def write_sphere_stl(n_lat=180, n_lon=360):
    """Unit sphere as a 1-degree latitude/longitude triangle mesh, faces pointing outward.
    MuJoCo's own sphere drawing is coarse: its flat facets would sit up to ~1 m below the
    true 250 m sphere the rover rests on. At 1 degree the gap is under 1 cm."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 1)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    vertices = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon            # this ring
    c, d = a + n_lon, b + n_lon                                   # next ring up
    faces = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    v = vertices[faces]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    faces = faces[area > 1e-12]                                   # drop the slivers at the poles
    save_stl(SPHERE_FILE, vertices, faces)


def scene_xml(is_sphere):
    """bennu.xml plus: a bigger offscreen buffer, a camera we move every frame, and a
    visual-only surface in group 5: Bennu's convex hull, or for the sphere scene a fine
    sphere mesh (the collision mesh becomes a sphere through the launch site, as in
    step8_gravity_rotation.py)."""
    xml = open("bennu.xml").read()
    edits = [
        ('<global offwidth="1280" offheight="720"/>', f'<global offwidth="{W}" offheight="{H}"/>'),
        ('</worldbody>', '  <camera name="follow" pos="0 0 1000"/>\n  </worldbody>'),
    ]
    if not is_sphere:
        edits += [
            ('</asset>', f'  <mesh name="bennu_hull" file="{HULL_FILE}" '
                         'scale="1000 1000 1000" inertia="shell"/>\n  </asset>'),
            ('</worldbody>', '  <geom name="hull_visual" type="mesh" mesh="bennu_hull" material="regolith" '
                             'group="5" contype="0" conaffinity="0"/>\n  </worldbody>'),
        ]
    else:
        # Collision sphere hidden (group 3, like Bennu's collision mesh); a fine visual-only
        # sphere mesh in group 5 is drawn instead (see write_sphere_stl).
        edits += [
            ('<geom name="asteroid" type="mesh" mesh="bennu" material="regolith" group="3"/>',
             f'<geom name="asteroid" type="sphere" size="{R_sphere}" material="regolith" group="3"/>\n'
             f'    <geom name="sphere_visual" type="mesh" mesh="sphere_fine" material="regolith" '
             f'group="5" contype="0" conaffinity="0"/>'),
            ('</asset>', f'  <mesh name="sphere_fine" file="{SPHERE_FILE}" '
                         f'scale="{R_sphere} {R_sphere} {R_sphere}" inertia="shell"/>\n  </asset>'),
        ]
    for old, new in edits:
        assert xml.count(old) == 1, f"bennu.xml changed? could not find: {old}"
        xml = xml.replace(old, new)
    return xml


def surface_points(directions, is_sphere):
    """Where rays from the center along unit `directions` leave the collision surface."""
    if is_sphere:
        return R_sphere * directions
    eq = HULL_PLANES                               # n . x + d <= 0 inside
    nu = directions @ eq[:, :3].T                  # (P, facets)
    t = np.where(nu > 0, -eq[:, 3] / np.where(nu > 0, nu, 1), np.inf).min(axis=1)
    return t[:, None] * directions


def local_frame(up):
    """Rotation matrix whose third column is `up` (row-major, for mjv_initGeom)."""
    x = np.cross([0.0, 0.0, 1.0], up)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(up, x), up]).reshape(-1)


def make_pebbles(path, is_sphere, rng):
    """Random small flattened rocks on the surface around the path (decoration only)."""
    length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    n = int(PEBBLES_PER_M2 * (length + 2 * PEBBLE_SPREAD) * 2 * PEBBLE_SPREAD)
    near = path[rng.integers(len(path), size=n)] + rng.uniform(-PEBBLE_SPREAD, PEBBLE_SPREAD, (n, 3))
    up = near / np.linalg.norm(near, axis=1, keepdims=True)
    pos = surface_points(up, is_sphere)
    size = rng.uniform(0.006, 0.03, (n, 3)) * [1.0, 1.0, 0.7]        # a bit flatter than wide
    gray = rng.uniform(0.22, 0.48, n)
    rgba = np.column_stack([gray, 0.97 * gray, 0.92 * gray, np.ones(n)]).astype(np.float32)
    mats = np.array([local_frame(u) for u in up])
    return pos, size, rgba, mats


def add_geom(scene, kind, size, pos, mat, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, size, pos, mat, rgba)
    scene.ngeom += 1


def add_trail(scene, points, width, rgba):
    for a, b in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom or np.allclose(a, b):
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
        g.emission = 0.7                       # self-lit, so it shows against the black sky
        scene.ngeom += 1


def look_at_quat(cam_pos, target, up):
    """Quaternion of a MuJoCo camera at cam_pos looking at target (cameras look along -z)."""
    f = target - cam_pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    mat = np.column_stack([right, np.cross(right, f), -f])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.reshape(-1))
    return quat


def overview_camera(path):
    """Free camera looking down at the whole path from above the launch site."""
    up = site / np.linalg.norm(site)
    east = np.cross([0, 0, 1.0], up)
    east /= np.linalg.norm(east)
    forward = -(np.cos(np.radians(35)) * up + np.sin(np.radians(35)) * east)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    lo, hi = path.min(axis=0), path.max(axis=0)
    cam.lookat[:] = 0.5 * (lo + hi)
    cam.distance = 0.9 * np.linalg.norm(hi - lo) + 20
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    cam.elevation = np.degrees(np.arcsin(forward[2]))
    return cam


# --- Timing -----------------------------------------------------------------------------
def adaptive_frame_times(t, r, q, n_frames):
    """Frame times spaced so each frame shows a similar amount of motion."""
    step = np.linalg.norm(np.diff(r, axis=0), axis=1)
    turn = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1)))
    need = np.maximum.reduce([step / MOVE_PER_FRAME, turn / TURN_PER_FRAME, np.diff(t) / MAX_SIM_PER_FRAME])
    s = np.concatenate([[0.0], np.cumsum(need)])
    return np.interp(np.linspace(0, s[-1], n_frames), s, t)


# --- Rendering ------------------------------------------------------------------------------
def render_condition(k, preview=False):
    name, color = names[k], COLORS[k]
    is_sphere = name.startswith("sphere")
    rgba = np.array([*color, 1.0], np.float32)
    model = mujoco.MjModel.from_xml_string(scene_xml(is_sphere))
    data = mujoco.MjData(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "follow")
    marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rover_marker")
    model.geom_rgba[marker] = rgba
    main = mujoco.Renderer(model, height=H, width=W, max_geom=20000)
    inset = mujoco.Renderer(model, height=INSET_H, width=INSET_W, max_geom=20000)

    # Visible geom groups: 0 sphere / rover, 1 big marker, 2 faceted rock, 4 height colors,
    # 5 hull (added above).
    main_opt, inset_opt = mujoco.MjvOption(), mujoco.MjvOption()
    main_opt.geomgroup[1] = 0
    for opt in (main_opt, inset_opt):
        opt.geomgroup[4] = 0
    main_opt.geomgroup[2] = 0
    main_opt.geomgroup[5] = 1                      # Bennu: hull; sphere: fine sphere mesh
    if is_sphere:
        inset_opt.geomgroup[2] = 0
        inset_opt.geomgroup[5] = 1

    # Trajectory, resampled at adaptive frame times.
    t, r, q = saved[f"{k}_t"], saved[f"{k}_r"], saved[f"{k}_q"]
    touchdowns = saved[f"{k}_touchdown_times"]
    times = adaptive_frame_times(t, r, q, VIDEO_SECONDS * FPS)
    idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)
    pos, quat = r[idx], q[idx]

    pebbles = make_pebbles(pos, is_sphere, np.random.default_rng(k))
    overview = overview_camera(pos)
    path_size = np.linalg.norm(pos.max(axis=0) - pos.min(axis=0)) + 10
    model.geom_size[marker, 0] = INSET_MARKER * path_size
    inset_trail = pos + 0.01 * path_size * pos / np.linalg.norm(pos, axis=1, keepdims=True)

    # The chase camera sits behind the rover relative to its overall direction of travel.
    travel = pos[-1] - pos[0]
    cam_target = pos[0].copy()

    frames_to_render = [0, len(times) // 8, len(times) // 3, len(times) - 1] if preview else range(len(times))
    out = f"exp2_follow_{k}.mp4"
    video = None if preview else imageio.get_writer(out, fps=FPS, quality=8, macro_block_size=8)
    for i in frames_to_render:
        data.qpos[0:3], data.qpos[3:7] = pos[i], quat[i]

        # chase camera: smoothed follow, local up kept vertical
        cam_target = pos[i] if preview else cam_target + CAM_SMOOTHING * (pos[i] - cam_target)
        up = cam_target / np.linalg.norm(cam_target)
        back = travel - (travel @ up) * up
        back = -back / np.linalg.norm(back)
        cam_pos = cam_target + CAM_BACK * back + CAM_UP * up
        model.cam_pos[cam_id] = cam_pos
        model.cam_quat[cam_id] = look_at_quat(cam_pos, pos[i] + AIM_ABOVE * up, up)
        mujoco.mj_forward(model, data)

        # main view: rover, nearby pebbles, thin trail
        main.update_scene(data, camera=cam_id, scene_option=main_opt)
        p_pos, p_size, p_rgba, p_mat = pebbles
        ground = surface_points(pos[i:i + 1] / np.linalg.norm(pos[i]), is_sphere)[0]
        for j in np.flatnonzero(np.linalg.norm(p_pos - ground, axis=1) < PEBBLE_VIEW):
            add_geom(main.scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID, p_size[j], p_pos[j], p_mat[j], p_rgba[j])
        recent = pos[: i + 1][np.linalg.norm(pos[: i + 1] - pos[i], axis=1) < 3 * PEBBLE_VIEW]
        add_trail(main.scene, recent, TRAIL_WIDTH, rgba)
        frame = Image.fromarray(main.render())

        # inset: whole path
        inset.update_scene(data, camera=overview, scene_option=inset_opt)
        add_trail(inset.scene, inset_trail[: i + 1], INSET_TRAIL * path_size, rgba)
        small = Image.fromarray(inset.render())
        x0, y0 = W - INSET_W - 30, 30
        frame.paste((255, 255, 255), (x0 - 3, y0 - 3, x0 + INSET_W + 3, y0 + INSET_H + 3))
        frame.paste(small, (x0, y0))

        # labels
        draw = ImageDraw.Draw(frame)
        speedup = (times[min(i + 1, len(times) - 1)] - times[max(i - 1, 0)]) / 2 * FPS
        n_td = int(np.sum(touchdowns <= times[i]))
        status = "settled" if i == len(times) - 1 else ("in flight" if n_td == 0 else "bouncing / sliding")
        draw.text((40, 30), name, fill=tuple(int(255 * c) for c in color), font=FONT_BIG)
        draw.text((40, 85), f"t = {int(times[i] // 3600)} h {int(times[i] % 3600 // 60):02d} min "
                            f"{int(times[i] % 60):02d} s     playback {max(speedup, 1):.0f}x",
                  fill="white", font=FONT_SMALL)
        draw.text((40, 125), f"touchdowns: {n_td}     {status}", fill="white", font=FONT_SMALL)
        draw.text((x0, y0 + INSET_H + 10), "full path", fill="white", font=FONT_SMALL)

        image = np.asarray(frame)
        if preview:
            imageio.imwrite(f"exp2_follow_{k}_preview_{i}.png", image)
        else:
            for _ in range(int(HOLD_SECONDS * FPS) if i == len(times) - 1 else 1):
                video.append_data(image)
            if i % 200 == 0:
                print(f"  {name}: frame {i}/{len(times)}")
    if video is not None:
        video.close()
        print(f"wrote {out}")
    else:
        print(f"wrote preview frames for {name}")


if not os.path.exists(HULL_FILE):
    write_hull_stl()
if not os.path.exists(SPHERE_FILE):
    write_sphere_stl()
HULL_PLANES = ConvexHull(mesh_from_triangles(load_stl(HULL_FILE, 1000.0))[0]).equations

if __name__ == "__main__":
    preview = "--preview" in sys.argv
    picks = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(len(names))
    for k in picks:
        render_condition(k, preview)
