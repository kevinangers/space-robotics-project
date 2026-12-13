"""
Project 2 videos: short hops with reaction wheels on the full-resolution rough patch.

    python proj2/render_p2.py sim          simulate the demo runs -> proj2/out/p2_runs.npz (~2 min)
    python proj2/render_p2.py compare      p2_compare_wheels.mp4: the same hop without / with wheels
    python proj2/render_p2.py episode      p2_episode.mp4: hop-and-re-aim to a goal 2 m away
    python proj2/render_p2.py terrain      p2_terrain.png: Project 1 surface vs the new patch
    python proj2/render_p2.py all
    add --preview to write a few still frames instead of a video

What is drawn:
  - Near field: the MuJoCo heightfield the rover collides with (5 cm cells, boulders and
    regolith on the full shape model). Far field: the full 49k-face shape model, drawn
    2 cm low so it never pokes through the patch (the patch is never below it).
  - A low sun so boulders cast shadows. The rover's top face is dark, one side has a blue
    stripe, so its attitude can be read.
  - Inset: a hillshade map of the whole 16 m patch with the path, start and goal.
  - Time-lapse adapts: quiet flight goes by fast, impacts and tumbling are slowed down.
"""
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from rover import (PatchHopSimulator, HopAction, demo_site, scene_xml, quat2mat,      # noqa: E402
                   face_down_error, MAX_HOP_SPEED)
from env import EPS
from terrain import full_mesh                                                       # noqa: E402
import hud                                                                          # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
RUNS = os.path.join(OUT, "p2_runs.npz")
FARFIELD = os.path.join(OUT, "farfield.stl")

FPS = 30
MOVE_PER_FRAME = 0.006          # m per frame (rover is 0.1 m)
TURN_PER_FRAME = 2.0            # deg per frame
MAX_SIM_PER_FRAME = 6.0         # s of simulated time per frame, at most
HOLD_SECONDS = 2.0
CAM_BACK, CAM_UP, AIM_ABOVE = 1.1, 0.45, 0.05
CAM_SMOOTHING = 0.08
SUN_ELEVATION, SUN_AZIMUTH = 18.0, 120.0    # deg in the patch frame
PANEL_WIDTH = 460               # px, telemetry panel (text styling is in hud.py)
MARGIN = 24                     # px between panels and the frame edge
LAUNCH_SPIN = np.array([0.03, -0.02, 0.01])  # rad/s, hop mechanism disturbance (both runs)

START = (-2.0, 0.5)             # patch coordinates [m]
GOAL = (-1.0, 0.25)             # 1.0 m from START, for the episode
COMPARE_HOP = HopAction(speed=0.005, azimuth=0.0, elevation=45.0)


# --- Simulation ----------------------------------------------------------------------------
def pack(prefix, results, store):
    """Concatenate HopResults (one after another in time) into arrays under `prefix`."""
    t0, parts, tds = 0.0, [], []
    for res in results:
        parts.append((res.t + t0, res.r, res.q, res.wheel_speed, res.contact))
        tds += [(t + t0, e) for t, _, e in res.touchdowns]
        t0 += res.t[-1]
    for k, name in enumerate(("t", "r", "q", "ws", "contact")):
        store[f"{prefix}_{name}"] = np.concatenate([p[k] for p in parts])
    store[f"{prefix}_td"] = np.array(tds).reshape(-1, 2)
    store[f"{prefix}_hop_start"] = np.cumsum([0.0] + [res.t[-1] for res in results[:-1]])


def simulate():
    patch = demo_site()
    patch.save(os.path.join(OUT, "patch.npz"))
    sim = PatchHopSimulator(patch)
    store = {}

    # 1) the same hop, without and with wheels
    for wheels in (False, True):
        sim.place(*START)
        sim.settle()
        sim.launch_spin = LAUNCH_SPIN
        res = sim.hop(HopAction(**{**COMPARE_HOP.__dict__, "use_wheels": wheels}))
        pack(f"cmp{int(wheels)}", [res], store)
        d = patch.to_local(res.final_position)[:2] - START
        print(f"compare wheels={wheels}: {res.outcome}, {res.n_bounces} bounces, moved {np.hypot(*d):.2f} m")

    # 2) episode: aim at the goal, hop, re-aim (the classical baseline (a), with wheels)
    sim.place(*START)
    sim.settle()
    rng = np.random.default_rng(1)
    hops, g = [], np.linalg.norm(sim.gravity.accel(patch.origin))
    for k in range(8):
        p = patch.to_local(sim.data.qpos[0:3])[:2]
        d = np.subtract(GOAL, p)
        dist = np.hypot(*d)
        print(f"  hop {k}: {dist:.2f} m to goal")
        if dist < EPS:
            break
        # flat-ground ballistic range at 45 deg is v^2/g; aim 70% short to allow for bounces
        speed = min(np.sqrt(0.7 * dist * g), MAX_HOP_SPEED)
        sim.launch_spin = rng.normal(0, 0.02, 3)
        res = sim.hop(HopAction(speed, np.degrees(np.arctan2(d[1], d[0])), 45.0, yaw=np.degrees(np.arctan2(d[1], d[0]))))
        hops.append(res)
    p = patch.to_local(sim.data.qpos[0:3])[:2]
    print(f"episode: {len(hops)} hops, final distance {np.hypot(*np.subtract(GOAL, p)):.2f} m")
    pack("ep", hops, store)
    store["start"], store["goal"] = np.array(START), np.array(GOAL)
    np.savez_compressed(RUNS, **store)
    print(f"wrote {RUNS}")


# --- Scene ---------------------------------------------------------------------------------
def write_farfield(patch):
    """Full-resolution Bennu mesh, sunk 2 cm, minus the triangles fully inside the patch."""
    sys.path.insert(0, ROOT)
    from gravity import save_stl, mesh_from_triangles
    tri = full_mesh()
    local = (tri - patch.origin) @ patch.frame
    inside = np.all(np.max(np.abs(local[:, :, :2]), axis=2) < patch.half_size - 0.05, axis=1)
    tri = tri[~inside]
    tri = tri - 0.02 * tri / np.linalg.norm(tri, axis=2, keepdims=True)
    v, f = mesh_from_triangles(tri)
    save_stl(FARFIELD, v, f)


def sun_direction(patch):
    el, az = np.radians(SUN_ELEVATION), np.radians(SUN_AZIMUTH)
    toward_sun = patch.frame @ np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return -toward_sun


def build_model(patch, w, h, heights=None):
    """Render scene. The heightfield (collision surface) is hidden in group 3 and the same
    heights are drawn as a smooth mesh instead (MuJoCo flat-shades heightfields)."""
    write_farfield(patch)
    visual = os.path.join(OUT, "terrain_visual.obj")
    patch.write_visual_obj(visual, heights)
    xml = scene_xml(patch, offwidth=w, offheight=h, sun_dir=sun_direction(patch),
                    extra_asset=f'<mesh name="farfield" file="{FARFIELD}" inertia="shell"/>\n'
                                f'    <mesh name="terrain_visual" file="{visual}" inertia="shell" maxhullvert="4"/>',
                    extra_world='<geom name="farfield" type="mesh" mesh="farfield" material="regolith" '
                                'contype="0" conaffinity="0" group="2"/>\n'
                                f'    {patch.visual_geom_xml()}\n'
                                '    <camera name="follow" pos="0 0 0"/>')
    model = mujoco.MjModel.from_xml_string(xml)
    patch.load_into(model)
    model.geom_group[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")] = 3
    return model


def look_at_quat(cam_pos, target, up):
    f = target - cam_pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([right, np.cross(right, f), -f]).reshape(-1))
    return q


def add_geom(scene, kind, size, pos, mat, rgba, emission=0.0):
    if scene.ngeom >= scene.maxgeom:
        return None
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).reshape(-1), np.asarray(rgba, np.float32))
    g.emission = emission
    scene.ngeom += 1
    return g


def add_goal(scene, patch, goal, rgba=(0.2, 0.9, 0.3, 0.9)):
    """A ring of small beads around the goal, with radius equal to the success tolerance."""
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        x, y = goal[0] + EPS * np.cos(a), goal[1] + EPS * np.sin(a)
        p = patch.surface_point(x, y) + 0.01 * patch.up
        add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], p, np.eye(3), rgba, 0.8)


# --- Map inset -----------------------------------------------------------------------------
def hillshade(patch, size):
    H = patch.heights
    gy, gx = np.gradient(H, patch.cell)
    el, az = np.radians(SUN_ELEVATION + 15), np.radians(SUN_AZIMUTH)
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    n = np.stack([-gx, -gy, np.ones_like(H)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    shade = np.clip(n @ light, 0, 1)
    img = (40 + 200 * shade).astype(np.uint8)[::-1]          # row 0 = top = +y
    return Image.fromarray(img).convert("RGB").resize((size, size), Image.BILINEAR)


class MapInset:
    SCALE_M = 2.0                   # length of the scale bar

    def __init__(self, patch, size=360):
        self.patch, self.size = patch, size
        self.base = hillshade(patch, size)

    def px(self, xy):
        hs = self.patch.half_size
        xy = np.atleast_2d(xy)
        return np.column_stack([(xy[:, 0] + hs) / (2 * hs) * self.size,
                                (hs - xy[:, 1]) / (2 * hs) * self.size])

    @property
    def scale_px(self):
        return round(self.SCALE_M / (2 * self.patch.half_size) * self.size)

    def draw(self, path_xy, color, start=None, goal=None):
        img = self.base.copy()
        d = ImageDraw.Draw(img)
        if goal is not None:
            gx, gy = self.px(goal)[0]
            r = EPS / (2 * self.patch.half_size) * self.size
            d.ellipse([gx - r - 2, gy - r - 2, gx + r + 2, gy + r + 2], outline=hud.GOAL, width=3)
        if start is not None:
            sx, sy = self.px(start)[0]
            d.rectangle([sx - 4, sy - 4, sx + 4, sy + 4], outline="white", width=2)
        pts = [tuple(p) for p in self.px(path_xy)]
        if len(pts) > 1:
            d.line(pts, fill=color, width=3)
        x, y = pts[-1]
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=color, outline="black")
        return img


# --- Timing --------------------------------------------------------------------------------
def motion_need(t, r, q):
    step = np.linalg.norm(np.diff(r, axis=0), axis=1)
    turn = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1)))
    return np.maximum.reduce([step / MOVE_PER_FRAME, turn / TURN_PER_FRAME, np.diff(t) / MAX_SIM_PER_FRAME])


def frame_times(runs, max_frames):
    """Shared clock for one or more runs: frames are spaced by the busiest run."""
    T = max(t[-1] for t, _, _ in runs)
    grid = np.linspace(0, T, 20000)
    need = np.zeros(len(grid) - 1)
    for t, r, q in runs:
        idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
        need = np.maximum(need, motion_need(grid, r[idx], q[idx]))
    s = np.concatenate([[0.0], np.cumsum(need)])
    n = int(min(max_frames, max(s[-1], 10)))
    return np.interp(np.linspace(0, s[-1], n), s, grid)


def sample(t, x, times):
    """Linear interpolation of positions; nearest-previous for everything else."""
    if x.ndim == 2 and x.shape[1] == 3:
        return np.column_stack([np.interp(times, t, x[:, k]) for k in range(3)])
    idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)
    return x[idx]


def slerp_q(t, q, times):
    idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
    a = np.clip((times - t[idx]) / np.maximum(t[idx + 1] - t[idx], 1e-9), 0, 1)
    out = np.zeros((len(times), 4))
    for k, (i, s) in enumerate(zip(idx, a)):
        q0, q1 = q[i], q[i + 1]
        if q0 @ q1 < 0:
            q1 = -q1
        qq = (1 - s) * q0 + s * q1
        out[k] = qq / np.linalg.norm(qq)
    return out


# --- One view ------------------------------------------------------------------------------
class View:
    """Chase camera + HUD for one run, rendering frames at the given times."""

    def __init__(self, model, patch, saved, prefix, times, w, h, color, title, goal=None):
        self.model, self.patch = model, patch
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=h, width=w, max_geom=20000)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[1] = 0                     # big marker
        self.opt.geomgroup[2] = 1                     # far field
        self.cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "follow")
        self.w, self.h, self.color, self.title, self.goal = w, h, color, title, goal
        t = saved[f"{prefix}_t"]
        self.times = times
        self.r = sample(t, saved[f"{prefix}_r"], times)
        self.q = slerp_q(t, saved[f"{prefix}_q"], times)
        self.ws = sample(t, saved[f"{prefix}_ws"], times)
        self.contact = saved[f"{prefix}_contact"]
        self.t_raw = t
        self.td = saved[f"{prefix}_td"]
        self.hop_start = saved[f"{prefix}_hop_start"]
        self.end = t[-1]
        self.local = np.array([patch.to_local(p) for p in self.r])
        travel = self.local[-1, :2] - self.local[0, :2]
        if goal is not None:
            travel = np.asarray(goal) - self.local[0, :2]
        self.back = -patch.frame @ np.array([*travel / np.linalg.norm(travel), 0.0])
        # smoothed camera target for every frame (so preview stills match the video)
        self.cam_targets = np.empty_like(self.r)
        c = self.r[0].copy()
        for k, p in enumerate(self.r):
            c = c + CAM_SMOOTHING * (p - c)
            self.cam_targets[k] = c
        self.map = MapInset(patch, size=min(360, w // 3))
        self.wheels_used = np.abs(saved[f"{prefix}_ws"]).max() > 1.0
        self.final_state = "At Rest"

    def render(self, i):
        m, d, patch = self.model, self.data, self.patch
        d.qpos[0:3], d.qpos[3:7] = self.r[i], self.q[i]
        mujoco.mj_forward(m, d)
        up = patch.up
        cam_pos, aim = self.camera(i)
        m.cam_pos[self.cam] = cam_pos
        m.cam_quat[self.cam] = look_at_quat(cam_pos, aim, up)
        mujoco.mj_forward(m, d)

        self.renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        if self.goal is not None:
            add_goal(self.renderer.scene, patch, self.goal)
        img = Image.fromarray(self.renderer.render())
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        self.renderer.disable_depth_rendering()
        self.draw_trail(img, depth, self.r[: i + 1], cam_pos, m.cam_quat[self.cam], m.cam_fovy[self.cam])
        self.draw_hud(img, i)
        return img

    def camera(self, i):
        patch, up = self.patch, self.patch.up
        target = self.cam_targets[i]
        cam_pos = target + CAM_BACK * self.back + CAM_UP * up
        # rover down in a gap: rise and look down into it instead of facing the wall
        tx, ty, tz = patch.to_local(target)
        ring = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rim = max(patch.height(tx + 1.2 * np.cos(a), ty + 1.2 * np.sin(a)) for a in ring)
        floor_z = patch.height(tx, ty)                      # terrain under the rover
        deep = np.clip((rim - floor_z - 0.4) / 0.6, 0, 1)
        if deep > 0:
            above = target + (max(rim - tz, 0) + 1.0) * up + 0.35 * self.back
            cam_pos = (1 - deep) * cam_pos + deep * above
        # keep the camera above the terrain
        x, y, z = patch.to_local(cam_pos)
        floor = patch.height(x, y) + 0.25
        if z < floor:
            cam_pos = cam_pos + (floor - z) * up
        return cam_pos, target + AIM_ABOVE * up

    def draw_trail(self, img, depth, points, cam_pos, cam_quat, fovy, width=0.004, max_seg=0.02):
        """Project the 3D trail through the camera; keep pieces not hidden by the terrain."""
        if len(points) < 2:
            return
        # resample so no piece is longer than max_seg
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < 1e-4:
            return
        ss = np.linspace(0, s[-1], max(2, int(s[-1] / max_seg) + 1))
        pts = np.column_stack([np.interp(ss, s, points[:, k]) for k in range(3)])
        R = quat2mat(cam_quat)                                   # camera axes (looks along -z)
        c = (pts - cam_pos) @ R
        zc = -c[:, 2]
        f = 0.5 * self.h / np.tan(np.radians(fovy) / 2)
        u = 0.5 * self.w + f * c[:, 0] / np.maximum(zc, 1e-6)
        v = 0.5 * self.h - f * c[:, 1] / np.maximum(zc, 1e-6)
        ui = np.clip(u.astype(int), 0, self.w - 1)
        vi = np.clip(v.astype(int), 0, self.h - 1)
        onscreen = (zc > 0.02) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        visible = onscreen & (zc <= depth[vi, ui] + 0.01)
        col = tuple(int(255 * x) for x in self.color)
        draw = ImageDraw.Draw(img)
        for k in range(len(pts) - 1):
            if visible[k] and visible[k + 1]:
                wpx = int(np.clip(round(f * width / zc[k]), 2, 6))
                draw.line([(u[k], v[k]), (u[k + 1], v[k + 1])], fill=col, width=wpx)

    def draw_hud(self, img, i):
        t = self.times[i]
        speedup = (self.times[min(i + 1, len(self.times) - 1)] - self.times[max(i - 1, 0)]) / 2 * FPS
        n_td = int(np.sum(self.td[:, 0] <= t)) if len(self.td) else 0
        hop = int(np.sum(self.hop_start <= t))
        k = np.clip(np.searchsorted(self.t_raw, t, side="right") - 1, 0, len(self.t_raw) - 1)
        recent = self.contact[max(0, k - 4): k + 1].any()
        R = quat2mat(self.q[i])
        err = face_down_error(R, self.patch.up)
        if i == len(self.times) - 1 or t >= self.end - 1e-6:
            state = self.final_state
        elif recent:
            state = "On the Ground" if t < (self.hop_start[hop - 1] + 1.0) else "Impact / Tumbling"
        else:
            state = "In Flight"
        col = tuple(int(255 * c) for c in self.color)
        if self.wheels_used:
            wheels = [f"{v:+.0f}".replace("-", "\u2212") for v in self.ws[i] * 60 / (2 * np.pi)]
            wheel_row = ("Wheels (rpm)", wheels)
        else:
            wheel_row = ("Wheels (rpm)", "Off", hud.DIM)
        rows = [("Elapsed Time", f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"),
                ("Playback Speed", f"{max(speedup, 1):.0f}\u00d7"),
                ("State", state),
                ("Hop", f"{max(hop, 1)}"),
                ("Touchdowns", f"{n_td}"),
                ("Tilt From Face-Down", f"{err:.1f}\u00b0"),
                wheel_row]
        if self.goal is not None:
            rows.append(("Distance to Goal", f"{np.hypot(*(self.local[i, :2] - self.goal)):.2f} m", hud.GOAL))
        hud.telemetry_panel(img, MARGIN, MARGIN, PANEL_WIDTH, self.title, rows, key_color=col)
        side = 2 * self.patch.half_size
        hud.map_panel(img, self.map.draw(self.local[: i + 1, :2], col, start=self.local[0, :2], goal=self.goal),
                      self.w - MARGIN, self.h - MARGIN, "Terrain Map", f"{side:.0f} \u00d7 {side:.0f} m",
                      self.map.scale_px, f"{self.map.SCALE_M:.0f} m", col, goal=self.goal is not None)


# --- Videos --------------------------------------------------------------------------------
def write_video(path, frames_fn, n, preview):
    picks = [0, n // 5, n // 2, 4 * n // 5, n - 1] if preview else range(n)
    writer = None if preview else imageio.get_writer(path, fps=FPS, quality=8, macro_block_size=8)
    for i in picks:
        img = np.asarray(frames_fn(i))
        if preview:
            imageio.imwrite(path.replace(".mp4", f"_preview_{i}.png"), img)
            continue
        for _ in range(int(HOLD_SECONDS * FPS) if i == n - 1 else 1):
            writer.append_data(img)
        if i % 150 == 0:
            print(f"  {os.path.basename(path)}: frame {i}/{n}")
    if writer:
        writer.close()
    print(f"wrote {path}" + (" previews" if preview else ""))


def render_compare(preview=False):
    from terrain import TerrainPatch
    saved = np.load(RUNS)
    patch = TerrainPatch.load(os.path.join(OUT, "patch.npz"))
    w, h, gap = 960, 1080, 8        # total width divisible by 8, so the encoder never rescales the text
    model = build_model(patch, w, h)
    times = frame_times([(saved[f"cmp{k}_t"], saved[f"cmp{k}_r"], saved[f"cmp{k}_q"]) for k in (0, 1)], 60 * FPS)
    views = [View(model, patch, saved, "cmp0", times, w, h, (0.95, 0.45, 0.2), "No Reaction Wheels"),
             View(model, patch, saved, "cmp1", times, w, h, (0.3, 0.7, 1.0), "Reaction Wheels On")]

    def frame(i):
        out = Image.new("RGB", (2 * w + gap, h))
        out.paste(views[0].render(i), (0, 0))
        out.paste(views[1].render(i), (w + gap, 0))
        rows = [("Speed", f"{COMPARE_HOP.speed * 100:.1f} cm/s"),
                ("Elevation", f"{COMPARE_HOP.elevation:.0f}\u00b0"),
                ("Spin Disturbance", f"{np.degrees(np.linalg.norm(LAUNCH_SPIN)):.1f}\u00b0/s")]
        hud.telemetry_panel(out, MARGIN, h - MARGIN - hud.panel_height(len(rows)), PANEL_WIDTH,
                            "Launch, Both Runs", rows)
        return out
    write_video(os.path.join(OUT, "p2_compare_wheels.mp4"), frame, len(times), preview)


def render_episode(preview=False):
    from terrain import TerrainPatch
    saved = np.load(RUNS)
    patch = TerrainPatch.load(os.path.join(OUT, "patch.npz"))
    w, h = 1920, 1080
    model = build_model(patch, w, h)
    times = frame_times([(saved["ep_t"], saved["ep_r"], saved["ep_q"])], 75 * FPS)
    view = View(model, patch, saved, "ep", times, w, h, (0.3, 0.7, 1.0),
                "Baseline: Aim, Hop, Re-Aim", goal=saved["goal"])
    write_video(os.path.join(OUT, "p2_episode.mp4"), view.render, len(times), preview)


def render_terrain_figure():
    """Two stills from the same viewpoint: the shape model alone (no sub-meter roughness;
    Project 1 collided with the even smoother convex hull of a 3000-face version) and the
    new patch."""
    from terrain import TerrainPatch
    patch = TerrainPatch.load(os.path.join(OUT, "patch.npz"))
    w, h = 1280, 720
    sim = PatchHopSimulator(patch)
    sim.place(*START)
    sim.settle()
    target = sim.data.qpos[0:3].copy()
    cam_pos = target - 1.6 * patch.frame[:, 0] + 0.7 * patch.up + 0.3 * patch.frame[:, 1]
    tiles = []
    for name, heights in (("Shape Model Only (As Smooth as Project 1, or Smoother)", patch.base),
                          ("Project 2: 5 cm Heightfield With Boulders and Regolith", None)):
        model = build_model(patch, w, h, heights)
        data = mujoco.MjData(model)
        data.qpos[:7] = sim.data.qpos[:7]
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "follow")
        model.cam_pos[cam] = cam_pos
        model.cam_quat[cam] = look_at_quat(cam_pos, target + 0.3 * patch.frame[:, 0], patch.up)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=h, width=w, max_geom=20000)
        opt = mujoco.MjvOption()
        opt.geomgroup[1] = 0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img = Image.fromarray(renderer.render())
        renderer.close()
        hud.caption(img, MARGIN, MARGIN, name)
        tiles.append(img)
    out = Image.new("RGB", (w, 2 * h + 6), (255, 255, 255))
    out.paste(tiles[0], (0, 0))
    out.paste(tiles[1], (0, h + 6))
    path = os.path.join(OUT, "p2_terrain.png")
    out.save(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    preview = "--preview" in args
    if "sim" in args or "all" in args or not os.path.exists(RUNS):
        simulate()
    if "terrain" in args or "all" in args:
        render_terrain_figure()
    if "compare" in args or "all" in args:
        render_compare(preview)
    if "episode" in args or "all" in args:
        render_episode(preview)
