"""
Render Experiment 2 as a 2x2 time-lapse video: the same hop under
{sphere, Bennu} x {non-rotating, rotating}, replayed from exp2_trajectories.npz.

    python step8_gravity_rotation.py     (once, to save the trajectories)
    python render_exp2.py                writes exp2_hops.mp4 and exp2_frame.png

The view is the asteroid-fixed frame (the frame the simulation runs in), so the asteroid
stands still and rotation shows up as curved, longer paths. The 10 cm rover is invisible
at this scale, so each panel draws an oversized marker and a trail.
"""
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

SIM_SECONDS_PER_FRAME = 10.0    # 10 s per frame at 30 fps = 300x real time
FPS = 30
HOLD_SECONDS = 2.0              # keep the last frame on screen a little longer
TILE_W, TILE_H = 960, 540       # each panel; the video is 2x2 tiles = 1920x1080
MARKER_RADIUS = 2.0             # m (the real rover is 0.1 m)
TRAIL_WIDTH = 0.4               # m
TRAIL_LIFT = 1.0                # m, draw the trail this far above the rover so it isn't buried
COLORS = [(0.12, 0.47, 0.71), (1.0, 0.50, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)]  # as Fig. 2

saved = np.load("exp2_trajectories.npz")
names = list(saved["names"])
site, R_sphere = saved["site"], float(saved["R_sphere"])

# Same scenes as step8_gravity_rotation.py: the sphere scene is bennu.xml with the
# collision mesh swapped for a sphere through the launch site.
bennu_xml = open("bennu.xml").read()
sphere_xml = bennu_xml.replace(
    '<geom name="asteroid" type="mesh" mesh="bennu" material="regolith" group="3"/>',
    f'<geom name="asteroid" type="sphere" size="{R_sphere}" material="regolith"/>')
assert sphere_xml != bennu_xml


class Panel:
    """One condition: its own model, renderer, and resampled trajectory."""

    def __init__(self, k, name, frame_times):
        is_sphere = name.startswith("sphere")
        self.model = mujoco.MjModel.from_xml_string(sphere_xml if is_sphere else bennu_xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=TILE_H, width=TILE_W)
        self.name, self.color = name, COLORS[k]

        marker = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rover_marker")
        self.model.geom_size[marker, 0] = MARKER_RADIUS
        self.model.geom_rgba[marker] = [*self.color, 1.0]

        # Which geom groups to draw. Sphere scenes hide Bennu's visual meshes (groups 2, 4)
        # and show the sphere itself (group 0).
        self.option = mujoco.MjvOption()
        if is_sphere:
            self.option.geomgroup[2] = 0
            self.option.geomgroup[4] = 0

        # State at each frame time: the last logged state at or before that time
        # (after the hop ends, the final state is held).
        t = saved[f"{k}_t"]
        idx = np.clip(np.searchsorted(t, frame_times, side="right") - 1, 0, len(t) - 1)
        self.r, self.q = saved[f"{k}_r"][idx], saved[f"{k}_q"][idx]
        self.end_time = t[-1]
        self.touchdowns = saved[f"{k}_touchdown_times"]
        up = self.r / np.linalg.norm(self.r, axis=1, keepdims=True)
        self.trail = self.r + TRAIL_LIFT * up

    def render(self, i, camera, frame_time):
        self.data.qpos[0:3], self.data.qpos[3:7] = self.r[i], self.q[i]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.option)
        self._add_trail(i)
        image = Image.fromarray(self.renderer.render())
        self._add_labels(image, frame_time)
        return np.asarray(image)

    def _add_trail(self, i):
        """Append capsules joining consecutive trail points to the scene being drawn."""
        scene = self.renderer.scene
        for a, b in zip(self.trail[:i], self.trail[1:i + 1]):
            if scene.ngeom >= scene.maxgeom or np.allclose(a, b):
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                np.zeros(3), np.zeros(9), np.array([*self.color, 1.0], np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, TRAIL_WIDTH, a, b)
            scene.ngeom += 1

    def _add_labels(self, image, frame_time):
        draw = ImageDraw.Draw(image)
        draw.text((20, 15), self.name, fill=tuple(int(255 * c) for c in self.color), font=FONT_BIG)
        n_bounces = int(np.sum(self.touchdowns <= frame_time))
        status = "settled" if frame_time >= self.end_time else ("in flight" if n_bounces == 0 else "bouncing / sliding")
        draw.text((20, 60), f"touchdowns: {n_bounces}   {status}", fill="white", font=FONT_SMALL)


def camera_for(points):
    """Free camera looking down at all trajectories from above the launch site, tilted
    toward local east so the view is not perfectly flat."""
    up = site / np.linalg.norm(site)
    east = np.cross([0, 0, 1.0], up)
    east /= np.linalg.norm(east)
    to_camera = np.cos(np.radians(35)) * up + np.sin(np.radians(35)) * east
    forward = -to_camera
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    lo, hi = points.min(axis=0), points.max(axis=0)
    cam.lookat[:] = 0.5 * (lo + hi)
    cam.distance = 1.2 * np.linalg.norm(hi - lo) + 30
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    cam.elevation = np.degrees(np.arcsin(forward[2]))
    return cam


FONT_BIG = ImageFont.load_default(size=30)
FONT_SMALL = ImageFont.load_default(size=22)

duration = max(saved[f"{k}_t"][-1] for k in range(len(names)))
frame_times = np.arange(0.0, duration + SIM_SECONDS_PER_FRAME, SIM_SECONDS_PER_FRAME)
panels = [Panel(k, name, frame_times) for k, name in enumerate(names)]
camera = camera_for(np.concatenate([p.r for p in panels]))

n_hold = int(HOLD_SECONDS * FPS)
print(f"{len(frame_times)} frames ({len(frame_times) / FPS:.0f} s of video) covering {duration / 3600:.2f} h")
with imageio.get_writer("exp2_hops.mp4", fps=FPS, quality=8, macro_block_size=8) as video:
    for i, ft in enumerate(frame_times):
        tiles = [p.render(i, camera, ft) for p in panels]
        frame = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
        clock = Image.fromarray(frame)
        ImageDraw.Draw(clock).text((TILE_W, 2 * TILE_H - 30),       # bottom center
                                   f"t = {int(ft // 3600)} h {int(ft % 3600 // 60):02d} min  "
                                   f"({SIM_SECONDS_PER_FRAME * FPS:.0f}x)",
                                   fill="white", font=FONT_BIG, anchor="mm")
        frame = np.asarray(clock)
        for _ in range(n_hold if i == len(frame_times) - 1 else 1):
            video.append_data(frame)
        if i == len(frame_times) - 1:
            imageio.imwrite("exp2_frame.png", frame)
        if i % 100 == 0:
            print(f"  frame {i}/{len(frame_times)}")
print("wrote exp2_hops.mp4 and exp2_frame.png")
