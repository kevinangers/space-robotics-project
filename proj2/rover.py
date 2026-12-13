"""
Project 2, simulation update 2: short hops on the rough patch, with reaction wheels.

Rover: the Project 1 cube (10 cm, 1 kg total) with three orthogonal flywheels at its
center, each a body on a hinge driven by a torque motor. Torques between wheel and chassis
are internal, so total angular momentum is conserved in flight (MuJoCo handles the
coupling, gyroscopic terms included).

Hops: Project 1 launched at 2 cm/s, which on Bennu (g ~ 5e-5 m/s^2) carries the rover
~10 m per flight and then 40-200 m of bouncing on the smooth hull. Here launch speeds are
capped at MAX_HOP_SPEED (0.7 cm/s): a 45 deg hop at 0.5 cm/s flies ~0.35 m and peaks ~8 cm
above the ground (g ~ 7.4e-5 m/s^2 at the demo site).

Action (one per semi-MDP step, see HopAction):
    speed, azimuth, elevation       launch velocity in the patch frame
    tilt, yaw                       commanded touchdown attitude: a face-down cube
                                    rotated by `tilt` about the patch x axis and by `yaw`
                                    about the terrain normal
    use_wheels                      False = no attitude control (ablation (b))
During flight a PD controller on the wheels tracks the touchdown attitude; it is switched
off while touching the ground (on the ground, in milli-g, any wheel torque tips the rover).

Simulation reuses Project 1's polyhedron gravity, rotating-frame forces and calibrated
contact (hop.set_contact). The coarse asteroid mesh is collision-disabled; the rover only
touches the heightfield, and an episode ends if it leaves the patch.

    python proj2/rover.py        runs one hop with and without wheels and prints the result
"""
import os
import sys
from dataclasses import dataclass, field
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from gravity import Polyhedron                                   # noqa: E402
from rotating import BENNU_OMEGA, fictitious_accel               # noqa: E402
from hop import set_contact                                      # noqa: E402
from terrain import TerrainPatch, mat2quat                       # noqa: E402

BENNU_MASS = 7.329e10
GRAVITY_MESH = os.path.join(ROOT, "assets", "bennu_3000.stl")

MAX_HOP_SPEED = 0.007    # m/s
HALF = 0.05              # m, half side of the cube
# Mass properties. Chassis + 3 wheels = 1 kg; chassis inertia leaves ~1.67e-3 total.
CHASSIS_MASS, CHASSIS_I = 0.85, 1.6e-3
WHEEL_MASS = 0.05                      # kg (4 cm disc)
WHEEL_I_SPIN, WHEEL_I_TRANS = 1.0e-5, 5.0e-6   # kg m^2
WHEEL_TORQUE = 2.0e-3                  # N m, motor limit
WHEEL_MAX_SPEED = 1000.0               # rad/s (~10k rpm), controller backs off near it
# Attitude controller: PD with ~0.3 rad/s bandwidth, critically damped-ish.
ATT_OMEGA, ATT_ZETA = 0.3, 0.9

DT_FLIGHT = 0.1          # s, largest step, used when the rover is well clear of the ground
DT_CONTACT = 0.005       # s, near / in contact (contact natural frequency 20 rad/s, as Project 1)
GAP_FINE = 0.02          # m, below this gap to the terrain only DT_CONTACT steps are taken
NSUB = 20                # DT_CONTACT steps per Python iteration near the ground (forces held
                         # for 0.1 s; an impact lasts ~0.16 s, so none is missed)
MAX_PHASE_STEP = 0.1     # rad, largest nutation phase advance per step
BOUNCE_RISE = 0.03       # m, the rover must rise this far after leaving the ground to count a bounce
SETTLE_TIME = 20.0       # s  \ settled = in contact, and over the last SETTLE_TIME seconds it
SETTLE_DIST = 0.003      # m   | moved less than SETTLE_DIST and turned less than SETTLE_ROT.
SETTLE_ROT = 1.0         # deg/ (Not an instantaneous speed test: the soft contact keeps the
                         #      rover micro-bouncing at ~0.1 mm/s for tens of minutes in
                         #      milli-g, an artifact real regolith would damp out.)
GRAVITY_REUSE = 0.1      # m
EDGE_MARGIN = 0.3        # m, leaving the patch = within this of its edge
LOG_EVERY = 0.25         # s, trajectory log spacing in flight
LOG_EVERY_NEAR = 0.05    # s, near the ground

# Points on the cube surface (body frame) used to measure the gap to the terrain:
# 8 corners, 12 edge midpoints, 6 face centers.
_g = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
GAP_POINTS = HALF * _g[np.abs(_g).max(axis=1) == 1].astype(float)


@dataclass
class ActuationNoise:
    """1-sigma actuation and sensing errors. Errors scale with the command, so a gentle
    0.5 mm/s 'shuffle' hop is as precise, relatively, as a full hop (an assumption)."""
    speed_rel: float = 0.05        # launch speed scale error
    angle_deg: float = 2.0         # launch azimuth and elevation errors
    spin: float = 0.02             # rad/s per axis, launch spin from the hop mechanism
    torque_rel: float = 0.1        # wheel torque scale error (per hop)
    attitude_deg: float = 1.0      # attitude knowledge error used by the controller (per hop)

    @staticmethod
    def none():
        return ActuationNoise(0, 0, 0, 0, 0)


def cube_rotations():
    """The 24 rotation matrices that map the cube onto itself."""
    mats = []
    for perm in ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]):
        for signs in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            M = np.zeros((3, 3))
            M[np.arange(3), perm] = signs
            if np.linalg.det(M) > 0:
                mats.append(M)
    return np.array(mats)


CUBE_ROTATIONS = cube_rotations()


def rotvec(R):
    """Rotation vector (axis * angle) of rotation matrix R."""
    q = mat2quat(R)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, q[0]) * q[1:] / s


def quat2mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def face_down_error(R, up):
    """Angle [deg] between the cube's most-downward face normal and -up (0 = flat on a face)."""
    return np.degrees(np.arccos(np.clip(np.max(np.abs(R.T @ up)), -1, 1)))


def rover_xml():
    """Rover body with three flywheels (to put inside <worldbody>) and its actuators."""
    wheels, motors = [], []
    for k, axis in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        # disc inertia: WHEEL_I_SPIN about its own axis, WHEEL_I_TRANS about the other two
        diag = [WHEEL_I_TRANS] * 3
        diag[k] = WHEEL_I_SPIN
        wheels.append(f'''
      <body name="wheel{k}">
        <joint name="wheel{k}" type="hinge" axis="{axis}" damping="0" armature="0"/>
        <inertial pos="0 0 0" mass="{WHEEL_MASS}" diaginertia="{diag[0]} {diag[1]} {diag[2]}"/>
        <geom type="cylinder" size="0.02 0.004" zaxis="{axis}" contype="0" conaffinity="0"
              group="3" rgba="0.6 0.6 0.65 1"/>
      </body>''')
        motors.append(f'<motor name="wheel{k}" joint="wheel{k}" ctrlrange="{-WHEEL_TORQUE} {WHEEL_TORQUE}"/>')
    body = f'''
    <body name="rover" pos="0 0 0">
      <freejoint name="rover_free"/>
      <inertial pos="0 0 0" mass="{CHASSIS_MASS}" diaginertia="{CHASSIS_I} {CHASSIS_I} {CHASSIS_I}"/>
      <geom name="rover_box" type="box" size="{HALF} {HALF} {HALF}" material="rover"/>
      <!-- face markers so attitude is visible: dark "top" (+z) and a stripe on +x -->
      <geom type="box" size="0.035 0.035 0.001" pos="0 0 {HALF + 0.0005}" contype="0" conaffinity="0" rgba="0.15 0.15 0.2 1"/>
      <geom type="box" size="0.001 0.035 0.012" pos="{HALF + 0.0005} 0 0" contype="0" conaffinity="0" rgba="0.1 0.5 0.9 1"/>
      <geom name="rover_marker" type="sphere" size="0.5" group="1" contype="0" conaffinity="0" rgba="1 0.45 0 0.9"/>
      {"".join(wheels)}
    </body>'''
    return body, "\n    ".join(motors)


def scene_xml(patch, offwidth=1280, offheight=720, extra_asset="", extra_world="",
              sun_dir=(-1, 0.6, -0.5), coarse_mesh=True):
    """Bennu (visual + collision-disabled coarse mesh) + heightfield patch + wheeled rover.
    coarse_mesh=False leaves out the 3000-face mesh (not needed for physics)."""
    hf_asset, hf_geom = patch.hfield_xml()
    body, motors = rover_xml()
    mesh = os.path.join(ROOT, "assets", "bennu_3000.stl")
    c = patch.origin
    mesh_asset = f'<mesh name="bennu" file="{mesh}" scale="1000 1000 1000" inertia="shell"/>' if coarse_mesh else ""
    mesh_geom = ('<geom name="asteroid" type="mesh" mesh="bennu" material="regolith" group="3" '
                 'contype="0" conaffinity="0"/>') if coarse_mesh else ""
    return f'''
<mujoco model="bennu_patch_hopper">
  <compiler angle="radian"/>
  <option timestep="{DT_CONTACT}" gravity="0 0 0" integrator="Euler">
    <!-- the heightfield moves when a new patch is swapped in; the midphase's per-body
         bounding-volume tree is built at compile time and would cull its contacts -->
    <flag midphase="disable"/>
  </option>
  <statistic extent="20" center="{c[0]} {c[1]} {c[2]}"/>
  <visual>
    <global offwidth="{offwidth}" offheight="{offheight}"/>
    <map znear="0.0005" zfar="100" shadowclip="1.5" shadowscale="0.6"/>
    <headlight ambient="0.03 0.03 0.03" diffuse="0.1 0.1 0.1" specular="0 0 0"/>
    <quality shadowsize="8192" offsamples="8"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0"
             mark="random" random="0.002" markrgb="1 1 1" width="1024" height="1024"/>
    <material name="regolith" rgba="0.40 0.38 0.36 1" specular="0.02" shininess="0.05"/>
    <material name="rover" rgba="0.85 0.55 0.1 1" specular="0.3"/>
    {mesh_asset}
    {hf_asset}
    {extra_asset}
  </asset>
  <worldbody>
    <light name="sun" directional="true" pos="{c[0]} {c[1]} {c[2]}" dir="{sun_dir[0]} {sun_dir[1]} {sun_dir[2]}"
           diffuse="1.4 1.4 1.4" specular="0 0 0" castshadow="true"/>
    {mesh_geom}
    {hf_geom}
    {extra_world}
    {body}
  </worldbody>
  <actuator>
    {motors}
  </actuator>
</mujoco>'''


@dataclass
class HopAction:
    speed: float                    # m/s, clipped to MAX_HOP_SPEED
    azimuth: float                  # deg, in the patch frame from +x toward +y
    elevation: float                # deg above the patch plane
    tilt: float = 0.0               # deg, touchdown attitude tilt (0 = face down)
    yaw: float = 0.0                # deg, touchdown yaw about the local normal
    use_wheels: bool = True
    rebound_aware: bool = False  # gate stabilization after first recontact
    touchdown_only: bool = False  # coast passively after first landing until next hop


@dataclass
class HopResult:
    outcome: str                    # settled | left_patch | timeout
    duration: float
    n_bounces: int
    touchdowns: list                # [(time, world position, face_down_error_deg)]
    final_position: np.ndarray
    final_quat: np.ndarray
    t: np.ndarray = field(repr=False)
    r: np.ndarray = field(repr=False)
    q: np.ndarray = field(repr=False)
    wheel_speed: np.ndarray = field(repr=False)
    contact: np.ndarray = field(repr=False)
    L_world: np.ndarray = field(repr=False)     # total angular momentum about the COM, world frame
    peak_risk: float = 0.0
    guidance: list = field(default_factory=list)  # (seconds, mode, gap, time since contact)
    first_contact: float = np.inf  # seconds after launch, excluding initial support


class PatchHopSimulator:
    def __init__(self, patch: TerrainPatch, gravity=None, omega=BENNU_OMEGA,
                 restitution=0.5, friction=0.5, noise=None, rng=None):
        self.model = mujoco.MjModel.from_xml_string(scene_xml(patch, coarse_mesh=False))
        self.data = mujoco.MjData(self.model)
        self.gravity = gravity or Polyhedron.from_stl(GRAVITY_MESH, scale=1000.0, mass=BENNU_MASS)
        self.omega = np.asarray(omega, float)
        self.rover = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rover")
        self.mass = self.model.body_subtreemass[self.rover]
        self.terrain_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        self.model.geom_sameframe[self.terrain_geom] = 0      # geom_quat changes in set_patch
        self.geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rover_box"), self.terrain_geom]
        self.wheel_dof = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wheel{k}")]
                          for k in range(3)]
        self.set_patch(patch)
        self.set_contact(restitution, friction)
        self.noise = noise or ActuationNoise.none()
        self.rng = rng or np.random.default_rng(0)
        self.launch_spin = None          # if set, overrides the random launch spin (demos)
        self._torque_scale, self._R_att_err = np.ones(3), np.eye(3)

    def set_patch(self, patch: TerrainPatch):
        """Swap in another terrain patch of the same grid size, without recompiling."""
        self.patch = patch
        patch.load_into(self.model)
        self.model.geom_pos[self.terrain_geom] = patch.origin + patch.zmin * patch.up
        self.model.geom_quat[self.terrain_geom] = mat2quat(patch.frame)
        hid = self.model.geom_dataid[self.terrain_geom]
        self.model.hfield_size[hid, 2] = patch.zrange
        # the collision bounding box is computed at compile time: update it too, or contacts
        # outside the old box (e.g. a deeper gap) are missed by the broad phase
        hs, _, top, base = self.model.hfield_size[hid]
        self.model.geom_aabb[self.terrain_geom] = [0, 0, (top - base) / 2, hs, hs, (top + base) / 2]
        self.model.geom_rbound[self.terrain_geom] = np.sqrt(2 * hs ** 2 + max(top, base) ** 2)

    def set_contact(self, restitution, friction):
        set_contact(self.model, self.geoms, restitution, friction)

    # --- state -------------------------------------------------------------------------
    def place(self, x, y, quat=None, yaw_deg=0.0):
        """Put the rover face down (or at `quat`) at patch (x, y), just above the highest
        terrain under its footprint. Call settle() after."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if quat is None:
            c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
            R = self.patch.frame @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            quat = mat2quat(R)
        g = np.linspace(-0.09, 0.09, 7)
        X, Y = np.meshgrid(x + g, y + g)
        top = self.patch.height(X, Y).max()
        d.qpos[0:3] = self.patch.to_world([x, y, top + 0.09])
        d.qpos[3:7] = quat
        mujoco.mj_forward(m, d)

    def settle(self, max_time=600.0):
        """Let the placed rover come to rest (no wheels). Returns the HopResult of the drop."""
        return self._run(None, max_time=max_time, count_bounces=False)

    def hop(self, action: HopAction, max_time=3600.0):
        """Launch from the current resting state and simulate until settled. Actuation errors
        (self.noise) are applied to the commanded action."""
        d, nz, rng = self.data, self.noise, self.rng
        speed = min(action.speed, MAX_HOP_SPEED) * max(0.0, 1 + nz.speed_rel * rng.normal())
        az = np.radians(action.azimuth + nz.angle_deg * rng.normal())
        el = np.radians(action.elevation + nz.angle_deg * rng.normal())
        v_local = speed * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        d.qvel[0:3] = self.patch.frame @ v_local         # relative to the rotating surface
        # Despin the wheels before launch. On landing the ground stops the chassis but the
        # wheels keep the momentum they absorbed in flight, so it would build up hop after
        # hop. A real rover despins them slowly while at rest, with a torque below the
        # ~4e-6 N m that would tip it; that slow phase is not simulated.
        d.qvel[self.wheel_dof] = 0.0
        # launch spin from the hop mechanism (body frame)
        d.qvel[3:6] = self.launch_spin if self.launch_spin is not None else nz.spin * rng.normal(size=3)
        # per-hop wheel torque scale and attitude-knowledge errors
        self._torque_scale = 1 + nz.torque_rel * rng.normal(size=3)
        self._R_att_err = quat2mat(_quat_from_rotvec(np.radians(nz.attitude_deg) * rng.normal(size=3)))
        target = self.touchdown_attitude(action) if action.use_wheels else None
        return self._run(target, max_time=max_time, count_bounces=True,
                         touchdown_only=action.touchdown_only, rebound_aware=action.rebound_aware)

    def touchdown_attitude(self, action):
        """Face-down cube, yawed about the patch normal, then tilted about the patch x."""
        cy, sy = np.cos(np.radians(action.yaw)), np.sin(np.radians(action.yaw))
        ct, st = np.cos(np.radians(action.tilt)), np.sin(np.radians(action.tilt))
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        return self.patch.frame @ Rx @ Rz

    # --- control -----------------------------------------------------------------------
    def wheel_torques(self, R_target):
        """PD attitude control through the wheels. Returns ctrl (motor torques on wheels).
        The controller sees the attitude through a small per-hop knowledge error."""
        d = self.data
        R = self._R_att_err @ quat2mat(d.qpos[3:7])
        cands = R_target @ CUBE_ROTATIONS                       # nearest equivalent target
        k = np.argmax(np.einsum("kij,ij->k", cands, R))          # max trace(R_c^T R)
        err = rotvec(cands[k] @ R.T)                             # world frame
        w_world = R @ d.qvel[3:6]
        I = 1.667e-3
        kp, kd = I * ATT_OMEGA**2, 2 * ATT_ZETA * ATT_OMEGA * I
        tau_body = R.T @ (kp * err - kd * w_world)              # torque wanted on the chassis
        ctrl = -tau_body                                          # reaction: wheel gets the opposite
        ws = d.qvel[self.wheel_dof]                              # back off near the speed limit
        ctrl = np.where(np.abs(ws) > WHEEL_MAX_SPEED, -0.5 * WHEEL_TORQUE * np.sign(ws), ctrl)
        return np.clip(ctrl, -WHEEL_TORQUE, WHEEL_TORQUE) * self._torque_scale

    def angular_momentum(self):
        """Total angular momentum (chassis + wheels) about the system COM, world frame."""
        mujoco.mj_subtreeVel(self.model, self.data)
        return self.data.subtree_angmom[self.rover].copy()

    def gap(self):
        """Smallest height of the cube's surface sample points above the terrain [m]
        (negative = penetrating)."""
        d, p = self.data, self.patch
        pts = d.qpos[0:3] + GAP_POINTS @ quat2mat(d.qpos[3:7]).T
        loc = (pts - p.origin) @ p.frame
        return float(np.min(loc[:, 2] - p.height(loc[:, 0], loc[:, 1])))

    # --- integration -------------------------------------------------------------------
    def _accel(self, r, v):
        if np.linalg.norm(r - self._g_at) > GRAVITY_REUSE:
            self._g_at, self._g = r.copy(), self.gravity.accel(r)
        return self._g + fictitious_accel(r, v, self.omega)

    def _rebound_clear(self, r, v, accel, gap, since_contact):
        """Estimate whether the current footprint will stay clear for another 15 s.
        Extrapolate the COM ballistically with constant patch-frame acceleration.
        Approximate changes in ground height along the projected ground track.
        """
        if since_contact < 2.0 or gap < 0.02:
            return False
        p = self.patch
        t = np.arange(0., 16., 3.)[:, None]
        x, y, z = (p.to_local(r) + t * (v @ p.frame) + 0.5*t*t * (accel @ p.frame)).T
        ground = p.height(x, y)
        return bool(np.all(gap + (z - z[0]) - (ground - ground[0]) > 0))

    def _run(self, R_target, max_time, count_bounces, touchdown_only=False, rebound_aware=False):
        """Step until settled. Far from the ground: one step per iteration, as long as the
        gap allows (up to DT_FLIGHT). Within GAP_FINE of the ground: NSUB contact steps per
        iteration with gravity and wheel torques held, which cuts the Python overhead."""
        m, d = self.model, self.data
        self._g_at = np.full(3, np.inf)
        t0 = d.time
        touchdowns, log, window = [], [], []
        in_air_since, liftoff_clear, peak = None, None, -np.inf
        last_contact = d.time if d.ncon > 0 else -np.inf
        next_log = next_check = d.time
        outcome = "timeout"
        guidance = []
        first_contact = np.inf
        peak_risk = 0.0
        while d.time - t0 < max_time - 1e-9:
            r, v, w = d.qpos[0:3], d.qvel[0:3], d.qvel[3:6]
            gap = self.gap()
            touching = d.ncon > 0 or gap < 0.002
            if d.time >= next_log:
                log.append((d.time - t0, r.copy(), d.qpos[3:7].copy(), d.qvel[self.wheel_dof].copy(),
                            touching, self.angular_momentum()))
                next_log = d.time + (LOG_EVERY_NEAR if gap < GAP_FINE * 3 else LOG_EVERY)

            accel = self._accel(r, v)
            since = d.time - last_contact
            enabled = R_target is not None and since > 1.0
            if enabled and rebound_aware and np.isfinite(first_contact):
                enabled = self._rebound_clear(r, v, accel, gap, since)
            if rebound_aware and count_bounces:
                mode = "passive"
                if enabled:
                    mode = "rebound" if np.isfinite(first_contact) else "launch"
                if not guidance or guidance[-1][1] != mode:
                    guidance.append((d.time - t0, mode, gap, since))
            d.ctrl[:] = self.wheel_torques(R_target) if enabled else 0.0
            d.xfrc_applied[self.rover, :3] = self.mass * accel

            # step size: spinning wheels make the chassis nutate at ~|h_wheels| / I
            nutation = WHEEL_I_SPIN * np.linalg.norm(d.qvel[self.wheel_dof]) / CHASSIS_I
            dt_max = min(DT_FLIGHT, MAX_PHASE_STEP / nutation) if nutation > 0 else DT_FLIGHT
            if gap > GAP_FINE and not touching:
                approach = np.linalg.norm(v) + np.linalg.norm(w) * 0.09 + 1e-5
                m.opt.timestep = float(np.clip(0.5 * (gap - GAP_FINE) / approach, DT_CONTACT, dt_max))
                steps = 1
            else:
                m.opt.timestep = min(DT_CONTACT, dt_max)
                steps = NSUB if dt_max >= DT_CONTACT else 1
            # Shorten only the final batch to respect the remaining mission time.
            remaining = max_time - (d.time - t0)
            if steps * m.opt.timestep > remaining:
                steps = min(steps, int(np.ceil(remaining / m.opt.timestep)))
                m.opt.timestep = remaining / steps
            mujoco.mj_step(m, d, nstep=steps)

            r = d.qpos[0:3]
            touching = d.ncon > 0
            clear = self.patch.clearance(r)
            if touching:
                # Latch on first physical recontact, including impacts too
                # small to register as a bounce. Wheel momentum is preserved.
                if in_air_since is not None and not np.isfinite(first_contact):
                    first_contact = d.time - t0
                    if touchdown_only:
                        R_target = None
                        d.ctrl[:] = 0.0
                if in_air_since is not None and peak - liftoff_clear > BOUNCE_RISE and count_bounces:
                    touchdowns.append((d.time - t0, r.copy(),
                                       face_down_error(quat2mat(d.qpos[3:7]), self.patch.up)))
                in_air_since, peak = None, -np.inf
                last_contact = d.time
                peak_risk = max(peak_risk, self.patch.risk_at_contacts(d.contact.pos))
            else:
                if in_air_since is None:
                    in_air_since, liftoff_clear = d.time, clear
                peak = max(peak, clear)

            # settled: in contact, and barely moved or turned over the last SETTLE_TIME s
            if d.time >= next_check:
                next_check = d.time + 1.0
                window.append((d.time, r.copy(), quat2mat(d.qpos[3:7])))
                while window and window[0][0] < d.time - SETTLE_TIME - 1e-9:
                    window.pop(0)
                if d.time - last_contact < 1.0 and window[-1][0] - window[0][0] >= SETTLE_TIME - 1.0:
                    R_now = window[-1][2]
                    moved = max(np.linalg.norm(p - r) for _, p, _ in window)
                    turned = max(np.degrees(np.linalg.norm(rotvec(R_now @ Rk.T))) for _, _, Rk in window)
                    if moved < SETTLE_DIST and turned < SETTLE_ROT:
                        outcome = "settled"
                        break
            if not self.patch.inside(r, EDGE_MARGIN):
                outcome = "left_patch"
                break
        d.ctrl[:] = 0.0
        log.append((d.time - t0, d.qpos[0:3].copy(), d.qpos[3:7].copy(), d.qvel[self.wheel_dof].copy(),
                    d.ncon > 0, self.angular_momentum()))
        t, r, q, ws, c, L = (np.array(x) for x in zip(*log))
        return HopResult(outcome, d.time - t0, len(touchdowns), touchdowns, d.qpos[0:3].copy(),
                         d.qpos[3:7].copy(), t, r, q, ws, c, L, peak_risk, guidance=guidance, first_contact=first_contact)


def _quat_from_rotvec(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * v / a])


def demo_site(seed=0):
    """The site used in the Project 2 demos: 10 N, 160 E. The full shape model is gentle
    there (facets within 11 m tilt at most 9 deg from local gravity), so the rover can rest.
    At the Project 1 site (30 N, 0 E) facets reach 36 deg, steeper than the friction angle
    for mu = 0.5, and the rover slides downhill (see the selection in find_sites.py)."""
    return TerrainPatch.generate(10.0, 160.0, seed=seed)


if __name__ == "__main__":
    import time
    patch = demo_site()
    sim = PatchHopSimulator(patch)
    g = sim.gravity.accel(patch.origin)
    print(f"site {patch.origin.round(1)}, |g| = {np.linalg.norm(g):.2e} m/s^2, "
          f"slope vs gravity {np.degrees(np.arccos(-g @ patch.up / np.linalg.norm(g))):.1f} deg")
    for wheels in (False, True):
        sim.place(-1.0, 0.0)
        t0 = time.perf_counter()
        drop = sim.settle()
        start = sim.data.qpos[0:3].copy()
        sim.launch_spin = np.array([0.03, -0.02, 0.01])
        res = sim.hop(HopAction(0.005, 0.0, 45.0, use_wheels=wheels))
        moved = patch.to_local(res.final_position) - patch.to_local(start)
        print(f"wheels={wheels}: drop {drop.outcome} {drop.duration:.0f}s | hop {res.outcome} in {res.duration:.0f} s sim "
              f"({time.perf_counter() - t0:.1f} s wall), bounces {res.n_bounces}, moved {moved[:2].round(2)} m, "
              f"touchdown face-down errors {[round(float(e), 1) for _, _, e in res.touchdowns]}")
        # wheel model check: total angular momentum is conserved during the first flight
        first = res.t < (res.touchdowns[0][0] if res.touchdowns else res.t[-1])
        air = first & ~res.contact
        air[:np.argmax(air)] = False
        L = res.L_world[air]
        print(f"  first flight: |L| = {np.linalg.norm(L[0]):.2e} N m s, max drift "
              f"{np.max(np.linalg.norm(L - L[0], axis=1)):.1e} N m s over {np.ptp(res.t[air]):.0f} s, "
              f"peak wheel speed {np.abs(res.wheel_speed).max():.1f} rad/s")
