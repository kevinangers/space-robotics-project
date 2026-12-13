"""
Step 5: simulate one hop and classify its outcome.

    sim = HopSimulator("bennu.xml", gravity, omega, ConvexHullSurface(vertices))
    site, normal = sim.surface.site(lat_deg, lon_deg)
    result = sim.run_hop(site, normal, sim.launch_velocity(normal, speed, elevation, azimuth))

Each step applies gravity + Coriolis + centrifugal (rotating frame, see rotating.py) and
records events:
    touchdown  contact after a flight that rose at least BOUNCE_HEIGHT above the surface
               (in Bennu's gravity even a 1 mm/s hop stays airborne ~30 s, so time in the
               air alone would count tiny hops and corner taps as bounces)
    settled    speed below SETTLE_SPEED for SETTLE_TIME seconds while in contact
    escaped    farther than ESCAPE_RADIUS with positive inertial energy (unbound)
    timeout    none of the above within max_time

Timestep: large in flight (accurate enough, see step 3) and small near the surface,
where contact needs it. Clearance is measured to the collision surface.

Speed-up: gravity (~0.4 ms per polyhedron call) is re-evaluated only after the rover has
moved GRAVITY_REUSE meters. Gravity changes by about 2g/R per meter (~6e-7 m/s^2/m on
Bennu), so the error is ~0.1% of g, below the 0.75% from decimating the mesh.

Contact model (calibrated in step6_contact.py): each contact is a linear spring-damper
along the normal, set in MuJoCo as solref = [-k, -b] with a fixed natural frequency
w = CONTACT_OMEGA (k = w^2) and damping b = 2 zeta w. The contact can only push, so the
rover separates when the spring-damper force reaches zero; restitution(zeta) below is the
exact rebound/impact speed ratio for that model, and matches MuJoCo to within ~2%.
"""
from dataclasses import dataclass, field
import numpy as np
import mujoco
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from rotating import fictitious_accel

HOP_SPEEDS = (0.01, 0.05)  # m/s, range of launch speeds used in the experiments
                           # (flights of minutes and meters, like MINERVA-II hops)
DT_FLIGHT = 0.1          # s, timestep far from the surface
DT_CONTACT = 0.005       # s, timestep near the surface (CONTACT_OMEGA * DT_CONTACT = 0.1)
CONTACT_OMEGA = 20.0     # rad/s, contact natural frequency (contact lasts ~pi/w = 0.16 s)
SOLIMP = [0.99, 0.99, 0.001, 0.5, 2]   # constant impedance ~1, so solref sets the dynamics
NEAR_SURFACE = 1.0       # m, clearance below which DT_CONTACT is used
BOUNCE_HEIGHT = 0.2      # m, rover center must rise this high (resting: 0.05-0.09) to count a bounce
GRAVITY_REUSE = 0.1      # m, recompute gravity after the rover moves this far
SETTLE_SPEED = 1e-3      # m/s
SETTLE_TIME = 20.0       # s
ESCAPE_RADIUS = 1000.0   # m from the center (Bennu's surface is <= 288 m)
LAUNCH_CLEARANCE = 0.1   # m, rover center starts this far above the surface (box half-diagonal 0.087)


def restitution(dampratio):
    """Coefficient of restitution of a push-only linear spring-damper with damping ratio z.
    Penetration x(t) = (v/wd) e^(-z w t) sin(wd t). Separation is when the contact force
    k x + b x' first returns to zero, i.e. tan(wd t) = -2 z sqrt(1-z^2) / (1 - 2 z^2)."""
    z = dampratio
    s = np.sqrt(1 - z**2)
    theta = np.pi - np.arctan2(2 * z * s, 1 - 2 * z**2)      # wd * t at separation (< pi)
    return np.exp(-z * theta / s) * (z / s * np.sin(theta) - np.cos(theta))


def dampratio_for_restitution(e):
    """Inverse of restitution(). A push-only contact always rebounds a little: e > 0.14."""
    return brentq(lambda z: restitution(z) - e, 1e-6, 0.999)


class ConvexHullSurface:
    """
    The collision surface MuJoCo uses for a mesh: its convex hull, stored as planes
    n . x + d <= 0 (n = outward unit normal), one per hull facet.
    """

    def __init__(self, vertices):
        eq = ConvexHull(vertices).equations
        self.normals, self.offsets = eq[:, :3], eq[:, 3]

    def clearance(self, x):
        """Distance above the surface (a lower bound, exact near a facet). Negative inside."""
        return np.max(self.normals @ x + self.offsets)

    def site(self, lat_deg, lon_deg):
        """Surface point straight out from the center at this latitude/longitude, and the
        outward normal of the facet it lies on."""
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        # The ray t*u leaves the hull through the first facet it crosses.
        nu = self.normals @ u
        t = np.where(nu > 0, -self.offsets / np.where(nu > 0, nu, 1), np.inf)
        k = np.argmin(t)
        return t[k] * u, self.normals[k]


class SphereSurface:
    """Collision surface of a sphere of radius R centered at the origin."""

    def __init__(self, R):
        self.R = R

    def clearance(self, x):
        return np.linalg.norm(x) - self.R

    def site(self, lat_deg, lon_deg):
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        return self.R * u, u


@dataclass
class HopResult:
    outcome: str                      # "settled", "escaped" or "timeout"
    duration: float                   # s, simulated time
    n_bounces: int                    # number of touchdowns
    touchdowns: list                  # [(time, position)] for each touchdown
    final_position: np.ndarray
    t: np.ndarray = field(repr=False)            # recorded trajectory
    r: np.ndarray = field(repr=False)
    v: np.ndarray = field(repr=False)
    q: np.ndarray = field(repr=False)            # orientation quaternions (w, x, y, z)


class HopSimulator:
    def __init__(self, xml, gravity, omega, surface):
        """xml: a file path, or the MJCF text itself (starting with '<')."""
        if xml.lstrip().startswith("<"):
            self.model = mujoco.MjModel.from_xml_string(xml)
        else:
            self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.gravity, self.omega, self.surface = gravity, np.asarray(omega, float), surface
        self.rover = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rover")
        self.mass = self.model.body_mass[self.rover]
        self.contact_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                              for name in ("rover_box", "asteroid")]

    def set_contact(self, restitution, friction):
        """Contact spring-damper and sliding friction, set on both geoms so MuJoCo's
        mixing of the two geoms' values leaves them unchanged."""
        set_contact(self.model, self.contact_geoms, restitution, friction)

    @staticmethod
    def launch_velocity(normal, speed, elevation_deg, azimuth_deg):
        """Launch velocity relative to the (rotating) surface. Elevation is measured from
        the local horizontal; azimuth from local east, counter-clockwise toward north."""
        up = normal / np.linalg.norm(normal)
        east = np.cross([0.0, 0.0, 1.0], up)
        if np.linalg.norm(east) < 1e-6:                # at a pole, any horizontal works
            east = np.cross([0.0, 1.0, 0.0], up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
        return speed * (np.cos(el) * (np.cos(az) * east + np.sin(az) * north) + np.sin(el) * up)

    def accel(self, r, v):
        if np.linalg.norm(r - self._g_at) > GRAVITY_REUSE:
            self._g_at, self._g = r.copy(), self.gravity.accel(r)
        return self._g + fictitious_accel(r, v, self.omega)

    def inertial_energy(self, r, v):
        """Energy per unit mass in the inertial frame. Positive far away = unbound."""
        v_inertial = v + np.cross(self.omega, r)
        return 0.5 * v_inertial @ v_inertial + self.gravity.potential(r)

    def run_hop(self, site, normal, v_launch, quat=(1, 0, 0, 0), max_time=4 * 3600):
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = site + LAUNCH_CLEARANCE * normal
        data.qpos[3:7] = quat
        data.qvel[0:3] = v_launch
        mujoco.mj_forward(model, data)
        self._g_at = np.full(3, np.inf)   # forget cached gravity

        touchdowns = []
        last_contact = -np.inf        # time of the most recent contact
        peak = 0.0                    # highest clearance since the last contact
        slow_since = None             # time the speed last dropped below SETTLE_SPEED
        t_log, r_log, v_log, q_log = [], [], [], []
        outcome = "timeout"

        while data.time < max_time:
            r, v = data.qpos[0:3], data.qvel[0:3]
            t_log.append(data.time); r_log.append(r.copy()); v_log.append(v.copy())
            q_log.append(data.qpos[3:7].copy())

            # adaptive timestep
            height = self.surface.clearance(r)
            peak = max(peak, height)
            near = height < NEAR_SURFACE
            model.opt.timestep = DT_CONTACT if near else DT_FLIGHT

            data.xfrc_applied[self.rover, :3] = self.mass * self.accel(r, v)
            mujoco.mj_step(model, data)
            r, v = data.qpos[0:3], data.qvel[0:3]

            # touchdown: contact after a real flight
            if data.ncon > 0:
                if peak > BOUNCE_HEIGHT:
                    touchdowns.append((data.time, r.copy()))
                last_contact, peak = data.time, 0.0

            # settled: slow for long enough while touching the ground. (The contact check
            # matters: near the top of a steep hop the speed can stay below SETTLE_SPEED
            # for ~30 s in Bennu's weak gravity.)
            if np.linalg.norm(v) < SETTLE_SPEED and data.time - last_contact < 1.0:
                slow_since = data.time if slow_since is None else slow_since
                if data.time - slow_since > SETTLE_TIME:
                    outcome = "settled"
                    break
            else:
                slow_since = None

            # escaped: far away and unbound
            if np.linalg.norm(r) > ESCAPE_RADIUS and self.inertial_energy(r, v) > 0:
                outcome = "escaped"
                break

        t_log.append(data.time); r_log.append(data.qpos[0:3].copy()); v_log.append(data.qvel[0:3].copy())
        q_log.append(data.qpos[3:7].copy())
        return HopResult(outcome, data.time, len(touchdowns), touchdowns, data.qpos[0:3].copy(),
                         np.array(t_log), np.array(r_log), np.array(v_log), np.array(q_log))


def set_contact(model, geoms, restitution, friction):
    """Give the listed geoms the calibrated contact model (see module docstring)."""
    w = CONTACT_OMEGA
    zeta = dampratio_for_restitution(restitution)
    for g in geoms:
        model.geom_solref[g] = [-w**2, -2 * zeta * w]
        model.geom_solimp[g] = SOLIMP
        model.geom_friction[g, 0] = friction
