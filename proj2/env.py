"""
Project 2 RL environment: precise short-range hopping as a semi-MDP.

One step = one complete hop, simulated until the rover settles (rover.PatchHopSimulator).
Gymnasium-style API (reset / step), with no gymnasium dependency. ParallelEnvs runs
several environments in worker processes (one hop is ~1-3 s of CPU).

Action, a in [-1, 1]^5: a landing point on the heightmap plus how to get there.
    0, 1 target   -> landing point relative to the rover, +-2 m along the patch x / y axes
                     (the heightmap's axes, so a target is a heightmap location). The launch
                     speed and azimuth come from the flat-ground ballistic range with the
                     NOMINAL model (shape-model gravity + spin, no density error):
                     v = sqrt(d g_n / sin 2 el), clipped to 0.5 .. 7 mm/s. Bounces, slope and
                     the unknown parameters are the policy's to correct for. A target a few
                     cm away is the proposal's "tumble" (a tiny hop).
    2 elevation   -> 20 .. 70 deg (steep hops clear outcrops, shallow ones bounce less high)
    3 tilt        -> -45 .. 45 deg   touchdown attitude, tracked by the reaction wheels
    4 yaw         -> -45 .. 45 deg   relative to the hop direction (cube symmetric every 90)

Observation (dict; the actor may only use the keys in env.actor_keys, the critic gets all):
    goal        (2,)      goal relative to the rover, patch axes [m]
    gravity     (3,)      unit gravity direction in the rover body frame (accelerometer)
    heightmap   (H, H)    terrain incl. outcrops, 4 m x 4 m around the rover (patch axes), relative
                          to the ground under the rover [m], noisy, with dropout
    mask        (H, H)    1 where the heightmap is valid
    history     (K, 9)    last K hops: action (5), bounces, displacement (2), settled flag
    budget      (2,)      fractions of remaining hops and mission time
    privileged  (4,)      restitution, friction, gravity scale, slope vs gravity [deg]

Ablations (EnvConfig), matching proposal Experiment 2:
    use_wheels=False        (b) no reaction wheels: action entries 3-4 are ignored
    use_heightmap=False     (c) heightmap and mask removed from the actor's keys
    use_history=False       (d) history removed from the actor's keys
    privileged_actor=True   (e) the actor also gets `privileged` (upper bound)
    noise=ActuationNoise.none()   no actuation / sensing errors

Reward (proposal Eq. 1 plus a time cost):
    r = (d_k - d_{k+1}) - C_ACT - C_TIME * t_hop + R_GOAL [d < EPS] - R_FAIL [physical failure]
      - C_BUDGET [out of time or hops without reaching goal]
Physical failures are leaving the patch or timing out. Relief is diagnostic only
unless the optional risk shaping coefficient is enabled.

Baselines (worker commands "baseline", "tuned", "adaptive", "creep", "terrain"): see the *_action methods.

    python proj2/env.py               one episode with random actions, timed
    python proj2/env.py --parallel    8 environments in parallel, timed
"""
import os
import sys
import time
from dataclasses import dataclass, field
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rover import (PatchHopSimulator, HopAction, ActuationNoise, MAX_HOP_SPEED,   # noqa: E402
                   quat2mat, Polyhedron, GRAVITY_MESH, BENNU_MASS)
from terrain import TerrainPatch                                                  # noqa: E402
from rotating import BENNU_OMEGA, fictitious_accel                                # noqa: E402

# Gentle sites (lat, lon): facets within ~11 m tilt <= ~13 deg from local gravity.
# Found by a lat/lon sweep of the full shape model; the rover slides on steeper ones.
SITES = [(10, 160), (0, 340), (0, 60), (0, 240), (0, 200), (0, 120), (-10, 160), (0, 280)]
TRAIN_SITES, TEST_SITES = SITES[:-2], SITES[-2:]

MIN_HOP_SPEED = 0.0005           # m/s
EPS, C_ACT, R_GOAL, R_FAIL = 0.15, 0.05, 5.0, 5.0
C_BUDGET = 1.0                  # exhausted power/daylight budget
C_TIME = 0.1 / 600               # per simulated second: -0.1 per 10 minutes
HAZARD_MARGIN = 0.2              # m, starts and goals keep this far from steep rock faces
HMAP_SIZE, HMAP_CELL = 40, 0.1   # 4 m x 4 m heightmap around the rover
TARGET_RANGE = 2.0               # m, landing-point action range along each axis
ROUGH_RADIUS = 0.15              # m, landing-spot roughness = std of heights within this
HMAP_NOISE, HMAP_DROPOUT = 0.01, 0.05
HISTORY = 4
START_BOX = 4.0                  # m, starts stay within +-START_BOX of the patch center


@dataclass
class EnvConfig:
    use_wheels: bool = True
    touchdown_only: bool = False
    rebound_aware: bool = False
    use_heightmap: bool = True
    use_history: bool = True
    privileged_actor: bool = False
    noise: ActuationNoise = field(default_factory=ActuationNoise)
    sites: tuple = tuple(TRAIN_SITES)
    goal_range: tuple = (1.0, 3.0)            # m
    e_range: tuple = (0.2, 0.8)               # restitution
    mu_range: tuple = (0.2, 0.9)              # friction
    g_scale_range: tuple = (1.0, 1.0)         # bulk density uncertainty (magnitude only)
    max_hops: int = 6
    deadline: float | None = 2700.0       # simulated seconds, None disables the clock
    tolerance: float = EPS
    structured: bool = True
    strict_routes: bool = True
    aim_fraction: float = 0.7
    risk_cost: float = 0.0       # optional shaping ablation, 0.5 for the old cost
    blocked_goal_frac: float = 0.5           # episodes whose straight line to the goal crosses a hazard
    episodes_per_terrain: int = 4             # reuse a patch (and the rover's rest pose)
    randomize_terrain: bool = True
    independent_episodes: bool = False  # fresh seeded scenarios for paired evaluation
    residual: bool = False              # actions are corrections added to tuned_action()
    residual_scale: float = 0.25        # largest correction, in action units


MISSIONS = {
    "primary": {},
    "nominal": dict(goal_range=(1.0, 2.0), tolerance=0.2, deadline=None, structured=False, strict_routes=False),
    "timed": dict(goal_range=(1.0, 2.0), tolerance=0.2, structured=False, strict_routes=False),
    "accurate": dict(goal_range=(1.0, 2.0), structured=False, strict_routes=False),
    "longer": dict(structured=False, strict_routes=False),
    "clustered": dict(strict_routes=False),
    "precision": dict(goal_range=(0.5, 1.5)),
    "local": dict(goal_range=(1.5, 3.0)),
    "extended": dict(goal_range=(3.0, 5.0)),
    "original": dict(goal_range=(1.0, 2.0), g_scale_range=(0.8, 1.2), tolerance=0.2,
                     deadline=None, structured=False, strict_routes=False),
}


class ScaledGravity:
    def __init__(self, base, scale):
        self.base, self.scale = base, scale

    def accel(self, r):
        return self.scale * self.base.accel(r)

    def potential(self, r):
        return self.scale * self.base.potential(r)


class BennuHopEnv:
    def __init__(self, config: EnvConfig = None, seed=0):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.base_gravity = Polyhedron.from_stl(GRAVITY_MESH, scale=1000.0, mass=BENNU_MASS)
        self._failed = False
        self.sim = None
        self.episodes_on_terrain = 0
        keys = ["goal", "gravity", "budget"]
        if self.cfg.use_heightmap:
            keys += ["heightmap", "mask"]
        if self.cfg.use_history:
            keys += ["history"]
        if self.cfg.privileged_actor:
            keys += ["privileged"]
        self.actor_keys = keys
        self.critic_keys = ["goal", "gravity", "budget", "heightmap", "mask", "history", "privileged"]

    # --- episode ---------------------------------------------------------------------
    def reset(self, seed=None, blocked=None):
        for attempt in range(12):
            if attempt:
                self.episodes_on_terrain = self.cfg.episodes_per_terrain
            if attempt == 0 and seed is not None:
                self.rng = np.random.default_rng(seed)
            if self.cfg.strict_routes and blocked is None:
                blocked = self.rng.random() < self.cfg.blocked_goal_frac
            obs = self._reset_patch(seed is not None and attempt == 0, blocked)
            if obs is not None:
                return obs
        raise RuntimeError(f"No route for {self.cfg.goal_range}, blocked={blocked}")

    def _reset_patch(self, force, blocked):
        cfg = self.cfg
        if force:
            self.episodes_on_terrain = cfg.episodes_per_terrain      # force a new terrain
        rng = self.rng
        new_terrain = (self.sim is None or self.episodes_on_terrain >= cfg.episodes_per_terrain
                       or not self._resting_inside())
        if new_terrain:
            lat, lon = cfg.sites[rng.integers(len(cfg.sites))]
            patch = TerrainPatch.generate(lat, lon, seed=int(rng.integers(1 << 30)),
                                          randomize=cfg.randomize_terrain, structured=cfg.structured)
            noise_rng = np.random.default_rng(rng.integers(1 << 30))
            if self.sim is None:
                self.sim = PatchHopSimulator(patch, gravity=self.base_gravity, noise=cfg.noise,
                                             rng=noise_rng)
            else:
                self.sim.set_patch(patch)
                self.sim.rng = noise_rng
            self.episodes_on_terrain = 0
        self.episodes_on_terrain += 1

        # contact and gravity parameters, new every episode
        self.e, self.mu = rng.uniform(*cfg.e_range), rng.uniform(*cfg.mu_range)
        self.g_scale = rng.uniform(*cfg.g_scale_range)
        # find a resting start with gentle nominal contact (a slippery, bouncy episode would
        # take too long to settle, or never); the episode's parameters apply from hop 1
        self.sim.set_contact(0.3, 0.9)
        self.sim.gravity = self.base_gravity

        patch = self.sim.patch
        reuse = not new_terrain and not self._failed and not patch.in_hazard(*self._xy(), HAZARD_MARGIN)
        if cfg.strict_routes:
            pair = self._sample_route(blocked, reuse)
            if pair is None:
                return None
            goal, self.detour = pair
        else:
            self.detour = None
            pair = self._legacy_route(reuse)
            if pair is None:
                return None
            goal, blocked = pair
        self.sim.set_contact(self.e, self.mu)
        self.sim.gravity = ScaledGravity(self.base_gravity, self.g_scale)
        self.goal_blocked = blocked
        self.goal = goal
        self.history = np.zeros((HISTORY, 9))
        self.k = 0
        self.elapsed = 0.0
        self.start = self._xy().copy()
        return self._obs()

    def _legacy_route(self, reuse):
        rng, cfg, patch = self.rng, self.cfg, self.sim.patch
        want_blocked = rng.random() < cfg.blocked_goal_frac
        for _ in range(200):
            if not reuse:
                xy = rng.uniform(-3, 3, 2)
                if patch.in_hazard(*xy, HAZARD_MARGIN + 0.2):
                    continue
                self.sim.place(*xy, yaw_deg=rng.uniform(0, 90))
                if self.sim.settle().outcome != "settled" or not self._resting_inside():
                    continue
            reuse = False
            p = self._xy()
            if patch.in_hazard(*p, HAZARD_MARGIN):
                continue
            for attempt in range(200):
                ang = rng.uniform(0, 2 * np.pi)
                goal = p + rng.uniform(*cfg.goal_range) * np.array([np.cos(ang), np.sin(ang)])
                if np.max(np.abs(goal)) >= START_BOX + 1.5 or patch.in_hazard(*goal, HAZARD_MARGIN):
                    continue
                line = p + np.linspace(0.15, 0.85, 15)[:, None] * (goal - p)
                blocked = any(patch.in_hazard(*q) for q in line)
                if attempt >= 150 or blocked == want_blocked:
                    return goal, blocked
        return None

    def _sample_route(self, blocked, reuse):
        """Propose start/goal pairs around a cliff, then verify after settling."""
        patch, rng = self.sim.patch, self.rng
        lo, hi = self.cfg.goal_range
        cliffs = np.argwhere(patch.contact_risk >= 1)
        if blocked and not len(cliffs):
            return None
        for _ in range(12):
            n = 512
            theta = rng.uniform(0, 2*np.pi, n)
            unit = np.column_stack((np.cos(theta), np.sin(theta)))
            delta = unit * rng.uniform(lo, hi, (n, 1))
            if reuse:
                starts = np.broadcast_to(self._xy(), delta.shape)
            elif blocked:
                ij = cliffs[rng.integers(len(cliffs), size=n)]
                anchors = ij[:, ::-1] * patch.cell - patch.half_size
                starts = anchors - rng.uniform(0.3, 0.7, (n, 1)) * delta
            else:
                starts = rng.uniform(-3, 3, delta.shape)
            goals = starts + delta
            valid = (np.abs(starts).max(axis=1) < START_BOX) & (np.abs(goals).max(axis=1) < START_BOX + 1.5)
            for k in np.flatnonzero(valid):
                start, goal = starts[k], goals[k]
                if patch.in_hazard(*start, HAZARD_MARGIN) or patch.in_hazard(*goal, HAZARD_MARGIN):
                    continue
                if self._route_type(start, goal) != blocked:
                    continue
                if not reuse:
                    self.sim.place(*start, yaw_deg=rng.uniform(0, 90))
                    if self.sim.settle().outcome != "settled":
                        break
                p = self._xy()
                if not self._resting_inside() or patch.in_hazard(*p, HAZARD_MARGIN):
                    break
                goal = p + delta[k]
                if (np.max(abs(goal)) >= START_BOX + 1.5 or patch.in_hazard(*goal, HAZARD_MARGIN)
                        or self._route_type(p, goal) != blocked):
                    break
                if not blocked:
                    return goal, None
                # Geometric landing option only, never exposed to the actor.
                side = unit[k, ::-1] * [-1, 1]
                for offset in (0.55, -0.55, 0.9, -0.9, 1.25, -1.25, 1.6, -1.6):
                    q = (p + goal) / 2 + offset * side
                    if (self.roughness(*q) < 0.035
                            and not patch.in_hazard(*q, 0.2)
                            and self._route_type(p, q) is False
                            and self._route_type(q, goal) is False):
                        return goal, q
                break
            reuse = False
        return None

    def _route_type(self, start, goal):
        """True for raised rock crossing, False for clear, None for grazing."""
        patch = self.sim.patch
        t = np.linspace(0, 1, 1 + int(np.ceil(2*np.linalg.norm(goal-start)/patch.cell)))
        line = start + t[:, None] * (goal - start)
        x, y = np.rint((line + patch.half_size) / patch.cell).astype(int).T
        z = patch.heights[y, x]
        if (patch.contact_risk[y, x] >= 1).any() and (z - (z[0] + t*(z[-1]-z[0]))).max() >= 0.15:
            return True
        return None if patch.hazard[y, x].any() else False

    def g_nominal(self):
        """Nominal gravity + spin along the patch normal at the rover (what an onboard
        planner would know: shape model, nominal density)."""
        r = self.sim.data.qpos[0:3]
        g_eff = self.base_gravity.accel(r) + fictitious_accel(r, np.zeros(3), BENNU_OMEGA)
        return max(-g_eff @ self.sim.patch.up, 1e-7)

    def action_to_hop(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        delta = TARGET_RANGE * a[:2]
        d = max(np.hypot(*delta), 1e-3)
        el = 45 + 25 * a[2]
        speed = np.sqrt(d * self.g_nominal() / np.sin(np.radians(2 * el)))
        az = np.degrees(np.arctan2(delta[1], delta[0]))
        return HopAction(speed=float(np.clip(speed, MIN_HOP_SPEED, MAX_HOP_SPEED)), azimuth=az, elevation=el,
                         tilt=45 * a[3], yaw=az + 45 * a[4], use_wheels=self.cfg.use_wheels,
                         touchdown_only=self.cfg.touchdown_only, rebound_aware=self.cfg.rebound_aware)

    @staticmethod
    def target_to_action(delta, elevation=45.0):
        """Inverse of action_to_hop for the baselines: landing offset [m] and elevation [deg]."""
        delta = np.asarray(delta, float)
        n = np.max(np.abs(delta)) / TARGET_RANGE
        if n > 1:
            delta = delta / n
        return np.array([*(delta / TARGET_RANGE), (elevation - 45) / 25, 0.0, 0.0])

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        if self.cfg.residual:
            a = np.clip(self.tuned_action() + self.cfg.residual_scale * a, -1, 1)
        p0 = self._xy()
        d0 = np.linalg.norm(self.goal - p0)
        limit = self.cfg.deadline
        remaining = 3600.0 if limit is None else limit - self.elapsed
        if remaining <= 0 or self.k >= self.cfg.max_hops:
            raise RuntimeError("reset required after mission budget exhaustion")
        res = self.sim.hop(self.action_to_hop(a), max_time=min(remaining, 3600.0))
        self.elapsed += res.duration
        expired = limit is not None and self.elapsed >= limit - 1e-8
        if expired:
            self.elapsed = limit
            if res.outcome == "timeout":
                res.outcome = "deadline"
        p1 = self._xy()
        d1 = np.linalg.norm(self.goal - p1)
        self.k += 1
        physical_failure = res.outcome in ("timeout", "left_patch")
        self._failed = res.outcome != "settled"
        success = res.outcome == "settled" and d1 < self.cfg.tolerance
        exhausted = not (success or physical_failure) and (expired or self.k >= self.cfg.max_hops)
        fail = physical_failure or exhausted
        reward = (d0 - d1) - C_ACT - C_TIME * res.duration + R_GOAL * success
        reward -= R_FAIL * physical_failure + C_BUDGET * exhausted + self.cfg.risk_cost * res.peak_risk
        self.history = np.roll(self.history, -1, axis=0)
        self.history[-1] = [*a, res.n_bounces, *(p1 - p0), float(res.outcome == "settled")]
        done = success or fail
        outcome = ("deadline" if expired else "budget") if exhausted else res.outcome
        info = dict(outcome=outcome, peak_risk=res.peak_risk, distance=d1,
                    bounces=res.n_bounces, sim_time=res.duration,
                    success=success, fail=fail, truncated=False,
                    hops=self.k, e=self.e, mu=self.mu, g_scale=self.g_scale,
                    elapsed=self.elapsed, start=self.start, goal=self.goal, site=(self.sim.patch.params["lat"], self.sim.patch.params["lon"]),
                    drift=(np.linalg.norm(p1 - self.sim.patch.to_local(res.touchdowns[0][1])[:2])
                           if res.touchdowns and res.outcome == "settled" else np.nan),
                    blocked=self.goal_blocked, land_rough=self.roughness(*p1), target=self.action_to_target(a) + p0)
        self.last_result = res
        return self._obs(), reward, done, info

    # --- observation -----------------------------------------------------------------
    def _xy(self):
        return self.sim.patch.to_local(self.sim.data.qpos[0:3])[:2]

    def _resting_inside(self):
        return np.max(np.abs(self._xy())) < START_BOX

    def _obs(self):
        patch, d = self.sim.patch, self.sim.data
        r = d.qpos[0:3]
        R = quat2mat(d.qpos[3:7])
        g = self.sim.gravity.accel(r)
        g_dir = g / np.linalg.norm(g)
        x, y = self._xy()
        h = (np.arange(HMAP_SIZE) - (HMAP_SIZE - 1) / 2) * HMAP_CELL
        X, Y = np.meshgrid(x + h, y + h)
        hm = patch.height(X, Y) - patch.height(x, y) + self.rng.normal(0, HMAP_NOISE, X.shape)
        mask = (self.rng.random(X.shape) > HMAP_DROPOUT).astype(float)
        mask[np.maximum(np.abs(X), np.abs(Y)) > patch.half_size] = 0
        slope = np.degrees(np.arccos(np.clip(-g_dir @ patch.up, -1, 1)))
        budget = np.array([1 - self.k / self.cfg.max_hops,
                           1 if self.cfg.deadline is None else max(0, 1 - self.elapsed / self.cfg.deadline)])
        return dict(budget=budget, goal=self.goal - np.array([x, y]), gravity=R.T @ g_dir,
                    heightmap=hm * mask, mask=mask, history=self.history.copy(),
                    privileged=np.array([self.e, self.mu, self.g_scale, slope]))

    @staticmethod
    def action_to_target(a):
        return TARGET_RANGE * np.clip(np.asarray(a, float)[:2], -1, 1)

    def roughness(self, x, y):
        """Std of the terrain (outcrops included) within ROUGH_RADIUS of (x, y) [m]."""
        patch = self.sim.patch
        cache = patch.__dict__
        if "_rough" not in cache:
            from scipy.ndimage import uniform_filter
            k = 2 * int(round(ROUGH_RADIUS / patch.cell)) + 1
            m1 = uniform_filter(patch.heights, k)
            cache["_rough"] = np.sqrt(np.maximum(uniform_filter(patch.heights ** 2, k) - m1 ** 2, 0))
        return float(patch.height(x, y, "_rough"))

    def creep_action(self, step=0.15):
        """Creep baseline: fixed ~15 cm hops straight at the goal, landing face-down."""
        to_goal = self.goal - self._xy()
        return self.target_to_action(step * to_goal / max(np.linalg.norm(to_goal), 1e-9))

    def baseline_action(self):
        """Classical baseline (proposal Exp. 2a): aim the flat-ground ballistic landing point at
        the goal with the nominal model, 45 deg, face-down, re-aim after every hop. Blind to
        the terrain."""
        return self.target_to_action(self.goal - self._xy())

    def tuned_action(self):
        return self.target_to_action(self.cfg.aim_fraction * (self.goal - self._xy()))

    def adaptive_action(self):
        # Estimate progress per commanded meter along the intended direction.
        # Shrink the estimate toward unity when history is short or noisy.
        cmd = TARGET_RANGE * self.history[:, :2]
        motion = self.history[:, 6:8]
        gain = (0.5 + np.sum(cmd * motion)) / (0.5 + np.sum(cmd * cmd))
        return self.target_to_action((self.goal - self._xy()) / np.clip(gain, 0.65, 2.0))

    def terrain_action(self):
        """Terrain-aware heuristic: score landing points within reach (10 cm grid) by distance
        to the goal + roughness, skip points near steep rock faces, and pick the elevation so
        the arc clears the tallest obstacle on the straight line. Then aim like the classical
        baseline. Knows the terrain, not the bounce physics or the unknown parameters."""
        patch, p = self.sim.patch, self._xy()
        reach = min(TARGET_RANGE, MAX_HOP_SPEED ** 2 / self.g_nominal())   # range at 45 deg
        g = np.arange(-reach, reach + 1e-9, 0.1)
        C = p + np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        C = C[np.linalg.norm(C - p, axis=1) <= reach]
        C = np.vstack([C, self.goal]) if np.linalg.norm(self.goal - p) <= reach else C
        ok = np.array([not patch.in_hazard(*c, 0.15) and np.max(np.abs(c)) < patch.half_size - 1.5 for c in C])
        if not ok.any():
            return self.baseline_action()
        C = C[ok]
        rough = np.array([self.roughness(*c) for c in C])
        cost = np.linalg.norm(C - self.goal, axis=1) + 4.0 * rough
        z0 = patch.height(*p)
        best, best_cost, best_el = None, np.inf, 45.0
        for k in np.argsort(cost)[:15]:              # check obstacles only for the best few
            c = C[k]
            d = np.linalg.norm(c - p)
            s = np.linspace(0.1, 0.9, 12)[:, None]
            line = p + s * (c - p)
            h = max(0.0, float(np.max(patch.height(line[:, 0], line[:, 1]))) - z0)
            el = float(np.clip(np.degrees(np.arctan(4 * (h + 0.15) / max(d, 1e-3))), 45, 70))
            blocked = d * np.tan(np.radians(el)) / 4 < h + 0.15
            c_k = cost[k] + (1.0 if blocked else 0.0)
            if c_k < best_cost:
                best, best_cost, best_el = c, c_k, el
        return self.target_to_action(best - p, best_el)


# --- parallel environments ---------------------------------------------------------
def _worker(conn, config, seed, index, workers):
    env = BennuHopEnv(config, seed=seed)
    scenarios = np.random.default_rng(seed)

    def reset_episode():
        nonlocal index
        if not config.independent_episodes:
            return env.reset()
        fraction = config.blocked_goal_frac
        blocked = int((index + 1) * fraction) > int(index * fraction)
        index += workers
        return env.reset(seed=int(scenarios.integers(1 << 60)), blocked=blocked)

    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(reset_episode())
        elif cmd == "step":
            if isinstance(arg, str):
                arg = {"baseline": env.baseline_action, "tuned": env.tuned_action, "adaptive": env.adaptive_action, "creep": env.creep_action,
                       "terrain": env.terrain_action}[arg]()
            obs, r, done, info = env.step(arg)
            if done:                                   # auto-reset; final obs kept in info
                info["final_obs"] = obs
                obs = reset_episode()
            conn.send((obs, r, done, info))
        elif cmd == "close":
            conn.close()
            break


class ParallelEnvs:
    """n BennuHopEnv in worker processes; finished environments auto-reset.
    step(actions) is synchronous (waits for every hop). Hops vary from 0.2 to 2 s, so for
    throughput use step_async(i, action) + wait(): each worker gets its next action as soon
    as its own hop is done."""

    def __init__(self, n, config: EnvConfig = None, seed=0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.n, self.conns, self.procs, self.busy = n, [], [], set()
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, config or EnvConfig(), seed + 1000 * i, i, n), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return [c.recv() for c in self.conns]

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        return [c.recv() for c in self.conns]

    def step_async(self, i, action):
        self.conns[i].send(("step", action))
        self.busy.add(i)

    def wait(self, timeout=None):
        """Results of the hops that have finished: [(i, (obs, reward, done, info)), ...]."""
        from multiprocessing.connection import wait
        ready = wait(self.conns, timeout)
        out = [(self.conns.index(c), c.recv()) for c in ready]
        self.busy.difference_update(i for i, _ in out)
        return out

    def close(self, timeout=60):
        """Let in-flight hops finish (their results are dropped), then stop the workers."""
        t0 = time.time()
        while self.busy and time.time() - t0 < timeout:
            self.wait(timeout=1)
        for i, c in enumerate(self.conns):
            if i not in self.busy:
                c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


if __name__ == "__main__":
    if "--parallel" in sys.argv:
        n = 8
        envs = ParallelEnvs(n)
        t0 = time.perf_counter()
        envs.reset()
        t1 = time.perf_counter()
        rng = np.random.default_rng(0)
        for i in range(n):
            envs.step_async(i, rng.uniform(-1, 1, 5))
        hops = 0
        while hops < 200:
            for i, _ in envs.wait():
                hops += 1
                envs.step_async(i, rng.uniform(-1, 1, 5))
        t2 = time.perf_counter()
        envs.wait()
        envs.close()
        print(f"{n} workers (async): reset {t1 - t0:.1f} s, {hops} hops in {t2 - t1:.1f} s "
              f"= {hops / (t2 - t1):.1f} hops/s ({hops / (t2 - t1) * 3600:.0f} per hour)")
    else:
        env = BennuHopEnv()
        t0 = time.perf_counter()
        obs = env.reset(seed=0)
        print(f"reset {time.perf_counter() - t0:.1f} s; actor keys {env.actor_keys}; "
              f"goal {obs['goal'].round(2)}")
        done, total = False, 0.0
        while not done:
            t0 = time.perf_counter()
            obs, r, done, info = env.step(env.rng.uniform(-1, 1, 5))
            total += r
            print(f"hop {env.k}: r={r:+.2f} {info['outcome']}, {info['bounces']} bounces, "
                  f"{info['distance']:.2f} m to goal ({time.perf_counter() - t0:.1f} s wall)")
        print(f"return {total:.2f}")
