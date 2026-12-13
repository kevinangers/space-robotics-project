"""Run with python proj2/test_hazards.py."""
import unittest
import numpy as np

from env import MISSIONS, C_ACT, C_TIME, C_BUDGET, R_FAIL, R_GOAL, BennuHopEnv, EnvConfig, HAZARD_MARGIN
from rover import ActuationNoise, demo_site
from terrain import TerrainPatch


class HazardTests(unittest.TestCase):
    def test_rebound_gate(self):
        from rover import PatchHopSimulator
        h = np.zeros((21, 21))
        sim = PatchHopSimulator.__new__(PatchHopSimulator)
        sim.patch = TerrainPatch(np.zeros(3), np.eye(3), h, h.copy())

        def clear(gap=0.02, since=2., vz=0.):
            return sim._rebound_clear(np.array([0., 0., 0.05+gap]),
                                      np.array([0.01, 0., vz]),
                                      np.array([0., 0., -3e-5]), gap, since)

        self.assertTrue(clear())
        self.assertFalse(clear(since=1.99))
        self.assertFalse(clear(gap=0.019))
        self.assertFalse(clear(vz=-0.002))
        h[:, 12:] = 0.04
        self.assertFalse(clear())

    def test_relief(self):
        heights = np.zeros((11, 11))
        heights[:, 5:] = 0.15
        patch = TerrainPatch(np.zeros(3), np.eye(3), heights, np.zeros_like(heights))
        self.assertAlmostEqual(patch.risk_at_contacts(np.array([[0, 0, 0.15]])), 0.5)
        self.assertEqual(patch.risk_at_contacts(np.array([[-0.2, 0, 0]])), 0)

    def test_deadline_in_flight(self):
        env = BennuHopEnv(EnvConfig(deadline=0.127))
        obs = env.reset(seed=42, blocked=False)
        np.testing.assert_array_equal(obs["budget"], [1, 1])
        self.assertIn("budget", env.actor_keys)
        self.assertIn("budget", env.critic_keys)
        env.goal = env._xy() + [0.05, 0]
        obs, _, done, info = env.step(env.baseline_action())
        self.assertTrue(done and info["fail"])
        self.assertFalse(info["success"])
        self.assertAlmostEqual(info["sim_time"], 0.127)
        self.assertEqual(info["outcome"], "deadline")
        np.testing.assert_allclose(obs["budget"], [5/6, 0])
        with self.assertRaises(RuntimeError):
            env.step(env.baseline_action())

    def test_routes(self):
        for name in ("primary", "precision", "local", "extended"):
            env = BennuHopEnv(EnvConfig(**MISSIONS[name]))
            for blocked in (True, False):
                obs = env.reset(seed=12, blocked=blocked)
                self.assertEqual(env.g_scale, 1)
                self.assertEqual(env.goal_blocked, blocked)
                self.assertIs(env._route_type(env.start, env.goal), blocked)
                lo, hi = env.cfg.goal_range
                self.assertTrue(lo <= np.linalg.norm(obs["goal"]) <= hi)
                if blocked:
                    self.assertIs(env._route_type(env.start, env.detour), False)
                    self.assertIs(env._route_type(env.detour, env.goal), False)
                    self.assertLess(env.roughness(*env.detour), 0.035)
                self.assertNotIn("detour", obs)

    def test_adaptation(self):
        env = BennuHopEnv()
        env.reset(seed=7, blocked=False)
        env.goal = env._xy() + [1., 0.]
        np.testing.assert_allclose(env.adaptive_action(), env.baseline_action())
        self.assertAlmostEqual(env.tuned_action()[0], 0.35)
        env.history[-1] = [0.5, 0, 0, 0, 0, 1, 1.5, 0, 1]
        self.assertLess(env.adaptive_action()[0], env.baseline_action()[0])
        env.history[-1, 6] = 0.6
        self.assertGreater(env.adaptive_action()[0], env.baseline_action()[0])

    def test_direct_and_lateral_hops(self):
        env = BennuHopEnv(EnvConfig(noise=ActuationNoise.none(), sites=((10, 160),)))
        env.reset()
        self.assertFalse(env.sim.patch.in_hazard(*env._xy(), HAZARD_MARGIN))
        self.assertFalse(env.sim.patch.in_hazard(*env.goal, HAZARD_MARGIN))
        env.sim.set_patch(demo_site())
        env.sim.gravity = env.base_gravity
        env.sim.set_contact(0.35, 0.6)
        env.sim.launch_spin = np.zeros(3)
        env.goal = np.array([2.9, 0.9])

        def try_hop(delta):
            env.sim.place(0.6, 0.9)
            self.assertEqual(env.sim.settle().outcome, "settled")
            env.k = 0
            env.elapsed = 0
            d0 = np.linalg.norm(env.goal - env._xy())
            obs, reward, done, info = env.step(env.target_to_action(delta))
            expected = d0 - info["distance"] - C_ACT - C_TIME * info["sim_time"]
            self.assertAlmostEqual(reward, expected)
            return obs, reward, done, info

        _, _, done, impact = try_hop((1.7, 0))
        self.assertFalse(done or impact["fail"])
        self.assertEqual(impact["outcome"], "settled")
        self.assertEqual(impact["peak_risk"], 1)
        _, reward, done, detour = try_hop((0, 1))
        self.assertFalse(done)
        self.assertEqual(detour["peak_risk"], 0)

        # Isolate reward precedence on the last permitted hop.
        from unittest.mock import patch
        result = env.last_result
        for outcome, distance, expected, label in [
                ("settled", 0.4, -C_BUDGET, "budget"),
                ("settled", 0.1, R_GOAL, "settled"),
                ("timeout", 0.1, -R_FAIL, "timeout"),
                ("left_patch", 0.4, -R_FAIL, "left_patch")]:
            env.k = env.cfg.max_hops - 1
            env.elapsed = 0
            env.goal = env._xy() + [distance, 0]
            result.outcome = outcome
            with patch.object(env.sim, "hop", return_value=result):
                _, reward, done, info = env.step(env.baseline_action())
            self.assertTrue(done)
            self.assertEqual(info["outcome"], label)
            self.assertEqual(info["fail"], expected < 0)
            self.assertAlmostEqual(reward, expected - C_ACT - C_TIME * result.duration)


if __name__ == "__main__":
    unittest.main()
