"""Verify the first 20 s after impact against a replay instrumented for contacts."""
from unittest.mock import patch
import mujoco
import numpy as np
from env import BennuHopEnv, EnvConfig, TEST_SITES
from render_fixed import OUT, SRC, CASES


def check(number, benchmark):
    i = number - 1
    draw, worker = divmod(i, int(benchmark["workers"]))
    rng = np.random.default_rng(int(benchmark["seed"]) + 1000 * worker)
    seed = int(rng.integers(1 << 60, size=draw+1)[-1])
    env = BennuHopEnv(EnvConfig(sites=tuple(TEST_SITES), rebound_aware=True))
    env.reset(seed=seed, blocked=bool(benchmark["blocked"][i]))
    t0 = env.sim.data.time
    step = mujoco.mj_step
    log = []

    def record(model, data, *args, **kwargs):
        step(model, data, *args, **kwargs)
        time = data.time - t0 - impact
        if -5.2 < time < 20.2:
            speed = np.degrees(np.linalg.norm(data.qvel[3:6]))
            log.append([time, data.ncon, speed, np.linalg.norm(data.ctrl)])

    with np.load(SRC / f"trace_{number}.npz") as saved:
        impact = saved["cutoff"][0]
        with patch.object(mujoco, "mj_step", record):
            res = env.sim.hop(env.action_to_hop(env.baseline_action()), max_time=impact+20.3)
        assert abs(res.first_contact-impact) < 1e-7
        # Exclude the last samples affected by the shortened simulation horizon.
        keep = res.t < impact+20
        for key in ("t", "q", "r"):
            np.testing.assert_allclose(getattr(res,key)[keep], saved["run_"+key][:keep.sum()], atol=1e-8)
    np.save(OUT / f"contact_{number:02d}.npy", np.asarray(log))


if __name__ == "__main__":
    with np.load(SRC.parent / "mission_eval/primary/baseline.npz") as benchmark:
        for number in CASES:
            check(number, benchmark)
