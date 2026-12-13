"""
Step 3 (Experiment 1a): ballistic flight validation.

The rover flies above a spherical, non-rotating asteroid with no contact. Each step we
write our own gravity force into data.xfrc_applied, then call mj_step. We compare the
result against a high-accuracy reference solution of the same equation,
    r'' = -GM r / |r|^3,
from scipy's solve_ivp, and check that the energy per unit mass,
    E = 1/2 |v|^2 + U(r),   U = -GM / |r|,
stays constant. We repeat for several timesteps to show the error shrinks with dt.

    python step3_validation.py          writes fig1_validation.png
"""
import time
import numpy as np
import mujoco
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from gravity import PointMass, G

BENNU_MASS = 7.329e10                  # kg; a sphere of Bennu's mass (exact field: point mass)
gravity = PointMass(G * BENNU_MASS)

# Initial state: 40 m above the 160 m sphere in scene.xml, moving sideways a bit faster
# than circular-orbit speed (0.156 m/s here), plus a small out-of-plane component.
# Starting at the lowest point of the orbit means the rover never gets closer than
# 200 m to the center, so it never touches the surface (r = 160 m).
r0 = np.array([200.0, 0.0, 0.0])       # m
v0 = np.array([0.0, 0.17, 0.03])       # m/s
T = 3600.0                             # s of flight (1 hour)
SAMPLE_EVERY = 10.0                    # s between saved samples
TIMESTEPS = [0.1, 0.05, 0.02, 0.01]    # s; each must divide SAMPLE_EVERY


def energy(r, v):
    """Energy per unit mass, E = 1/2 |v|^2 + U(r). Works on (3,) or (N, 3) arrays."""
    return 0.5 * np.sum(v**2, axis=-1) + gravity.potential(r)


# --- 1. Reference solution ----------------------------------------------------
# solve_ivp integrates the state y = [r, v] with y' = [v, a(r)]. DOP853 with tight
# tolerances is accurate to ~1e-10 m here, far below the errors we want to measure.
# dense_output lets us evaluate the reference at any time, e.g. exactly at data.time.
def rhs(t, y):
    return np.concatenate([y[3:], gravity.accel(y[:3])])

t_samples = np.arange(0.0, T + 1e-9, SAMPLE_EVERY)
ref = solve_ivp(rhs, (0.0, T), np.concatenate([r0, v0]), method="DOP853",
                rtol=1e-12, atol=1e-12, t_eval=t_samples, dense_output=True)
r_ref = ref.y[:3].T
E0 = energy(r0, v0)
print(f"reference: {ref.nfev} function evaluations, "
      f"energy drift {np.max(np.abs(energy(r_ref, ref.y[3:].T) - E0) / abs(E0)):.1e}")


# --- 2. MuJoCo, once per timestep ---------------------------------------------
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
rover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover")
mass = model.body_mass[rover_id]


def simulate(dt):
    """Fly from (r0, v0) for T seconds with timestep dt. Returns times, positions and
    velocities every SAMPLE_EVERY seconds."""
    model.opt.timestep = dt
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = r0                  # rover origin = its center of mass (see scene.xml)
    data.qvel[0:3] = v0                  # linear velocity, world frame
    mujoco.mj_forward(model, data)

    steps_per_sample = round(SAMPLE_EVERY / dt)
    t_out, r_out, v_out = [data.time], [data.qpos[0:3].copy()], [data.qvel[0:3].copy()]
    for _ in range(len(t_samples) - 1):
        for _ in range(steps_per_sample):
            # our gravity, as a force on the rover's center of mass (world frame)
            data.xfrc_applied[rover_id, :3] = mass * gravity.accel(data.qpos[0:3])
            mujoco.mj_step(model, data)
            assert data.ncon == 0, "rover touched the surface"
        t_out.append(data.time)
        r_out.append(data.qpos[0:3].copy())
        v_out.append(data.qvel[0:3].copy())
    return np.array(t_out), np.array(r_out), np.array(v_out)


results = {}
for dt in TIMESTEPS:
    t0 = time.perf_counter()
    t_sim, r_sim, v_sim = simulate(dt)
    pos_err = np.linalg.norm(r_sim - ref.sol(t_sim)[:3].T, axis=1)   # compare at the same times
    energy_err = np.abs(energy(r_sim, v_sim) - E0) / abs(E0)
    results[dt] = (pos_err, energy_err)
    print(f"dt = {dt:5.2f} s: max position error {pos_err.max():.2e} m, "
          f"max relative energy error {energy_err.max():.2e}  ({time.perf_counter() - t0:.1f} s)")

# MuJoCo's "Euler" integrator is semi-implicit (symplectic) Euler: first order, so the
# position error should shrink in proportion to dt, and energy error stays bounded.
dts = np.array(TIMESTEPS)
errs = np.array([results[dt][0].max() for dt in TIMESTEPS])
order = np.polyfit(np.log(dts), np.log(errs), 1)[0]
print(f"observed convergence order (position): {order:.2f}  (expect ~1)")

# Save for make_fig1.py (combined validation figure).
np.savez("exp1a_results.npz", t=t_samples, dts=dts,
         pos_err=np.array([results[dt][0] for dt in TIMESTEPS]),
         energy_err=np.array([results[dt][1] for dt in TIMESTEPS]))


# --- 3. Figure ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
for dt in TIMESTEPS:
    pos_err, energy_err = results[dt]
    ax1.semilogy(t_samples[1:] / 60, pos_err[1:], label=f"dt = {dt} s")
    ax2.semilogy(t_samples[1:] / 60, energy_err[1:], label=f"dt = {dt} s")
ax1.set(xlabel="time [min]", ylabel="position error [m]", title="(a) vs. reference solution")
ax2.set(xlabel="time [min]", ylabel=r"$|E - E_0| \, / \, |E_0|$", title="(b) energy conservation")
ax1.legend(fontsize=8)
for ax in (ax1, ax2):
    ax.grid(True, which="major", alpha=0.3)
fig.savefig("fig1_validation.png", dpi=200)
print("wrote fig1_validation.png")
