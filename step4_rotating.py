"""
Step 4 (Experiment 1b): flight validation in the rotating frame of Bennu.

Same idea as step 3, but now with everything turned on: polyhedron gravity of the Bennu
shape model, plus Coriolis and centrifugal accelerations from the asteroid's spin. The
rover flies above Bennu with no contact. Each step we apply
    F = m [ a_grav(r) - 2 w x v - w x (w x r) ]
through data.xfrc_applied, and compare with:
  (a) a high-accuracy solve_ivp solution of the same equations, and
  (b) the Jacobi integral J = 1/2 |v|^2 + U(r) - 1/2 |w x r|^2, which should stay constant.
     (Plain energy 1/2 |v|^2 + U is NOT conserved in a rotating frame; we plot it too.)

    python step4_rotating.py          writes fig1b_rotating.png
"""
import time
import numpy as np
import mujoco
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from gravity import Polyhedron
from rotating import BENNU_OMEGA, fictitious_accel, jacobi

BENNU_MASS = 7.329e10                          # kg (Scheeres et al. 2019)
MESH_FILE = "assets/bennu_3000.stl"            # same mesh as bennu.xml
gravity = Polyhedron.from_stl(MESH_FILE, scale=1000.0, mass=BENNU_MASS)
omega = BENNU_OMEGA

# Initial state (rotating frame). This flight stays more than 380 m from the center for
# the whole hour (Bennu's surface is at most 288 m out), so there is no contact.
r0 = np.array([350.0, 0.0, 150.0])     # m
v0 = np.array([0.0, 0.05, 0.04])       # m/s
T = 3600.0                             # s
SAMPLE_EVERY = 10.0                    # s
TIMESTEPS = [0.1, 0.05, 0.02]          # s; each must divide SAMPLE_EVERY


def accel(r, v):
    """Total acceleration of the rover in the rotating frame."""
    return gravity.accel(r) + fictitious_accel(r, v, omega)


def energy(r, v):
    """Plain energy per unit mass (not conserved here; shown for comparison)."""
    return 0.5 * np.sum(v**2, axis=-1) + gravity.potential(r)


# --- 1. Reference solution ----------------------------------------------------
def rhs(t, y):
    return np.concatenate([y[3:], accel(y[:3], y[3:])])

t_samples = np.arange(0.0, T + 1e-9, SAMPLE_EVERY)
ref = solve_ivp(rhs, (0.0, T), np.concatenate([r0, v0]), method="DOP853",
                rtol=1e-12, atol=1e-12, t_eval=t_samples, dense_output=True)
J0 = jacobi(r0, v0, gravity, omega)
J_ref = jacobi(ref.y[:3].T, ref.y[3:].T, gravity, omega)
print(f"reference: {ref.nfev} function evaluations, Jacobi drift {np.max(np.abs(J_ref - J0) / abs(J0)):.1e}")


# --- 2. MuJoCo, once per timestep ---------------------------------------------
model = mujoco.MjModel.from_xml_path("bennu.xml")
data = mujoco.MjData(model)
rover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rover")
mass = model.body_mass[rover_id]


def simulate(dt):
    """Fly from (r0, v0) for T seconds with timestep dt. Returns times, positions and
    velocities every SAMPLE_EVERY seconds."""
    model.opt.timestep = dt
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = r0
    data.qvel[0:3] = v0
    mujoco.mj_forward(model, data)

    steps_per_sample = round(SAMPLE_EVERY / dt)
    t_out, r_out, v_out = [data.time], [data.qpos[0:3].copy()], [data.qvel[0:3].copy()]
    for _ in range(len(t_samples) - 1):
        for _ in range(steps_per_sample):
            data.xfrc_applied[rover_id, :3] = mass * accel(data.qpos[0:3], data.qvel[0:3])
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
    pos_err = np.linalg.norm(r_sim - ref.sol(t_sim)[:3].T, axis=1)
    J_err = np.abs(jacobi(r_sim, v_sim, gravity, omega) - J0) / abs(J0)
    E = energy(r_sim, v_sim)
    E_change = np.abs(E - E[0]) / abs(E[0])     # relative to its own starting value
    results[dt] = (pos_err, J_err, E_change)
    print(f"dt = {dt:5.2f} s: max position error {pos_err.max():.2e} m, "
          f"max relative Jacobi error {J_err.max():.2e}, "
          f"plain energy changed by {E_change.max():.1e}  ({time.perf_counter() - t0:.0f} s)")

dts = np.array(TIMESTEPS)
order = np.polyfit(np.log(dts), np.log([results[dt][0].max() for dt in TIMESTEPS]), 1)[0]
print(f"observed convergence order (position): {order:.2f}  (expect ~1)")

# Save for make_fig1.py (combined validation figure).
np.savez("exp1b_results.npz", t=t_samples, dts=dts,
         pos_err=np.array([results[dt][0] for dt in TIMESTEPS]),
         jacobi_err=np.array([results[dt][1] for dt in TIMESTEPS]),
         energy_change=np.array([results[dt][2] for dt in TIMESTEPS]))


# --- 3. Figure ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
for dt in TIMESTEPS:
    pos_err, J_err, _ = results[dt]
    ax1.semilogy(t_samples[1:] / 60, pos_err[1:], label=f"dt = {dt} s")
    ax2.semilogy(t_samples[1:] / 60, J_err[1:], label=f"J, dt = {dt} s")
E_change = results[TIMESTEPS[-1]][2]
ax2.semilogy(t_samples[1:] / 60, E_change[1:], "k--", label="plain energy")
ax1.set(xlabel="time [min]", ylabel="position error [m]", title="(a) vs. reference solution")
ax2.set(xlabel="time [min]", ylabel=r"relative change $|Q - Q_0| / |Q_0|$", title="(b) Jacobi integral")
ax1.legend(fontsize=8)
ax2.set_ylim(1e-11, 10)                  # leave room for the legend at the bottom
ax2.legend(fontsize=7, loc="lower right", ncol=2)
for ax in (ax1, ax2):
    ax.grid(True, which="major", alpha=0.3)
fig.savefig("fig1b_rotating.png", dpi=200)
print("wrote fig1b_rotating.png")
