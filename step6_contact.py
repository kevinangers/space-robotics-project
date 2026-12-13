"""
Step 6: contact calibration.

MuJoCo contacts are soft. We set each contact up as a linear spring-damper along the
normal, solref = [-k, -b], with a fixed natural frequency w (k = w^2) and damping
b = 2 zeta w (see hop.py). Two predictions to check:

  (a) Restitution. A push-only spring-damper with damping ratio zeta rebounds with
      e = hop.restitution(zeta). (The textbook e = exp(-pi zeta / sqrt(1 - zeta^2))
      assumes the contact can also pull; it is close only for small zeta.)
      Drop test: the box falls flat onto a plane at speed v_in; e = v_out / v_in.
  (b) Friction. Coulomb friction decelerates a sliding box at mu * g.
      Slide test: the box slides on the plane; fit the deceleration.

The box can only translate here (no rotation), so the tests isolate the contact law. With
rotation, friction tips a sliding box onto its leading edge, and in Bennu's gravity a
lifted corner stays up for minutes, so the average friction drops. That is real
rigid-body behavior, and it is included in the hop experiments.

    python step6_contact.py          writes fig_contact.png
"""
import numpy as np
import mujoco
import matplotlib.pyplot as plt
from hop import DT_CONTACT, CONTACT_OMEGA, restitution, set_contact

G_SURFACE = 7.0e-5      # m/s^2, Bennu's surface gravity (north pole, polyhedron)

# The rover box on a flat plane, translation only.
XML = f"""
<mujoco>
  <option timestep="{DT_CONTACT}" gravity="0 0 -{G_SURFACE}" integrator="Euler"/>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 1"/>
    <body name="rover" pos="0 0 0.05">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/>
      <joint type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1.667e-3 1.667e-3 1.667e-3"/>
      <geom name="rover_box" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
GEOMS = [0, 1]          # ground, rover_box


def set_dampratio(zeta, friction=0.5):
    """Like hop.set_contact, but takes the damping ratio directly (the quantity we sweep)."""
    w = CONTACT_OMEGA
    set_contact(model, GEOMS, restitution=0.5, friction=friction)   # solimp, friction
    model.geom_solref[GEOMS] = [-w**2, -2 * zeta * w]


def drop_test(zeta, v_in):
    """Box starts 1 mm above the plane moving down at v_in. Returns v_out / v_in."""
    set_dampratio(zeta)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.001                       # slide joint z is measured from z = 0.05
    data.qvel[2] = -v_in
    touched = False
    for _ in range(20000):                     # 100 s at most
        mujoco.mj_step(model, data)
        if data.ncon > 0:
            touched = True
        elif touched:                          # first step after the contact ends
            return data.qvel[2] / v_in
    return 0.0


def slide_test(friction, v0=0.01):
    """Box rests on the plane, then slides at v0. Returns the fitted deceleration."""
    set_dampratio(1.0, friction)
    mujoco.mj_resetData(model, data)
    for _ in range(4000):                      # 20 s to settle onto the plane
        mujoco.mj_step(model, data)
    data.qvel[:] = 0
    data.qvel[0] = v0
    t, vx = [], []
    while data.qvel[0] > 0.2 * v0:             # fit only while clearly sliding
        mujoco.mj_step(model, data)
        t.append(data.time)
        vx.append(data.qvel[0])
    return -np.polyfit(t, vx, 1)[0]


# --- (a) restitution against damping ratio ------------------------------------
dampratios = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
impact_speeds = [0.01, 0.02, 0.05]             # m/s, typical landing speeds
e_measured = {v: np.array([drop_test(z, v) for z in dampratios]) for v in impact_speeds}

print("zeta   push-only e   textbook e   measured at " + "  ".join(f"{v*100:.0f} cm/s" for v in impact_speeds))
for k, z in enumerate(dampratios):
    textbook = np.exp(-np.pi * z / np.sqrt(1 - z**2))
    print(f"{z:4.2f}     {restitution(z):.3f}        {textbook:.3f}            "
          + "      ".join(f"{e_measured[v][k]:.3f}" for v in impact_speeds))
worst = max(np.max(np.abs(e_measured[v] - restitution(dampratios))) for v in impact_speeds)
print(f"largest |measured - push-only prediction| = {worst:.3f}")

# --- (b) friction deceleration against mu --------------------------------------
frictions = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
decel = np.array([slide_test(mu) for mu in frictions])
print("\nmu    measured deceleration / (mu g)")
for mu, a in zip(frictions, decel):
    print(f"{mu:.1f}   {a / (mu * G_SURFACE):.3f}")

# --- Figure ---------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
z_fine = np.linspace(0.005, 0.95, 200)
ax1.plot(z_fine, restitution(z_fine), "k-", lw=1, label="push-only spring-damper")
ax1.plot(z_fine, np.exp(-np.pi * z_fine / np.sqrt(1 - z_fine**2)), "k:", lw=1,
         label=r"textbook $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$")
for v, marker in zip(impact_speeds, "os^"):
    ax1.plot(dampratios, e_measured[v], marker, ms=4, fillstyle="none", label=f"MuJoCo, {v*100:.0f} cm/s")
ax1.set(xlabel=r"damping ratio $\zeta$", ylabel="restitution $e$", title="(a) drop tests")
ax1.legend(fontsize=6.5)
ax2.plot([0, 1], [0, G_SURFACE * 1e5], "k-", lw=1, label=r"Coulomb: $\mu g$")
ax2.plot(frictions, decel * 1e5, "o", ms=4, fillstyle="none", label="MuJoCo")
ax2.set(xlabel=r"friction coefficient $\mu$", ylabel=r"deceleration [$10^{-5}$ m/s$^2$]",
        title="(b) slide tests")
ax2.legend(fontsize=7)
for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
fig.savefig("fig_contact.png", dpi=200)
print("wrote fig_contact.png")
