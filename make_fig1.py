"""
Figure 1: combined flight validation, from the results saved by
    step3_validation.py  (sphere, inertial frame, point-mass gravity)  -> exp1a_results.npz
    step4_rotating.py    (Bennu, rotating frame, polyhedron gravity)  -> exp1b_results.npz

  (a) position error vs. a DOP853 reference, both tests (color = timestep)
  (b) relative drift |Q - Q0| / |Q0| of each test's conserved quantity: energy for the
      sphere, the Jacobi integral for rotating Bennu; plus Bennu's plain energy, which is
      NOT conserved in a rotating frame
Line style = test (dashed: sphere, inertial; solid: Bennu, rotating); color = timestep.

    python make_fig1.py          writes fig1_combined.png
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

a = np.load("exp1a_results.npz")      # sphere, inertial
b = np.load("exp1b_results.npz")      # Bennu, rotating
DTS = [0.1, 0.05, 0.02]                # timesteps run in both tests
COLORS = {0.1: "C0", 0.05: "C1", 0.02: "C2"}


def rows(results, dt):
    return int(np.argmin(np.abs(results["dts"] - dt)))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
for dt in DTS:
    c = COLORS[dt]
    ta, tb = a["t"][1:] / 60, b["t"][1:] / 60
    ax1.semilogy(ta, a["pos_err"][rows(a, dt)][1:], "--", color=c, lw=1.1)
    ax1.semilogy(tb, b["pos_err"][rows(b, dt)][1:], "-", color=c, lw=1.1)
    ax2.semilogy(ta, a["energy_err"][rows(a, dt)][1:], "--", color=c, lw=1.1)
    ax2.semilogy(tb, b["jacobi_err"][rows(b, dt)][1:], "-", color=c, lw=1.1)
ax2.semilogy(b["t"][1:] / 60, b["energy_change"][rows(b, 0.02)][1:], "k:", lw=1.3)

ax1.set(xlabel="time [min]", ylabel="position error [m]", title="(a) vs. reference solution")
ax2.set(xlabel="time [min]", ylabel=r"relative drift $|Q - Q_0|\,/\,|Q_0|$", title="(b) conserved quantity")
ax2.set_ylim(1e-13, 10)                  # empty space at the bottom for the legend

# Legends: panel (a) explains colors (timestep) and line styles (test); panel (b) says
# which quantity each line style is.
ax1.legend([Line2D([], [], color=COLORS[dt]) for dt in DTS]
           + [Line2D([], [], color="gray", ls="--"), Line2D([], [], color="gray", ls="-")],
           [f"dt = {dt} s" for dt in DTS] + ["sphere, inertial", "Bennu, rotating"],
           fontsize=6.5, loc="lower right", ncol=2)
ax2.legend([Line2D([], [], color="gray", ls="--"), Line2D([], [], color="gray", ls="-"),
            Line2D([], [], color="k", ls=":")],
           ["sphere, inertial: energy $E$", "Bennu, rotating: Jacobi $J$",
            "Bennu, rotating: energy $E$"],
           fontsize=6.5, loc="lower right")
for ax in (ax1, ax2):
    ax.grid(True, which="major", alpha=0.3)
fig.savefig("fig1_combined.png", dpi=200)
print("wrote fig1_combined.png")
