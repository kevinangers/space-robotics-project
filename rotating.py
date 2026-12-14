"""
Step 4: dynamics in the asteroid-fixed (rotating) frame.

We simulate in a frame that spins with the asteroid, so the asteroid mesh stays still in
MuJoCo. The price is two fictitious accelerations on the rover:
    a_fict = -2 w x v  -  w x (w x r)
             Coriolis     centrifugal
where w is the asteroid's spin vector and r, v are the rover's position and velocity in
the rotating frame. We assume a constant spin about the body z-axis (no Euler term,
-dw/dt x r, because dw/dt = 0).

Assumption: the frame's rotation is ignored for the rover's attitude dynamics, because the
spin (~4e-4 rad/s) is much slower than the rover's tumble rates.

Conserved quantity: in a uniformly rotating frame, energy is not conserved, but the
Jacobi integral is:
    J = 1/2 |v|^2 + U(r) - 1/2 |w x r|^2
"""
import numpy as np

BENNU_PERIOD = 4.296 * 3600                                  # s (Lauretta et al. 2019)
BENNU_OMEGA = np.array([0.0, 0.0, 2 * np.pi / BENNU_PERIOD])  # rad/s, about body z


def _cross(a, b):
    """np.cross, with a fast path for two (3,) arrays (called every simulation step)."""
    if getattr(a, "shape", None) == (3,) and getattr(b, "shape", None) == (3,):
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))
    return np.cross(a, b)


def fictitious_accel(r, v, omega):
    """Coriolis + centrifugal acceleration in the rotating frame [m/s^2]."""
    return -2 * _cross(omega, v) - _cross(omega, _cross(omega, r))


def jacobi(r, v, gravity, omega):
    """Jacobi integral per unit mass [m^2/s^2]. Works on (3,) or (N, 3) arrays."""
    w_x_r = np.cross(omega, r)
    return 0.5 * np.sum(v**2, axis=-1) + gravity.potential(r) - 0.5 * np.sum(w_x_r**2, axis=-1)
