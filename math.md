# Modeling math

Equations, definitions, and numbers behind the simulator, in the order they were built.
Notation: $\mathbf r$ is the rover's center-of-mass position, $\mathbf v = \dot{\mathbf r}$,
$r = |\mathbf r|$. Accelerations are per unit mass unless stated.

---

## Step 3: ballistic flight validation (inertial frame, spherical body)

### Equations of motion

A uniform sphere's exterior field is exactly that of a point mass at its center (shell
theorem), so the reference body uses

$$
\ddot{\mathbf r} = \mathbf a_g(\mathbf r) = -\frac{GM}{r^3}\,\mathbf r,
\qquad
U(\mathbf r) = -\frac{GM}{r},
\qquad
\mathbf a_g = -\nabla U .
$$

| Quantity | Value | Source |
|---|---|---|
| $G$ | $6.674\times10^{-11}\ \mathrm{m^3\,kg^{-1}\,s^{-2}}$ | |
| $M$ (Bennu) | $7.329\times10^{10}$ kg | Scheeres et al. 2019 |
| $GM$ | $4.891\ \mathrm{m^3/s^2}$ (paper: 4.892) | |
| Sphere radius (validation scene) | 160 m | `scene.xml` |

### Applying gravity in MuJoCo

MuJoCo's own gravity is off (`gravity="0 0 0"`). Before every step we write the force
on the rover's center of mass:

$$
\mathbf F_k = m\,\mathbf a_g(\mathbf r_k) \;\to\; \texttt{data.xfrc\_applied[rover, 0:3]} .
$$

The rover's body origin is placed at its center of mass, so `qpos[0:3]` is $\mathbf r$
and `qvel[0:3]` is $\mathbf v$, both in the world frame (the angular velocity
`qvel[3:6]` is in the body frame).

### Integrator

MuJoCo's `Euler` integrator is **semi-implicit (symplectic) Euler**:

$$
\mathbf v_{k+1} = \mathbf v_k + \Delta t\,\mathbf a(\mathbf r_k),
\qquad
\mathbf r_{k+1} = \mathbf r_k + \Delta t\,\mathbf v_{k+1}.
$$

- **First order:** global position error $\propto \Delta t$.
- **Symplectic** for position-only forces such as gravity: the energy error stays
  bounded, of order $\Delta t$, and does not drift over time.

### Reference solution

`scipy.integrate.solve_ivp`, method DOP853 (an 8th-order explicit Runge–Kutta method;
Hairer, Nørsett & Wanner), on the state $\mathbf y = [\mathbf r, \mathbf v]$:

$$
\dot{\mathbf y} = \begin{bmatrix} \mathbf v \\ \mathbf a_g(\mathbf r) \end{bmatrix},
\qquad \text{rtol} = \text{atol} = 10^{-12}.
$$

The reference is evaluated at the simulator's exact sample times, using dense output.

### Error metrics

$$
e_r(t) = \lVert \mathbf r_\text{sim}(t) - \mathbf r_\text{ref}(t) \rVert,
\qquad
e_E(t) = \frac{|E(t) - E_0|}{|E_0|},
\qquad
E = \tfrac12|\mathbf v|^2 + U(\mathbf r).
$$

Convergence order $p$ comes from fitting $e_r \approx C\,\Delta t^{\,p}$, i.e. the slope
of $\log e_r$ against $\log \Delta t$.

### Initial condition (why it never touches the surface)

$\mathbf r_0 = (200, 0, 0)$ m and $\mathbf v_0 = (0, 0.17, 0.03)$ m/s, so
$|\mathbf v_0| = 0.173$ m/s.

- Circular speed: $v_c = \sqrt{GM/r_0} = 0.156$ m/s. Escape speed:
  $v_\text{esc} = \sqrt{2GM/r_0} = 0.221$ m/s.
- $\mathbf v_0 \perp \mathbf r_0$, so $\mathbf r_0$ is an apsis. Because
  $v_c < |\mathbf v_0| < v_\text{esc}$, it is the **periapsis** of a bound ellipse, so
  $r(t) \ge 200\ \text{m} > 160$ m always.
- Vis-viva gives the semi-major axis
  $a = \left(\frac{2}{r_0} - \frac{v_0^2}{GM}\right)^{-1} \approx 256$ m. The period is
  $T = 2\pi\sqrt{a^3/GM} \approx 3.2$ h, so the 1 h test covers about a third of an orbit.

### Results (1 h flight)

| $\Delta t$ | max $e_r$ | max $e_E$ |
|---|---|---|
| 0.10 s | 2.9 cm | $1.5\times10^{-5}$ |
| 0.05 s | 1.5 cm | $7.2\times10^{-6}$ |
| 0.02 s | 5.8 mm | $2.9\times10^{-6}$ |
| 0.01 s | 2.9 mm | $1.5\times10^{-6}$ |

- Observed order $p = 1.00$.
- The reference's own energy drift is $9\times10^{-12}$.
- The energy error rises and falls within the run instead of drifting, as expected for a
  symplectic integrator.

---

## Step 4: rotating frame and irregular gravity (Bennu)

### 4.1 Rotating-frame equations of motion

We simulate in the **asteroid-fixed frame**, so the mesh stays still in MuJoCo. Let
$\boldsymbol\omega$ be the spin vector. For any vector, the transport theorem gives
$\left.\frac{d}{dt}\right|_I = \left.\frac{d}{dt}\right|_B + \boldsymbol\omega\times$.
Applying it twice:

$$
\ddot{\mathbf r}_I = \ddot{\mathbf r}
+ 2\,\boldsymbol\omega\times\dot{\mathbf r}
+ \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)
+ \dot{\boldsymbol\omega}\times\mathbf r .
$$

With $\ddot{\mathbf r}_I = \mathbf a_g(\mathbf r)$ and a constant spin
($\dot{\boldsymbol\omega} = 0$, so there is no Euler term):

$$
\boxed{\;
\ddot{\mathbf r} = \mathbf a_g(\mathbf r)
\;\underbrace{-\,2\,\boldsymbol\omega\times\mathbf v}_{\text{Coriolis}}
\;\underbrace{-\,\boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)}_{\text{centrifugal}}
\;}
$$

This is the force applied each step: $\mathbf F = m\,[\mathbf a_g - 2\boldsymbol\omega\times\mathbf v - \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)]$
(`rotating.fictitious_accel`). The integrator evaluates Coriolis with the current
velocity $\mathbf v_k$.

| Quantity | Value | Source |
|---|---|---|
| Rotation period $P$ | 4.296 h | Lauretta et al. 2019 |
| $\boldsymbol\omega$ | $(0, 0, 2\pi/P) = (0, 0, 4.063\times10^{-4})$ rad/s | spin about body $z$ |

**Why rotation matters on Bennu** (order-of-magnitude numbers):

| Effect | Formula | Value |
|---|---|---|
| Surface gravity (pole, polyhedron) | $\lvert\mathbf a_g\rvert$ | $7.0\times10^{-5}\ \mathrm{m/s^2}$ |
| Centrifugal at the equator ($\rho \approx 280$ m) | $\omega^2\rho$ | $4.6\times10^{-5}\ \mathrm{m/s^2}$, about 2/3 of gravity |
| Coriolis at hop speed $v = 0.1$ m/s | $2\omega v$ | $8.1\times10^{-5}\ \mathrm{m/s^2}$, same order as gravity |
| Surface speed due to spin | $\omega R$ | about 0.11 m/s, larger than typical hop speeds |
| Synchronous radius | $(GM/\omega^2)^{1/3}$ | about 310 m, just above the surface (max radius 288 m) |

### 4.2 Effective potential and the Jacobi integral

Centrifugal acceleration is a gradient:
$-\boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r) = \nabla\!\left(\tfrac12|\boldsymbol\omega\times\mathbf r|^2\right)$.
Define the **effective (amended) potential**

$$
\Phi(\mathbf r) = U(\mathbf r) - \tfrac12|\boldsymbol\omega\times\mathbf r|^2
\quad\Rightarrow\quad
\ddot{\mathbf r} = -\nabla\Phi - 2\,\boldsymbol\omega\times\mathbf v .
$$

**Jacobi integral:**

$$
\boxed{\;J = \tfrac12|\mathbf v|^2 + U(\mathbf r) - \tfrac12|\boldsymbol\omega\times\mathbf r|^2
= \tfrac12|\mathbf v|^2 + \Phi(\mathbf r)\;}
$$

It is conserved because the Coriolis force does no work:

$$
\dot J = \mathbf v\cdot\ddot{\mathbf r} + \nabla\Phi\cdot\mathbf v
= \mathbf v\cdot(-2\,\boldsymbol\omega\times\mathbf v) = 0 .
$$

**Plain energy is NOT conserved** in the rotating frame:
$\frac{d}{dt}\left(\tfrac12|\mathbf v|^2 + U\right) = \mathbf v\cdot\nabla\!\left(\tfrac12|\boldsymbol\omega\times\mathbf r|^2\right) \neq 0$.
In the run it changed by about 250% of its initial value.

**Physical meaning.** With the inertial velocity $\mathbf v_I = \mathbf v + \boldsymbol\omega\times\mathbf r$
and angular momentum $\mathbf h_I = \mathbf r\times\mathbf v_I$,

$$
J = E_I - \boldsymbol\omega\cdot\mathbf h_I ,
$$

i.e. inertial energy minus spin times angular momentum. This is conserved because the
gravity field is fixed in the rotating frame.

**Effective gravity and effective slope.** A rover at rest on the surface feels
$\mathbf g_\text{eff} = \mathbf a_g - \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r) = -\nabla\Phi$.
The slope it experiences is the angle between $-\mathbf g_\text{eff}$ and the surface normal:

$$
\beta = \arccos\!\left(\frac{-\mathbf g_\text{eff}\cdot\hat{\mathbf n}}{|\mathbf g_\text{eff}|}\right),
\qquad \text{a block slides if } \tan\beta > \mu .
$$

On a rotating sphere this is $\tan\beta = \dfrac{\omega^2 R\sin\phi\cos\phi}{g - \omega^2R\cos^2\phi}$
at latitude $\phi$, pointing toward the equator. Values at the step 8 launch site (30° N):

| | Bennu, non-rotating | Bennu, rotating | Sphere, rotating |
|---|---|---|---|
| $\beta$ | 4.3° | **24.2°** | 20.9° |
| $\lvert\mathbf g_\text{eff}\rvert$ | $7.4\times10^{-5}$ | $4.7\times10^{-5}$ | $5.0\times10^{-5}$ m/s² |

Effective slopes on Bennu drop to about 5° near 5° latitude, so loose material (or a rover)
migrates toward the equator. This is consistent with Bennu's equatorial ridge.

**Useful later (escape / reachability, step 5).** Since $\tfrac12|\mathbf v|^2 \ge 0$, the
rover can only reach points where $\Phi(\mathbf r) \le J$. The boundary $\Phi(\mathbf r) = J$
is the *zero-velocity surface*.

### 4.3 Polyhedron gravity (Werner & Scheeres)

Bennu is modeled as a closed triangle mesh with **constant density**
$\sigma = M/V$. The gravity is the exact volume integral over that shape, rewritten as
sums over edges and faces with the divergence theorem.

**Geometry (precomputed once):**
- Face $f$, outward unit normal $\hat{\mathbf n}_f$. The vertices must be counter-clockwise
  seen from outside; this is checked by requiring $V > 0$.
- Face dyad: $\mathbf F_f = \hat{\mathbf n}_f\hat{\mathbf n}_f^{\mathsf T}$.
- For each edge $i\to j$ of face $A$, the in-plane edge normal is
  $\hat{\mathbf n}^{A}_{e} = \dfrac{(\mathbf v_j - \mathbf v_i)\times\hat{\mathbf n}_A}{\lVert\cdot\rVert}$.
  It lies in face $A$'s plane, is perpendicular to the edge, and points away from the face.
- Edge dyad, from the two faces $A$, $B$ sharing edge $e$:
  $\mathbf E_e = \hat{\mathbf n}_A\hat{\mathbf n}^{A\,\mathsf T}_{e} + \hat{\mathbf n}_B\hat{\mathbf n}^{B\,\mathsf T}_{e}$.
- Volume: $V = \tfrac16\sum_f \mathbf v_1\cdot(\mathbf v_2\times\mathbf v_3)$.
  Center of mass: $\mathbf c = \dfrac{1}{24V}\sum_f(\mathbf v_1+\mathbf v_2+\mathbf v_3)\,[\mathbf v_1\cdot(\mathbf v_2\times\mathbf v_3)]$.

**Per field point $\mathbf x$** (with $\mathbf r_k = \mathbf v_k - \mathbf x$ and $r_k = |\mathbf r_k|$):

Edge factor, for edge $(i, j)$ of length $e_{ij}$:

$$
L_e = \ln\frac{r_i + r_j + e_{ij}}{r_i + r_j - e_{ij}}
$$

Signed solid angle of face $f$ with vertices $1, 2, 3$ (Van Oosterom & Strackee 1983):

$$
\omega_f = 2\,\mathrm{atan2}\!\Big(\mathbf r_1\cdot(\mathbf r_2\times\mathbf r_3),\;
r_1r_2r_3 + r_1(\mathbf r_2\cdot\mathbf r_3) + r_2(\mathbf r_3\cdot\mathbf r_1) + r_3(\mathbf r_1\cdot\mathbf r_2)\Big)
$$

Here $\mathbf r_e$ is the vector from $\mathbf x$ to any point on edge $e$, and
$\mathbf r_f$ the vector from $\mathbf x$ to any point on face $f$ (a vertex is used).

**Potential and acceleration** (Werner & Scheeres use a positive potential
$U_\text{WS} = G\sigma\!\int dV/|\mathbf r|$ with $\mathbf a = +\nabla U_\text{WS}$):

$$
U_\text{WS} = \tfrac12 G\sigma\sum_{e} L_e\,\mathbf r_e^{\mathsf T}\mathbf E_e\mathbf r_e
\;-\; \tfrac12 G\sigma\sum_{f}\omega_f\,\mathbf r_f^{\mathsf T}\mathbf F_f\mathbf r_f
$$

$$
\mathbf a_g = \nabla U_\text{WS} = -G\sigma\sum_{e} L_e\,\mathbf E_e\mathbf r_e
\;+\; G\sigma\sum_{f}\omega_f\,\mathbf F_f\mathbf r_f
$$

The code returns $U = -U_\text{WS}$ so that $\mathbf a_g = -\nabla U$, the same
convention as the point mass. It never forms the $3\times3$ dyads, because
$\mathbf E_e\mathbf r = \hat{\mathbf n}_A(\hat{\mathbf n}^A_e\cdot\mathbf r) + \hat{\mathbf n}_B(\hat{\mathbf n}^B_e\cdot\mathbf r)$
and $\mathbf F_f\mathbf r = \hat{\mathbf n}_f(\hat{\mathbf n}_f\cdot\mathbf r)$.

**Inside test (W&S Eq. 8; the sum is over faces):**

$$
\sum_f \omega_f = \begin{cases} 4\pi & \mathbf x \text{ inside} \\ 0 & \mathbf x \text{ outside}\end{cases}
\qquad\text{(equivalently } \nabla^2 U_\text{WS} = -G\sigma\textstyle\sum_f\omega_f\text{)}.
$$

**Cost:** $O(N_\text{faces} + N_\text{edges})$ per evaluation. A closed triangle mesh has
$N_\text{edges} = \tfrac32 N_\text{faces}$.

**Validation of the implementation** (`python gravity.py`, a 2 m cube):

| Check | Result |
|---|---|
| vs. direct volume integration (Gauss–Legendre, $60^3$ points) | $\sim10^{-14}$ relative error |
| vs. point mass far away | $8\times10^{-5}$ at 10 m, $8\times10^{-9}$ at 100 m |
| $\mathbf a = -\nabla U$ (finite difference) | $8\times10^{-11}$ |
| inside test, 1 cm inside / outside the surface | correct |

**Bennu mesh and decimation** (`make_bennu_mesh.py`):

| Mesh | Faces | ms per call | Volume change | Max (mean) gravity change, 1 m above the surface |
|---|---|---|---|---|
| Original STL | 49 152 | 6.8 | — | reference |
| **Used** | **3 000** | **0.38** | −0.08% | 0.75% (0.2%) |

- Density $\sigma = M/V = 7.329\times10^{10} / 7.08\times10^{7} = 1035\ \mathrm{kg/m^3}$.
  The STL's volume is about 15% larger than the published 0.0615 km³, so the source paper's
  1260 kg/m³ (Chesley et al. 2014, with the smaller Nolan 2013 shape) would overstate the
  mass for this mesh.
- The same 3 000-face mesh is used for gravity and for MuJoCo collision.
- Gravity at the north pole: $7.03\times10^{-5}\ \mathrm{m/s^2}$, 15% stronger than a point
  mass at the same distance.

### 4.4 Validation test

Bennu polyhedron plus rotation, rover in flight for 1 h, never touching the surface:
$\mathbf r_0 = (350, 0, 150)$ m, $\mathbf v_0 = (0, 0.05, 0.04)$ m/s (rotating frame), and
the closest approach is 381 m from the center (the surface reaches at most 288 m). The
reference is DOP853 on the full rotating-frame equations, with
$\dot{\mathbf y} = [\mathbf v,\; \mathbf a_g - 2\boldsymbol\omega\times\mathbf v - \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)]$.

Metric: $e_J(t) = |J(t) - J_0| / |J_0|$.

| $\Delta t$ | max $e_r$ | max $e_J$ |
|---|---|---|
| 0.10 s | 2.9 cm | $2.9\times10^{-5}$ |
| 0.05 s | 1.5 cm | $1.5\times10^{-5}$ |
| 0.02 s | 5.8 mm | $5.9\times10^{-6}$ |

- Observed order $p = 1.00$. The reference holds $J$ to $5\times10^{-12}$.
- **Why $e_J$ grows instead of staying bounded** (unlike $e_E$ in step 3): the Coriolis
  force depends on velocity and is evaluated explicitly at $\mathbf v_k$, so the scheme is no
  longer symplectic. The error is still first order in $\Delta t$ and small.

---

## Step 5: hop simulation and outcome classification (`hop.py`)

### Launch
- **Site:** the point where the ray from the center at latitude $\phi$, longitude $\lambda$
  leaves the collision surface (the convex hull). The hull is stored as facet planes
  $\hat{\mathbf n}_k\cdot\mathbf x + d_k \le 0$, so along $\mathbf x = t\hat{\mathbf u}$ the
  exit point is $t^* = \min_{k:\,\hat{\mathbf n}_k\cdot\hat{\mathbf u}>0} \dfrac{-d_k}{\hat{\mathbf n}_k\cdot\hat{\mathbf u}}$,
  and the local normal $\hat{\mathbf n}$ is that facet's normal.
- **Launch velocity**, relative to the rotating surface, with elevation $\epsilon$ above the
  local horizontal and azimuth $\alpha$ from local east:
  $\mathbf v_0 = s\,[\cos\epsilon(\cos\alpha\,\hat{\mathbf e} + \sin\alpha\,\hat{\mathbf n}_\text{north}) + \sin\epsilon\,\hat{\mathbf n}]$,
  where $\hat{\mathbf e} = \hat{\mathbf z}\times\hat{\mathbf n}/\lVert\cdot\rVert$.
  The rover center starts 0.1 m above the surface (the box half-diagonal is 0.087 m).
- **East is the direction the surface moves** (prograde). An eastward hop's inertial speed
  is $s\cos\epsilon + \omega\rho$, where $\omega\rho \approx 0.09$ m/s at 30° latitude. That is
  why a 5 cm/s hop can fly for an hour and land 138 m away, while circular orbital speed at
  the surface is $\sqrt{GM/r}\approx0.14$ m/s.

### Clearance (distance above the collision surface)
$h(\mathbf x) = \max_k(\hat{\mathbf n}_k\cdot\mathbf x + d_k)$. For a convex surface this is
a **lower bound** on the true distance, exact near a facet, so it is safe for choosing
the timestep.

### Outcome definitions
| Event | Criterion |
|---|---|
| Touchdown / bounce | contact, after a flight whose peak clearance exceeded 0.2 m (resting clearance is 0.05–0.09 m). Not based on time: a 1 mm/s hop lasts $2v/g \approx 28$ s on Bennu. |
| Settled | speed $< 10^{-3}$ m/s for 20 s **while in contact**. At the top of a steep hop, speed stays below that threshold for about 30 s, so contact is required. |
| Escaped | $r > 1$ km **and** inertial energy $E_I = \tfrac12|\mathbf v + \boldsymbol\omega\times\mathbf r|^2 + U(\mathbf r) > 0$ (unbound) |
| Timeout | none of the above within 4 h |

Escape uses the **inertial** energy, not $J$: far from the body the field is nearly a point
mass, and $E_I > 0$ means a hyperbolic (unbound) orbit.

### Numerical choices
- **Timestep:** $\Delta t = 0.1$ s when $h > 1$ m, and 5 ms near the surface. The contact time
  constant (0.02 s) must be at least $2\Delta t$ (MuJoCo guideline). Step 3 showed 0.1 s
  gives about 3 cm of error per hour of flight.
- **Gravity reuse:** gravity is re-evaluated only after the rover moves 0.1 m. The field
  gradient is about $2g/R \approx 6\times10^{-7}\ \mathrm{s^{-2}}$, so the error is about
  $6\times10^{-8}\ \mathrm{m/s^2}$ (0.1% of $g$), below the 0.75% from mesh decimation. This
  cut runtime about 6× (a full bounce-and-settle hop takes about 45 s).
- **Contact parameters** are set on both the rover and the asteroid geoms, so MuJoCo's
  mixing of the two geoms' values leaves them unchanged. See step 6.

---

## Step 6: contact model and calibration (`hop.py`, `step6_contact.py`)

### Contact law
Each contact is a linear spring-damper along the normal, in terms of penetration $x$
(mass-normalized, as MuJoCo uses it):

$$
\ddot x = -\omega^2 x - 2\zeta\omega\,\dot x \quad\text{while in contact},
\qquad
\texttt{solref} = [-k, -b] = [-\omega^2,\, -2\zeta\omega].
$$

- $\omega = 20$ rad/s is fixed, so a contact lasts about $\pi/\omega \approx 0.16$ s, or 32
  steps at $\Delta t$ = 5 ms ($\omega\Delta t = 0.1$). Peak penetration at 5 cm/s is
  $v/\omega = 2.5$ mm, and the resting sag is $g/\omega^2 \approx 2\times10^{-7}$ m.
- `solimp = [0.99, 0.99, ...]` keeps MuJoCo's impedance constant at about 1, so `solref`
  alone sets the dynamics.
- **Why not the default `solref = [timeconst, dampratio]`:** in that form the stiffness is
  $k = 1/(t_c^2\zeta^2)$ (times impedance factors), so it grows as $1/\zeta^2$. For bouncy
  contacts ($\zeta \lesssim 0.15$) the natural frequency $\omega\Delta t \gg 1$ and the
  integration goes unstable. We measured $e > 1$, i.e. energy gain, up to $e = 72$ at
  $\zeta = 0.02$. Fixing $\omega$ and varying only the damping avoids this.

### Restitution of a push-only spring-damper
With $x(0)=0$ and $\dot x(0) = v$, the solution is
$x(t) = \dfrac{v}{\omega_d}e^{-\zeta\omega t}\sin\omega_d t$, with $\omega_d = \omega\sqrt{1-\zeta^2}$.

A contact can only **push**, so the rover separates when the contact force
$kx + b\dot x$ returns to zero, which is slightly before $x = 0$. That happens at

$$
\tan\theta = -\frac{2\zeta\sqrt{1-\zeta^2}}{1-2\zeta^2},\qquad \theta=\omega_d t_s\in\left(0,\pi\right],
\qquad\text{i.e. } \theta = \pi - \mathrm{atan2}\!\left(2\zeta\sqrt{1-\zeta^2},\,1-2\zeta^2\right),
$$

$$
\boxed{\;e = \frac{|\dot x(t_s)|}{v} = e^{-\zeta\theta/\sqrt{1-\zeta^2}}
\left(\frac{\zeta}{\sqrt{1-\zeta^2}}\sin\theta - \cos\theta\right)\;}
$$

- The textbook $e = \exp(-\pi\zeta/\sqrt{1-\zeta^2})$ assumes the damper can pull until
  $x = 0$. It agrees only for small $\zeta$ (e.g. at $\zeta = 0.5$: 0.163 textbook vs. 0.298
  push-only).
- The push-only $e$ never drops below about 0.14, even as $\zeta\to1$.
- To sample a target $e$, invert numerically (`dampratio_for_restitution`, Brent's method).
  For example $e = 0.8 \Rightarrow \zeta = 0.074$, and $e = 0.2 \Rightarrow \zeta = 0.731$.
- $e$ does not depend on impact speed or mass, as expected for a linear law.

### Friction
Coulomb sliding friction, $|\mathbf F_t| \le \mu |F_n|$, with `condim = 3` (MuJoCo's
default pyramidal cone). A box sliding on flat ground decelerates at $\mu g$, so the
stopping distance is $v_0^2/(2\mu g)$, which is meters for cm/s speeds on Bennu.

### Calibration results (flat plane, $g = 7\times10^{-5}$, box translation-only)
- **Restitution:** MuJoCo is within 0.025 of the push-only prediction for all
  $\zeta \in [0.02, 0.9]$, and identical at 1, 2 and 5 cm/s impact speeds. It is slightly
  low at mid $\zeta$ because of time discretization; the gap shrinks with smaller $\Delta t$.
- **Friction:** measured deceleration is 0.97–1.00 of $\mu g$ for $\mu \in [0.1, 0.9]$.
- **Why translation-only:** with rotation free, friction tips a sliding box onto its leading
  edge. A lifted corner on Bennu stays up for a long time (a 1 mm/s lift lasts about 28 s),
  so the average normal force, and therefore the friction, drops: measured 0.73 $\mu g$ at
  $\mu = 0.9$. That is real rigid-body behavior and stays in the hop experiments; the
  calibration isolates the contact law itself.

---

## Modeling assumptions (for the report)

1. **Constant density** inside the shape model, using $\sigma = M/V$.
2. **Constant spin about the body $z$ axis**, which is the maximum-inertia axis to within
   about 6°. There is no precession or nutation, and so no Euler term.
3. **Rotation is about the mesh origin.** The polyhedron's center of mass is 0.24 m from it
   (negligible against 250 m).
4. **The frame's rotation is ignored for the rover's attitude.** Fictitious forces are
   applied at the center of mass only; there are no fictitious torques. This is justified
   because $\omega \approx 4\times10^{-4}$ rad/s, far below the rover's tumble rates.
5. **Only Bennu's gravity is included.** Solar gravity, solar radiation pressure, and tides
   are neglected (all are tiny over a single hop).
6. **Shape:** a 3 000-face decimation of the STL (gravity within 0.75%).
7. **Collision uses the convex hull** of that mesh (MuJoCo's mesh collision). The hull is at
   most 7.9 m above the true surface, with 1.0% extra volume; crater floors are filled in.

## References to cite

- R. A. Werner & D. J. Scheeres, "Exterior gravitation of a polyhedron derived and compared
  with harmonic and mascon gravitation representations of asteroid 4769 Castalia,"
  *Celest. Mech. Dyn. Astron.* 65, 1996/97. Check which year your source uses.
- D. J. Scheeres et al., "The dynamic geophysical environment of (101955) Bennu based on
  OSIRIS-REx measurements," *Nature Astronomy* 3, 2019: $GM$.
- D. S. Lauretta et al., "The unexpected surface of asteroid (101955) Bennu," *Nature* 568,
  2019: rotation period and volume.
- A. Van Oosterom & J. Strackee, "The solid angle of a plane triangle," *IEEE Trans. Biomed.
  Eng.* 30(2), 1983.
- E. Hairer, S. P. Nørsett & G. Wanner, *Solving Ordinary Differential Equations I*, Springer,
  1993: DOP853.
- X. Li et al. 2020, *Adv. Space Res.* 65(11): hopping-rover dynamics (your primary
  reference).
