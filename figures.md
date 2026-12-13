# Figures

For each figure: the experiment that was run, what is plotted, what was expected, what
was observed, and the conclusions. Math and symbols follow `math.md`.

---

## Figure 1a: ballistic flight validation (inertial frame, sphere)

**File:** `fig1_validation.png`  **Script:** `python step3_validation.py` (about 4 s)

### Experiment
- **Question:** does MuJoCo, driven by gravity we apply ourselves through
  `xfrc_applied`, integrate a ballistic trajectory correctly?
- **Body:** a non-rotating sphere (R = 160 m, `scene.xml`) with Bennu's mass,
  $M = 7.329\times10^{10}$ kg. Its exterior field is exactly a point mass,
  $\mathbf a_g = -GM\,\mathbf r/r^3$.
- **Rover:** the 1 kg, 10 cm box, as a free body.
- **Flight:** starts at $\mathbf r_0 = (200, 0, 0)$ m with $\mathbf v_0 = (0, 0.17, 0.03)$ m/s
  (between circular and escape speed, at periapsis), so the rover follows a bound orbit that
  never comes closer than 200 m to the center. It flies for 1 h with no contact; the script
  asserts `ncon == 0` at every step.
- **Timesteps:** the same flight is repeated with $\Delta t$ = 0.1, 0.05, 0.02, 0.01 s.
- **Reference:** `solve_ivp` (DOP853, rtol = atol = $10^{-12}$) on the same equation,
  evaluated at the simulator's exact sample times. Its own energy drift is $9\times10^{-12}$,
  so it is effectively exact here.

### What is plotted
- **(a)** Position error $\lVert\mathbf r_\text{sim}(t) - \mathbf r_\text{ref}(t)\rVert$ in
  meters against time in minutes, on a log scale, one line per $\Delta t$.
- **(b)** Relative energy error $|E(t) - E_0| / |E_0|$ with $E = \tfrac12|\mathbf v|^2 - GM/r$,
  against time, log scale, one line per $\Delta t$.

### Expected result
- MuJoCo's `Euler` integrator is semi-implicit (symplectic) Euler, which is **first order**.
  Halving $\Delta t$ should halve the position error, so the lines should be evenly spaced on
  the log axis.
- Because it is symplectic and gravity depends only on position, the **energy error should
  stay bounded**, of order $\Delta t$, and not grow steadily.

### Observed result
| $\Delta t$ | max position error | max relative energy error |
|---|---|---|
| 0.10 s | 2.9 cm | $1.5\times10^{-5}$ |
| 0.05 s | 1.5 cm | $7.2\times10^{-6}$ |
| 0.02 s | 5.8 mm | $2.9\times10^{-6}$ |
| 0.01 s | 2.9 mm | $1.5\times10^{-6}$ |

- The fitted convergence order is $p = 1.00$; both errors scale exactly with $\Delta t$.
- Position error grows over time, as it does for any integrator (small phase errors
  accumulate along the orbit).
- The energy error rises, peaks at about 25 min, and **comes back down**. It oscillates with
  the orbit instead of drifting, which is the expected symplectic behavior.

### Conclusions
1. Applying gravity through `xfrc_applied` before each `mj_step` is correct: the simulator
   converges to the exact solution at the expected rate.
2. Energy is conserved to $10^{-6}$–$10^{-5}$ with no drift, which answers the course's
   suggested "conservation of energy" fidelity test.
3. **Practical:** even $\Delta t$ = 0.1 s gives only about 3 cm of error after an hour, which
   is small next to a 10 cm rover. That justifies a large timestep during flight and a small
   one only near contact (step 7).

### Draft caption
> **Fig. 1a.** Ballistic flight validation around a spherical, non-rotating body with
> Bennu's mass. (a) Position error of the MuJoCo trajectory against a high-accuracy reference
> (DOP853, tolerance $10^{-12}$) for four timesteps; the error scales linearly with
> $\Delta t$ (observed order 1.00). (b) Relative energy error stays bounded below
> $1.5\times10^{-5}$ with no long-term drift, as expected for a symplectic integrator.

---

## Figure 1b: rotating-frame validation (Bennu polyhedron gravity + spin)

**File:** `fig1b_rotating.png`  **Script:** `python step4_rotating.py` (about 2 min)

### Experiment
- **Question:** with all of the dynamics model switched on (irregular gravity, Coriolis,
  centrifugal), is the trajectory still correct, and is the right conserved quantity
  conserved?
- **Body:** Bennu, as polyhedron gravity on the 3 000-face mesh (the same mesh MuJoCo
  collides with), with density $\sigma = 1035\ \mathrm{kg/m^3}$, spinning at
  $\omega = 4.063\times10^{-4}$ rad/s (period 4.296 h) about the body $z$ axis.
- **Frame:** asteroid-fixed. Each step the applied force is
  $m[\mathbf a_g(\mathbf r) - 2\boldsymbol\omega\times\mathbf v - \boldsymbol\omega\times(\boldsymbol\omega\times\mathbf r)]$.
- **Flight:** starts at $\mathbf r_0 = (350, 0, 150)$ m with $\mathbf v_0 = (0, 0.05, 0.04)$ m/s
  and flies for 1 h. The rover stays between 381 m and 706 m from the center (Bennu's
  surface reaches at most 288 m), so there is no contact.
- **Timesteps:** 0.1, 0.05, 0.02 s. The 0.01 s run was skipped for runtime, at about
  0.4 ms per polyhedron call.
- **Reference:** DOP853 (tolerance $10^{-12}$) on the full rotating-frame equations. It holds
  $J$ constant to $5\times10^{-12}$.

### What is plotted
- **(a)** Position error against the reference, in meters against time, log scale, one line
  per $\Delta t$.
- **(b)** Solid lines: relative change of the Jacobi integral,
  $|J(t) - J_0| / |J_0|$ with $J = \tfrac12|\mathbf v|^2 + U(\mathbf r) - \tfrac12|\boldsymbol\omega\times\mathbf r|^2$,
  one line per $\Delta t$. Dashed black line: the change in **plain energy**
  $\tfrac12|\mathbf v|^2 + U$ for the $\Delta t$ = 0.02 s run, divided by the same $|J_0|$
  for comparison.

### Expected result
- **(a)** First-order convergence again, with error proportional to $\Delta t$.
- **(b)** In a rotating frame, plain energy is **not** conserved: the centrifugal force does
  work as the rover's distance from the spin axis changes. The Jacobi integral **is**
  conserved, because the Coriolis force is always perpendicular to $\mathbf v$ and does no
  work. So $J$ should stay nearly constant (error of order $\Delta t$) while plain energy
  changes by a large amount.
- Unlike Fig. 1a, the $J$ error may grow slowly rather than oscillate. The Coriolis term
  depends on velocity and is evaluated with the previous step's velocity, so the scheme is
  no longer strictly symplectic.

### Observed result
| $\Delta t$ | max position error | max relative Jacobi error |
|---|---|---|
| 0.10 s | 2.9 cm | $2.9\times10^{-5}$ |
| 0.05 s | 1.5 cm | $1.5\times10^{-5}$ |
| 0.02 s | 5.8 mm | $5.9\times10^{-6}$ |

- The fitted convergence order is $p = 1.00$.
- **Plain energy changes by about 250% of its initial value**, while $J$ is constant to $10^{-5}$.
  That is about five orders of magnitude of separation between the two curves.
- The $J$ error is nearly flat for the first about 20 min, then grows slowly. It still
  scales exactly with $\Delta t$.
- Position errors are almost identical to Fig. 1a, even though the force model is much more
  complex.

### Conclusions
1. The rotating-frame implementation (Coriolis, centrifugal, polyhedron gravity) is correct:
   it converges to the reference at first order.
2. The Jacobi integral is the right fidelity check for a rotating asteroid. A naive energy
   check would wrongly suggest the simulator is broken, since energy changes by more than
   100%. **This is a point worth making in the report:** it shows the conservation check was
   adapted to the physics instead of applied blindly.
3. The slow growth of the $J$ error comes from evaluating Coriolis explicitly. It is small
   ($<3\times10^{-5}$ over an hour) and controlled by $\Delta t$.
4. Together with Fig. 1a, this validates every term of the flight dynamics before contact is
   introduced. Results in later figures can then be attributed to physics, not numerical error.

### Draft caption
> **Fig. 1b.** Flight validation in Bennu's rotating frame with polyhedron gravity.
> (a) Position error against a DOP853 reference, first order in $\Delta t$. (b) The Jacobi
> integral $J$ (solid) is conserved to $<3\times10^{-5}$, while plain kinetic + potential
> energy (dashed) changes by about 250%, as expected in a rotating frame.

**Layout tip:** combine 1a and 1b into a single 4-panel Figure 1 (sphere/inertial on the
top or left, Bennu/rotating on the bottom or right) to save space in the 2-page report.

---

## Contact calibration figure

**File:** `fig_contact.png`  **Script:** `python step6_contact.py` (about 2 s)

### Experiment
- **Question:** do MuJoCo's soft contacts behave like the contact law we claim
  (spring-damper restitution plus Coulomb friction), so that restitution $e$ and friction
  $\mu$ can be used as physical knobs in the Monte Carlo?
- **Setup:** the rover box on a flat plane, with uniform gravity
  $g = 7\times10^{-5}\ \mathrm{m/s^2}$ (Bennu's polar surface gravity) and $\Delta t$ = 5 ms
  (the near-surface timestep used in hops). The box can translate but not rotate, so the
  tests isolate the contact law. The contact model is $\texttt{solref} = [-\omega^2, -2\zeta\omega]$
  with $\omega = 20$ rad/s.
- **(a) Drop tests:** the box starts 1 mm above the plane, face down, moving down at
  $v_\text{in}$ = 1, 2 or 5 cm/s. We record $e = v_\text{out}/v_\text{in}$ for 12 damping
  ratios $\zeta \in [0.02, 0.9]$.
- **(b) Slide tests:** the box rests on the plane, then is given 1 cm/s horizontally. We fit
  the deceleration for 6 friction coefficients $\mu \in [0.1, 0.9]$.

### What is plotted
- **(a)** Restitution against damping ratio. Solid line: the push-only spring-damper
  prediction (`hop.restitution`). Dotted line: the textbook $\exp(-\pi\zeta/\sqrt{1-\zeta^2})$.
  Markers: MuJoCo, one marker shape per impact speed.
- **(b)** Deceleration against $\mu$. Line: the Coulomb prediction $\mu g$. Markers: MuJoCo.

### Expected result
- **(a)** A contact can only push, so the rover separates when the spring-damper force reaches
  zero, a bit before the spring relaxes. Restitution should therefore follow the push-only
  curve, lie **above** the textbook curve at large $\zeta$, and **not depend on impact speed**
  (linear law).
- **(b)** Points on the line $\mu g$.

### Observed result
- **(a)** MuJoCo is within 0.025 of the push-only prediction over the whole range. The three
  impact speeds give identical $e$, to 3 decimals. The textbook formula is far off at large
  $\zeta$ (0.163 against a measured 0.275 at $\zeta = 0.5$).
- **(b)** Measured deceleration is 0.97–1.00 of $\mu g$ for every $\mu$.

### Conclusions
1. Restitution and friction are now **calibrated, physically meaningful parameters** rather
   than opaque MuJoCo settings. The Monte Carlo can sample $e$ and $\mu$ directly.
2. Using the correct push-only model matters: the textbook formula would mislabel
   restitution by up to 0.13 at the damped end.
3. **Worth one sentence in the report:** MuJoCo's default `solref` form makes contact
   stiffness grow as $1/\zeta^2$, which went unstable for bouncy contacts (we measured $e$ up
   to 72). Fixing the natural frequency and varying only the damping solved it.
4. Rotation was locked here on purpose. With rotation, friction tips a sliding box and the
   lifted corner stays up for a long time in low gravity, which lowers the effective
   friction. This is a real effect that the hop experiments include.

### Draft caption
> **Fig. X.** Contact calibration on a flat plane under Bennu surface gravity. (a) Measured
> restitution (markers; impact speeds 1–5 cm/s) follows the push-only spring-damper
> prediction (solid) within 0.025 and is independent of impact speed; the textbook formula
> (dotted) ignores that contacts cannot pull. (b) Sliding deceleration matches Coulomb
> friction $\mu g$.

---

## Figure 2: effect of irregular gravity and rotation on a hop

**File:** `fig2_gravity_rotation.png`  **Script:** `python step8_gravity_rotation.py` (about 2 min)

### Experiment
- **Question:** how much do the two effects missing from a "standard" simulator (irregular
  gravity and asteroid rotation) change the outcome of the same hop?
- **Conditions:** {sphere, Bennu} × {non-rotating, rotating}.
  - *Sphere*: Bennu's mass as a point mass, with a sphere collision surface whose radius
    (250.5 m) passes exactly through the launch site.
  - *Bennu*: polyhedron gravity (3 000 faces) and convex-hull collision.
  - *Rotating*: $\omega = 4.063\times10^{-4}$ rad/s about $z$ (Coriolis + centrifugal).
- **Identical in all four runs:**
  - launch site at 30° N, 0° E;
  - launch velocity vector, 2 cm/s at 45° elevation toward local east (computed once from
    Bennu's surface normal);
  - initial attitude;
  - contact $e = 0.5$, $\mu = 0.5$.
- Each run continues until the rover settles (speed $< 1$ mm/s for 20 s while touching the ground).

### What is plotted
- **(a)** Ground track seen from above, in the launch site's local east/north frame (meters).
  ★ marks the launch site, × the first touchdown, ○ the final resting point.
- **(b)** Height above the collision surface against time, for the first flight only.

### Expected result
- **Irregular gravity:** at this site, Bennu's polyhedron gravity differs from the point mass
  by several percent in magnitude and direction, so expect modest changes (roughly 10–20%)
  in flight time and range.
- **Rotation:** large effects are expected, because the surface spin speed
  ($\omega\rho \approx 9$ cm/s) is bigger than the hop speed.
  - Centrifugal force cuts effective gravity by about 35% at 30° latitude, so flights get
    longer and higher.
  - An eastward (prograde) launch adds to the spin speed, which lengthens the flight further.
  - Coriolis bends the path.
- After landing, rotation should also tilt the effective slope toward the equator.

### Observed result
| Condition | 1st touchdown | Flight time vs. baseline | Distance from site | Landing shift vs. baseline | Rest distance from site | Bounces |
|---|---|---|---|---|---|---|
| Sphere, non-rotating (baseline) | 327 s | 1.00× | 5.1 m | — | 10.3 m | 4 |
| Bennu, non-rotating | 390 s | 1.19× | 5.9 m | 1.0 m | 16.9 m | 4 |
| Sphere, rotating | 718 s | 2.19× | 11.3 m | 7.4 m | 105.0 m | 17 |
| Bennu, rotating | 867 s | **2.65×** | 13.5 m | **10.3 m** | **112.6 m** | 13 |

- **Irregular gravity alone** lengthens the flight by 19% and moves the landing by 1 m.
- **Rotation alone** more than doubles the flight time (2.19×) and the range, and the apex
  doubles from about 1.1 m to 2.3 m.
- **Combined**, the flight is 2.65× longer and lands 10.3 m from where the simple model
  predicts. The effects compound: Bennu's shape plus rotation gives more than either alone.
- **The biggest difference comes after landing:** with rotation, the rover slides and
  bounces about 100 m **south, toward the equator**, before settling near 5° N. Without
  rotation it stops within 10–17 m.
  - Cause: rotation tilts the effective slope at the site from 4.3° to 24.2° (see
    `math.md`), close to the friction angle $\arctan 0.5 = 26.6°$.
  - The box's rocking lowers effective friction further (step 6), so it slides until it
    reaches the low-slope equatorial region (effective slope about 5°).

### Conclusions
1. **Rotation is the dominant effect** for cm/s hops on Bennu. It changes flight time by a
   factor of 2–2.7 and landing position by about 10 m, compared with about 1 m for irregular
   gravity alone. A simulator without rotation would badly mispredict hop outcomes.
2. **Irregular gravity is still not negligible** (about 20% in flight time), and it compounds
   with rotation.
3. **Where a hop ends depends on post-landing dynamics, not just the ballistic arc.** The
   effective slope from rotation makes the rover migrate about 100 m toward the equator.
   This is exactly the kind of irrecoverable, hard-to-predict consequence the proposal is
   about: a planner that only predicts the first touchdown would be wrong by a factor of 10
   in final position.
4. The equatorward migration is consistent with Bennu's equatorial ridge, which is thought
   to form as surface material moves toward the equator. That gives a physical plausibility
   check for the simulator.

### Draft caption
> **Fig. 2.** The same 2 cm/s hop from 30° N under four models. (a) Ground track (×: first
> touchdown, ○: rest). (b) Height during the first flight. Rotation more than doubles the
> flight time and, by tilting the effective slope from 4° to 24°, makes the rover slide about
> 100 m toward the equator after landing; irregular gravity adds about 20% to the flight time.

---

## Figure 3: contact uncertainty Monte Carlo

**File:** `fig3_monte_carlo.png`  **Script:** `python step9_monte_carlo.py` (about 8 min on 10
cores; `--plot-only` re-plots from `exp3_results.npz`)

### Experiment
- **Question:** if the surface properties are uncertain, how uncertain is the outcome of a hop?
- **Setup:** the Experiment 2 hop on rotating Bennu (polyhedron gravity, 30° N, 2 cm/s, 45°,
  toward east), repeated 50 times.
- **Random per run** (seed 0):
  - restitution $e \sim U[0.2, 0.8]$;
  - friction $\mu \sim U[0.1, 0.9]$;
  - initial attitude uniformly random (a box's corners make bounces depend on orientation).
- **Fixed:** launch site and launch velocity, so the first flight is identical in every run.
- **Stop condition:** settled (speed < 1 mm/s for 20 s in contact) or 4 h.

### What is plotted
- **(a)** Final positions in the launch site's east/north frame, colored by $\mu$.
  ★ marks the launch site and × the (shared) first touchdown. Hollow markers are runs still
  moving after 4 h.
- **(b)** Distance from the launch site at rest against $\mu$, colored by $e$ (settled runs only).

### Expected result
- The first touchdown should be the same in every run, since contact plays no role before it.
  All spread should come from bounces and sliding.
- Lower friction and higher restitution should mean more travel. Because rotation tilts the
  effective slope toward the equator (Fig. 2), travel should be mostly southward.

### Observed result
- **First touchdown:** identical to 1 cm across all runs, about 13 m from the site.
- **Final position:** 43/50 runs settled, **42–210 m from the site (median 109 m)**, with a
  50 m spread. That is about **4× the hop's own range**, from contact uncertainty alone.
- Travel is dominated by **friction** (correlation with distance −0.54), with restitution
  second (+0.39). The scatter in (b) is large at every $\mu$, so a single parameter does not
  predict the outcome; attitude (which corner hits first) matters too.
- Bounces per hop: 5–29. Time to settle: 1–3.6 h.
- **7/50 runs (14%) were still moving after 4 h.** Five of them have $\mu \le 0.22$: the
  effective slopes near the equator are still about 5–13°, which needs
  $\mu \gtrsim 0.1$–$0.23$ to hold the rover, so it keeps creeping. The other two have
  $\mu \ge 0.85$ but $e \ge 0.73$ and are still bouncing.
- Runs drift south-west, toward the equator, consistent with Fig. 2.

### Conclusions
1. **Contact uncertainty dominates the outcome.** With the launch perfectly known, not knowing
   $e$ and $\mu$ spreads the final position over about 170 m, more than ten times the
   difference that irregular gravity made in Fig. 2.
2. **The ballistic prediction is the easy part.** First touchdown is fully predictable. The
   post-contact phase (bounces and slope-driven sliding) is where uncertainty enters.
3. **Some surfaces cannot hold a rover at all** (low $\mu$ on rotation-tilted slopes). That is
   a qualitatively different, potentially mission-ending outcome.
4. This motivates Project 2: an autonomous hopper must reason about uncertain surface
   properties, for example by estimating $e$ and $\mu$ from its own bounces, before choosing
   hops.

### Draft caption
> **Fig. 3.** 50 identical hops on rotating Bennu with random restitution
> $e\in[0.2,0.8]$, friction $\mu\in[0.1,0.9]$ and initial attitude. (a) Final positions
> (hollow: still moving after 4 h); all runs share the same first touchdown (×). (b) Distance
> traveled is driven mainly by friction, with large residual scatter. Contact uncertainty
> alone spreads the outcome over 42–210 m.

---

## Suggested final figure set (2-page limit)

| Figure | Content |
|---|---|
| Fig. 1 | `fig1_combined.png` (`python make_fig1.py`): (a) position error, sphere/inertial dashed and Bennu/rotating solid; (b) sphere energy, Bennu Jacobi, and Bennu plain energy (not conserved) |
| Fig. 2 | Gravity × rotation |
| Fig. 3 | Monte Carlo |

The contact calibration becomes one sentence: "Drop and slide tests confirm the contact model:
restitution within 0.025 of the push-only spring-damper prediction, friction within 3% of
$\mu g$."

---

## Scene renders (optional, for slides or as a figure panel)

**Files:** `bennu_wide.png`, `bennu_chase.png`  **Script:** `python bennu_check.py`

### Experiment
- **Drop test:** the rover is released at rest 1 m above Bennu's north pole, under
  polyhedron gravity (no rotation), and simulated for 400 s at $\Delta t$ = 0.01 s.
- **Checks:**
  - MuJoCo keeps the mesh exactly where the STL places it (bounding boxes match to 1 cm).
  - The rover lands and comes to rest (speed $6\times10^{-9}$ m/s, 4 contacts, i.e. the face
    of the box is flat on the surface).
  - The rover ends outside the body by the polyhedron inside test.

### What is shown
- **Wide:** the full 3 000-face Bennu shape model, with an oversized orange visual marker at
  the rover's location on the north pole.
- **Chase:** a close-up of the 10 cm rover resting on the surface (marker hidden).

### Expected / observed
- **Expected:** the rover rests on the collision surface, which is the **convex hull** of
  the mesh, slightly above the rendered surface wherever the mesh is locally concave.
- **Observed:** the box center sits 0.21 m above the true mesh surface at the pole, versus
  0.05 m if it were resting on the mesh itself. So the hull is 0.16 m above the mesh there.

### Conclusions
- The shape model, collision, and gravity are consistent and working together.
- The hull gap is visible in extreme close-ups. Use wide or medium shots in slides, or
  mention the convex-hull assumption.

