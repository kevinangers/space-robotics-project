Here’s a plan that builds the simulator in layers. Each layer is validated before the next one goes on top. The goal is to have all figures final by Sunday night, so Monday is only for writing and slides.

The MVP

The minimum version that covers your proposal’s three experiments:

Body: an Itokawa-like two-lobed asteroid made from two overlapping ellipsoids. This choice solves several problems at once:
MuJoCo treats mesh collisions as convex hulls, so a concave asteroid mesh would collide wrongly. Ellipsoid primitives are each convex, and their union gives you a real concave “neck” for free.
The same shape gives a clearly nonuniform gravity field.
It ties into a strong motivation hook: the original MINERVA hopper on Hayabusa (2005) was lost because it drifted away from Itokawa.
Gravity: a mascon model, meaning the body’s interior is filled with point masses on a grid.
Frame: the asteroid-fixed rotating frame. The asteroid stays static and you add Coriolis and centrifugal forces to the rover.
Rover: a box of about 10 cm and 1 kg on a free joint. A hop is a commanded launch velocity vector, set directly on qvel.
Contact: MuJoCo soft contact, with solref calibrated to an effective restitution and a swept friction coefficient.

Three figures:

Validation (trajectory error and conserved quantity).
Effect of irregular gravity and rotation on hop outcome.
Monte Carlo landing dispersion over contact parameters.
Build order
Saturday evening: foundation and flight validation

1. Scene skeleton

Install mujoco, numpy, scipy, matplotlib, imageio.
Write the MJCF file: the asteroid as world-body geoms, the rover with a freejoint, and <option gravity="0 0 0"/>.
Put the rover body’s origin at its center of mass, so qvel[0:3] is the center-of-mass velocity in the world frame.
Done when: the rover floats, and you can open the viewer with mjpython and render a frame offscreen with mujoco.Renderer.

2. Gravity module (pure numpy, independent of the simulator)

Point mass, as the reference: a = −GM r/|r|³.
Mascon: a = −G Σ mᵢ (r − rᵢ)/|r − rᵢ|³, with masses on a voxel grid filtered by an inside-ellipsoid test.
Also return the potential U(r), since step 4 needs it.
Done when: a mascon-filled sphere matches the point-mass field outside the body to within a small error that you report. Grid discreteness causes errors near the surface, so check at the altitudes you’ll actually fly at and choose the grid spacing accordingly. About 5–10k masses is fine when vectorized.

3. Ballistic validation (Experiment 1a)

Each step, write the gravity force into data.xfrc_applied[rover, :3], then call mj_step.
Use a spherical, non-rotating body and start well above the surface, so there is no contact.
Compare against scipy.integrate.solve_ivp with tight tolerances on the same equations.
Plot position error and energy drift over time for two or three timesteps, to show convergence.
If you later switch MuJoCo to RK4, note that forces set in xfrc_applied stay frozen across the substeps, so you lose the 4th-order accuracy. For that case, compute gravity inside a mjcb_passive callback instead. The default integrator with a small timestep is fine for the MVP.
Sunday morning: rotation and the irregular body

4. Rotating frame (Experiment 1b)

Add a_fict = −2ω×v − ω×(ω×r), with constant ω about the body’s z-axis, so there is no Euler term.
State this assumption: frame-rotation effects on the rover’s attitude are neglected, because the asteroid’s spin (~10⁻⁴ rad/s) is much slower than the rover’s tumble rates.
Validate with the Jacobi integral, J = ½|v|² + U(r) − ½|ω×r|², which should stay constant during flight. This is the “conservation” check the assignment asks for, done correctly for a rotating frame.

5. Two-lobed body plus landing detection

Use two ellipsoid geoms for collision and the mascon fill of their union for gravity, so the shape is consistent between the two.
Use Itokawa-scale parameters: about 500 m long, mass about 3.5×10¹⁰ kg, rotation period about 12 h.
Write outcome logic for each run:
first touchdown;
number of bounces;
settled, meaning speed stays below a threshold for N seconds;
escaped, meaning the rover is beyond some radius with positive J relative to the escape condition. This is the “irrecoverable outcome” your narrative is built around.
Sunday afternoon: contact and experiments

6. Contact calibration

Default solref gives critically damped contact, which means no bounce. Use damping ratio ζ < 1 instead.
For a linear spring-damper, e ≈ exp(−πζ/√(1−ζ²)). Run drop tests to measure the actual e for each ζ and plot measured against predicted. This becomes a contact-validation figure, or a panel within one, and turns MuJoCo’s soft contact into a defensible restitution knob.
Keep the solref time constant at least 2× the timestep.
Use condim="3" for sliding friction. Optionally use condim="4" and above for torsional or rolling friction.

7. Adaptive timestep (needed for runtime)

Low gravity means hops last minutes to hours of simulated time. Use a large timestep (around 0.05–0.1 s) far from the surface and a small one (around 1–5 ms) near it. You can set model.opt.timestep between steps.
For the distance to the surface, use mujoco.mj_geomDistance or a cheap ellipsoid-radius test.
Done when: a single hop with bounces and settling runs in seconds, not minutes.

8. Experiment 2: irregular gravity and rotation

Launch with the same velocity from the same site under four conditions: {sphere, two-lobed} × {non-rotating, rotating}.
Report the change in flight time and landing position relative to the sphere, non-rotating baseline.
Plot the trajectories overlaid in the body frame.
Stretch goal: sweep the rotation period from non-rotating toward the critical spin rate, and plot landing displacement against it.

9. Experiment 3: contact uncertainty Monte Carlo

Fix the launch. Sample e ∈ [0.2, 0.8] and μ ∈ [0.1, 0.9], with a random initial attitude, since box corners randomize bounces.
Plot settled positions colored by e, plus the bounce count or escape rate.
Use multiprocessing across your Mac’s cores. A few hundred runs should be practical.
Sunday evening: freeze the figures and draft the report
Monday: slides, video, GenAI section, polish

Rendering tip: a 10 cm rover on a 500 m asteroid is invisible in a render. Add an oversized visual-only marker (a geom with contype=0 conaffinity=0) and a trajectory trail, and set znear and the visual extent in <visual> for the large scene.

Timeline at a glance
Block	Steps	Produces
Sat evening	1–3	Figure 1a: flight validation
Sun morning	4–5	Figure 1b: Jacobi integral, working hops on the two-lobed body
Sun afternoon	6–9	Contact calibration, Figure 2, Figure 3
Sun evening	—	All figures final, report draft
Mon	—	Slides (4–5), video, polish
What to cut if you fall behind, in order
Rotation-period sweep.
Boulders or rough terrain near the landing site. These would make the Monte Carlo more interesting, so add them only if time allows.
Real shape model (Itokawa from PDS, convex-decomposed with CoACD).
Polyhedron gravity (Werner–Scheeres). Mention it as future work, and as the method to check the mascon model against.

Never cut steps 3, 4 or 6. They are your technical-correctness evidence, and technical correctness is 50% of the grade.