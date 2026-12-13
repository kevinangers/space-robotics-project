"""
Project 2, simulation update 1: a high-resolution rough terrain patch around the rover.

Project 1 collided the rover with the convex hull of a 3000-face Bennu mesh: flat facets
tens of meters across. Here the rover instead collides with a MuJoCo heightfield, a
square patch (default 16 m x 16 m at 5 cm cells) laid out in a local frame at the site:

    base       the full-resolution shape model (assets/bennu.stl, 49k faces, ~6.6 m edges),
               sampled exactly along the patch normal
    regolith   fractal (fBm) roughness at wavelengths below ~2 m, a few cm RMS
    boulders   ellipsoidal rocks, partly buried, with a power-law size distribution
               N(>D) = density_1m * D^-2.9 per m^2 (Bennu's measured slope, DellaGiustina
               et al. 2019), from D_MIN up to D_MAX. Overlapping rocks pile up (max).
               D_MIN = 15 cm (3 cells): smaller rocks would be single-cell spikes.
    outcrops   clusters of fractured blocks and smaller fragments. All relief is baked
               into the same heightfield used for contact, rendering and sensing.

Gravity keeps using the coarse polyhedron: a 1 m boulder adds <1% to the local field.
The roughness fades to zero over the last TAPER meters of the patch, so the patch edge
meets the far-field mesh, and it is never below the base surface, so a renderer can draw
the full mesh a little lower and it never shows through. (The fBm is shifted up by its
minimum rather than clipped at zero: clipping left flat areas with creases.)

MuJoCo draws heightfields flat-shaded, one color per triangle, which looks polygonal up
close. write_visual_obj() exports the same heights as a mesh with smooth vertex normals,
for display only; collision still uses the heightfield.

    patch = TerrainPatch.generate(lat_deg=..., lon_deg=..., seed=0)
    patch.height(x, y)            terrain height at patch coordinates (bilinear)
    patch.clearance(r)            height of a world point above the terrain
    patch.to_local(r) / patch.to_world(p)
    patch.hfield_xml()            <asset> and <geom> snippets for MJCF
    patch.load_into(model)        copy the heights into a compiled MjModel
"""
import os
from functools import cached_property
from dataclasses import dataclass, field
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FULL_MESH = os.path.join(ROOT, "assets", "bennu.stl")      # km

HALF_SIZE = 8.0          # m, patch is 2*HALF_SIZE across
CELL = 0.05              # m, heightfield spacing (regional OLA models resolve ~5 cm)
TAPER = 1.0              # m, roughness fades to zero over this band at the patch edge
BASE_DEPTH = 0.5         # m, thickness of the solid below the lowest heightfield point

# Default roughness (each one randomized in TerrainPatch.generate when randomize=True)
FBM_RMS = 0.02           # m, regolith roughness RMS
FBM_HURST = 0.8          # Hurst exponent (power spectrum ~ k^-(2H+2))
FBM_MAX_WAVELENGTH = 2.0 # m, longer wavelengths come from the shape model
BOULDER_DENSITY_1M = 0.05  # boulders wider than 1 m per m^2
BOULDER_SLOPE = 2.9      # cumulative power-law index
D_MIN, D_MAX = 0.15, 1.6 # m, smallest / largest boulder diameter drawn
OUTCROP_DENSITY = 0.065  # clusters per square meter of patch interior
HAZARD_CLEAR = 0.15      # m, extra clearance around high relief
RELIEF_RADIUS = 0.10     # m, neighborhood around a contact point
ROUGH_RELIEF = 0.09      # m, lower bound of the relief diagnostic
UNSAFE_RELIEF = 0.21     # m, upper bound of the relief diagnostic
BLEND = 0.03             # m, rocks meet the ground (and each other) with a rounded fillet
                         # this wide (or 10% of the rock's diameter, if larger) instead of a
                         # hard crease, which aliases on the grid


_full_mesh_cache = None


def full_mesh():
    """Full-resolution Bennu triangles (T, 3, 3) in meters, loaded once."""
    global _full_mesh_cache
    if _full_mesh_cache is None:
        import sys
        sys.path.insert(0, ROOT)
        from gravity import load_stl
        _full_mesh_cache = load_stl(FULL_MESH, 1000.0)
    return _full_mesh_cache


def ray_hit(tri, origin, direction):
    """Farthest intersection of the ray origin + t*direction (t > 0) with triangles (T,3,3):
    the outer surface when the ray starts inside the body. Moller-Trumbore, vectorized."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = e1 @ p if e1.ndim == 1 else np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = origin - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return origin + t[hit].max() * direction


@dataclass
class TerrainPatch:
    origin: np.ndarray            # world position of the patch center (on the base surface)
    frame: np.ndarray             # 3x3, columns = patch x, y, up (world)
    heights: np.ndarray           # (n, n) heights [m] along `up`; row i = y, column j = x
    base: np.ndarray              # (n, n) the shape model alone, without roughness
    cell: float = CELL
    params: dict = field(default_factory=dict)
    hazard: np.ndarray = None     # (n, n) bool, high relief (+ HAZARD_CLEAR): no starts/goals

    # --- construction ------------------------------------------------------------------
    @classmethod
    def generate(cls, lat_deg, lon_deg, seed=0, half_size=HALF_SIZE, cell=CELL,
                 randomize=False, **overrides):
        """Patch centered where the ray from Bennu's center at (lat, lon) leaves the full
        mesh. The patch normal is the area-weighted mean normal of the full mesh within
        half_size of that point. randomize=True draws the roughness parameters at random
        (for training); keyword overrides set them explicitly."""
        rng = np.random.default_rng(seed)
        tri = full_mesh()
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        center = ray_hit(tri, np.zeros(3), u)

        # local plane from nearby triangles
        cent = tri.mean(axis=1)
        near = np.linalg.norm(cent - center, axis=1) < half_size + 8.0
        n_tri = np.cross(tri[near, 1] - tri[near, 0], tri[near, 2] - tri[near, 0])
        n_tri[n_tri @ u < 0] *= -1
        close = np.linalg.norm(cent[near] - center, axis=1) < half_size
        up = n_tri[close].sum(axis=0)
        up /= np.linalg.norm(up)
        x = np.cross([0.0, 0.0, 1.0], up)            # patch x = local east
        if np.linalg.norm(x) < 1e-6:
            x = np.cross([0.0, 1.0, 0.0], up)
        x /= np.linalg.norm(x)
        frame = np.column_stack([x, np.cross(up, x), up])

        n = int(round(2 * half_size / cell)) + 1
        g = np.linspace(-half_size, half_size, n)
        base = cls._rasterize(tri[near] - center, frame, g)

        params = dict(fbm_rms=FBM_RMS, fbm_hurst=FBM_HURST, boulder_density_1m=BOULDER_DENSITY_1M,
                      boulder_slope=BOULDER_SLOPE, d_min=D_MIN, d_max=D_MAX, seed=seed,
                      lat=lat_deg, lon=lon_deg, outcrop_density=OUTCROP_DENSITY)
        if randomize:
            params.update(fbm_rms=rng.uniform(0.005, 0.04),
                          fbm_hurst=rng.uniform(0.6, 0.9),
                          boulder_density_1m=10 ** rng.uniform(-2.3, -0.7),   # 0.005 .. 0.2
                          boulder_slope=rng.uniform(2.6, 3.2),
                          outcrop_density=rng.uniform(0.035, 0.095))
        params.update(overrides)

        rough = cls._fbm(n, cell, params["fbm_rms"], params["fbm_hurst"], rng)
        rough -= rough.min()                      # never below the base surface, no creases
        rubble = cls._boulders(g, params, rng)
        if params.get("structured", False):
            # Meter-scale variation in regolith coverage. Smooth low pockets
            # grade into sloping shoulders and exposed rubble between outcrops.
            from scipy.ndimage import gaussian_filter
            field = gaussian_filter(rng.standard_normal(rough.shape), 0.65 / cell)
            exposure = np.clip(0.5 + 0.4 * field / max(field.std(), 1e-9), 0, 1)
            rough = rough * (0.25 + 0.75 * exposure) + 0.09 * exposure
            rubble *= 0.12 + 1.38 * exposure
        rough = smooth_max(rough, rubble, BLEND)
        cls._outcrops(g, rough, params, rng)
        # fade out at the edge
        d_edge = half_size - np.maximum(np.abs(g)[:, None], np.abs(g)[None, :])
        taper = np.clip(d_edge / TAPER, 0, 1)
        rough *= taper * taper * (3 - 2 * taper)          # smoothstep
        patch = cls(center, frame, base + rough, base, cell, params)
        from scipy.ndimage import distance_transform_edt
        unsafe = patch.contact_risk >= 1
        patch.hazard = (distance_transform_edt(~unsafe) * cell <= HAZARD_CLEAR + 1e-9
                        if unsafe.any() else unsafe)
        return patch

    @staticmethod
    def _outcrops(g, rough, params, rng):
        """Partly buried, tilted blocks. A shared strike gives each cluster a grain."""
        inner = max(0, g[-1] - TAPER - 1)
        count = rng.poisson(params["outcrop_density"] * (2 * inner)**2)
        if params.get("structured", False):
            count = max(count, 6)
            centers = rng.uniform(-inner, inner, (count, 2))
            # Satellite fragments separated by narrow saddles and passes.
            satellites = count // 3
            centers[-satellites:] = np.clip(centers[:satellites] +
                rng.normal(0, 1.25, (satellites, 2)), -inner, inner)
        else:
            centers = (rng.uniform(-inner, inner, 2) for _ in range(count))
        for center in centers:
            strike = rng.uniform(0, np.pi)
            axis = np.array([np.cos(strike), np.sin(strike)])
            scale = rng.uniform(0.45, 0.85)
            # Keep the original regolith texture across the rock faces.
            i, j = np.searchsorted(g, center[::-1])
            radius = int(np.ceil(2.5 * scale / (g[1] - g[0])))
            rows = slice(max(0, i-radius), i+radius+1)
            cols = slice(max(0, j-radius), j+radius+1)
            x, y = np.meshgrid(g[cols] - center[0], g[rows] - center[1])
            ground = rough[rows, cols]
            rock = np.zeros_like(ground)
            for k in range(rng.integers(8, 15)):
                size = scale * (1 if k == 0 else rng.uniform(0.22, 0.82) / (1 + 0.09*k))
                offset = scale * (axis * rng.uniform(-1.45, 1.45) + rng.normal(0, 0.36, 2)) if k else (0, 0)
                angle = strike + rng.normal(0, 0.45)
                c, s = np.cos(angle), np.sin(angle)
                dx, dy = x - offset[0], y - offset[1]
                u = (c*dx + s*dy) / size
                v = (c*dy - s*dx) / (size * rng.uniform(0.55, 0.9))
                # Break up the silhouette at scales the collision grid resolves.
                u += 0.08 * np.sin(5*v + angle) + 0.06 * np.cos(7*u - v)
                v += 0.09 * np.cos(4*u - angle) + 0.04 * np.sin(8*v + u)
                # Intersect sloping fracture planes with a pitched cap.
                side = np.maximum.reduce([abs(u), abs(v), abs(u + 0.8*v)*0.72, abs(v - u)*0.64])
                cap = 0.8 + rng.uniform(-0.45, 0.45)*u + rng.uniform(-0.4, 0.4)*v
                cap -= 0.36 * abs(u - 0.3*v) + 0.21 * abs(v + 0.25*u)
                block = size * rng.uniform(0.7, 1.15) * np.minimum(cap, 2.1*(1-side))
                rock = smooth_max(rock, block, BLEND)
            ground[:] = smooth_max(ground, rock + 0.55*ground, BLEND)

    @cached_property
    def contact_risk(self):
        """Diagnostic based on local height span, independent of feature labels."""
        from scipy.ndimage import maximum_filter, minimum_filter
        r = max(1, round(RELIEF_RADIUS / self.cell))
        k = np.arange(-r, r+1)
        disk = k[:, None]**2 + k[None, :]**2 <= r*r
        h = self.heights
        relief = maximum_filter(h, footprint=disk) - minimum_filter(h, footprint=disk)
        return np.clip((relief - ROUGH_RELIEF) / (UNSAFE_RELIEF - ROUGH_RELIEF), 0, 1)

    def risk_at_contacts(self, positions):
        """Worst actual contact, sampled at the nearest heightfield vertex."""
        xy = self.to_local(positions)[:, :2]
        ij = np.rint((xy + self.half_size) / self.cell).astype(int)
        x, y = ij.clip(0, len(self.heights) - 1).T
        return float(self.contact_risk[y, x].max(initial=0))

    def in_hazard(self, x, y, margin=0.0):
        """True if patch (x, y) is in a hazard, or within `margin` m of one."""
        if self.hazard is None:
            return False
        key = round(margin / self.cell)
        cache = self.__dict__.setdefault("_dilated", {})
        if key not in cache:
            from scipy.ndimage import binary_dilation
            k = np.arange(-key, key + 1)
            disk = (k[:, None] ** 2 + k[None, :] ** 2) <= key ** 2
            cache[key] = binary_dilation(self.hazard, disk) if key > 0 else self.hazard
        n = self.hazard.shape[0]
        j = int(np.clip(round((x + self.half_size) / self.cell), 0, n - 1))
        i = int(np.clip(round((y + self.half_size) / self.cell), 0, n - 1))
        return bool(cache[key][i, j])

    @staticmethod
    def _rasterize(tri, frame, g):
        """Height of the triangle surface (top-most) along frame[:, 2] over the grid g x g."""
        local = tri @ frame                                # (T, 3, 3) patch coordinates
        n = len(g)
        h = np.full((n, n), -np.inf)
        x0, cell = g[0], g[1] - g[0]
        for t in local:
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
            det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(det) < 1e-12:
                continue
            j0, j1 = [int(np.clip(np.floor((v - x0) / cell), 0, n - 1)) for v in (min(ax, bx, cx), max(ax, bx, cx) + cell)]
            i0, i1 = [int(np.clip(np.floor((v - x0) / cell), 0, n - 1)) for v in (min(ay, by, cy), max(ay, by, cy) + cell)]
            if j1 < 0 or i1 < 0 or j0 > n - 1 or i0 > n - 1:
                continue
            X, Y = np.meshgrid(g[j0:j1 + 1], g[i0:i1 + 1])
            l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / det
            l2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / det
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            z = l1 * az + l2 * bz + l3 * cz
            sub = h[i0:i1 + 1, j0:j1 + 1]
            sub[inside] = np.maximum(sub[inside], z[inside])
        assert np.isfinite(h).all(), "patch extends past the sampled mesh"
        return h

    @staticmethod
    def _fbm(n, cell, rms, hurst, rng):
        """Gaussian fractal surface by spectral synthesis, wavelengths CELL*2 .. FBM_MAX_WAVELENGTH."""
        k = np.fft.fftfreq(n, d=cell)
        K = np.hypot(*np.meshgrid(k, k))
        amp = np.where(K >= 1 / FBM_MAX_WAVELENGTH, np.maximum(K, 1e-9) ** (-(hurst + 1)), 0.0)
        z = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
        z *= rms / z.std()
        return z

    @staticmethod
    def _boulders(g, p, rng):
        """Heights above the base of partly buried ellipsoidal boulders (max-composited)."""
        n = len(g)
        area = (g[-1] - g[0]) ** 2
        a = p["boulder_slope"]
        rate = p["boulder_density_1m"] * area * (p["d_min"] ** -a - p["d_max"] ** -a)
        count = rng.poisson(rate)
        # inverse-CDF sample of a power law truncated to [d_min, d_max]
        u = rng.random(count)
        D = (p["d_min"] ** -a - u * (p["d_min"] ** -a - p["d_max"] ** -a)) ** (-1 / a)
        D = np.sort(D)                                     # small first; big ones on top
        h = np.zeros((n, n))
        for d in D:
            cx, cy = rng.uniform(g[0], g[-1], 2)
            ra = d / 2
            rb = ra * rng.uniform(0.55, 1.0)               # plan-view aspect
            rc = ra * rng.uniform(0.45, 0.9)               # vertical semi-axis
            bury = rng.uniform(0.35, 0.6) * rc             # center this far below ground (shallower
                                                           # burial = near-vertical sides, which a
                                                           # 5 cm grid turns into a sawtooth)
            yaw = rng.uniform(0, np.pi)
            j0, j1 = np.clip(np.searchsorted(g, [cx - ra, cx + ra]), 0, n - 1)
            i0, i1 = np.clip(np.searchsorted(g, [cy - ra, cy + ra]), 0, n - 1)
            X, Y = np.meshgrid(g[j0:j1 + 1] - cx, g[i0:i1 + 1] - cy)
            xr = np.cos(yaw) * X + np.sin(yaw) * Y
            yr = -np.sin(yaw) * X + np.cos(yaw) * Y
            s = 1 - (xr / ra) ** 2 - (yr / rb) ** 2
            z = np.where(s > 0, rc * np.sqrt(np.clip(s, 0, None)) - bury, -np.inf)
            # lumpy surface: a little low-order noise on each rock
            z += np.where(s > 0, 0.06 * rc * np.sin(3 * xr / ra + rng.uniform(0, 6)) * np.cos(2 * yr / rb), 0)
            h[i0:i1 + 1, j0:j1 + 1] = smooth_max(h[i0:i1 + 1, j0:j1 + 1], z, max(BLEND, 0.1 * d))
        return h

    # --- queries -----------------------------------------------------------------------
    @property
    def half_size(self):
        return (self.heights.shape[0] - 1) * self.cell / 2

    @property
    def up(self):
        return self.frame[:, 2]

    def to_local(self, r):
        return (np.asarray(r) - self.origin) @ self.frame

    def to_world(self, p):
        return self.origin + np.asarray(p) @ self.frame.T

    def height(self, x, y, which="heights"):
        """Bilinear terrain height at patch coordinates (x, y), clamped to the patch."""
        H = getattr(self, which)
        n = H.shape[0]
        fx = np.clip((np.asarray(x) + self.half_size) / self.cell, 0, n - 1.000001)
        fy = np.clip((np.asarray(y) + self.half_size) / self.cell, 0, n - 1.000001)
        j, i = fx.astype(int), fy.astype(int)
        tx, ty = fx - j, fy - i
        return ((1 - ty) * ((1 - tx) * H[i, j] + tx * H[i, j + 1])
                + ty * ((1 - tx) * H[i + 1, j] + tx * H[i + 1, j + 1]))

    def surface_point(self, x, y):
        """World position of the terrain at patch coordinates (x, y)."""
        return self.to_world([x, y, self.height(x, y)])

    def clearance(self, r):
        """Height of world point r above the terrain directly below it (along `up`)."""
        x, y, z = self.to_local(r)
        return z - self.height(x, y)

    def inside(self, r, margin=0.0):
        x, y, _ = self.to_local(r)
        return max(abs(x), abs(y)) < self.half_size - margin

    def normal(self, x, y, radius=0.15):
        """Terrain normal (world) at patch (x, y), from a finite difference over `radius`."""
        dzdx = (self.height(x + radius, y) - self.height(x - radius, y)) / (2 * radius)
        dzdy = (self.height(x, y + radius) - self.height(x, y - radius)) / (2 * radius)
        n = self.frame @ np.array([-dzdx, -dzdy, 1.0])
        return n / np.linalg.norm(n)

    # --- MuJoCo ------------------------------------------------------------------------
    @property
    def zmin(self):
        return float(self.heights.min())

    @property
    def zrange(self):
        return float(self.heights.max() - self.heights.min()) + 1e-6

    def hfield_xml(self, name="terrain", material="regolith", group=0):
        """(asset, geom) MJCF snippets. Heights are copied in later by load_into()."""
        n = self.heights.shape[0]
        hs = self.half_size
        asset = (f'<hfield name="{name}" nrow="{n}" ncol="{n}" '
                 f'size="{hs} {hs} {self.zrange} {BASE_DEPTH}"/>')
        pos = self.origin + self.zmin * self.up
        quat = mat2quat(self.frame)
        geom = (f'<geom name="{name}" type="hfield" hfield="{name}" material="{material}" group="{group}" '
                f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
                f'quat="{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}"/>')
        return asset, geom

    def write_visual_obj(self, path, heights=None):
        """Display mesh of the heightfield (or of `heights`, same grid) with smooth vertex
        normals, in the hfield geom's frame: place it with the same pos/quat as hfield_xml()."""
        H = self.heights if heights is None else heights
        n, hs = H.shape[0], self.half_size
        cell = self.cell
        g = np.linspace(-hs, hs, n)
        X, Y = np.meshgrid(g, g)                       # row i = y, column j = x
        Z = H - self.zmin
        gy, gx = np.gradient(H, cell)
        N = np.stack([-gx, -gy, np.ones_like(H)], -1)
        N /= np.linalg.norm(N, axis=-1, keepdims=True)
        idx = np.arange(n * n).reshape(n, n) + 1       # OBJ is 1-based
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        # split each quad along the diagonal with the smaller height difference: a fixed
        # diagonal turns steep curved walls (gap rims) into a sawtooth
        za, zb, zc, zd = Z[:-1, :-1], Z[:-1, 1:], Z[1:, :-1], Z[1:, 1:]
        ad = (np.abs(za - zd) <= np.abs(zb - zc))[..., None]
        t1 = np.where(ad, np.stack([a, b, d], -1), np.stack([a, b, c], -1)).reshape(-1, 3)
        t2 = np.where(ad, np.stack([a, d, c], -1), np.stack([b, d, c], -1)).reshape(-1, 3)
        faces = np.concatenate([t1, t2])                # counter-clockwise from +z
        with open(path, "w") as f:
            f.write("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in
                            np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])))
            f.write("".join(f"vn {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in N.reshape(-1, 3)))
            f.write("".join(f"f {i}//{i} {j}//{j} {k}//{k}\n" for i, j, k in faces))

    def visual_geom_xml(self, mesh_name="terrain_visual", material="regolith", group=0):
        """Display-only geom for the mesh from write_visual_obj (no contacts)."""
        pos = self.origin + self.zmin * self.up
        quat = mat2quat(self.frame)
        return (f'<geom name="{mesh_name}" type="mesh" mesh="{mesh_name}" material="{material}" '
                f'group="{group}" contype="0" conaffinity="0" '
                f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
                f'quat="{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}"/>')

    def load_into(self, model, name="terrain"):
        import mujoco
        hid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, name)
        adr, n = model.hfield_adr[hid], self.heights.size
        model.hfield_data[adr:adr + n] = ((self.heights - self.zmin) / self.zrange).ravel()

    # --- persistence -------------------------------------------------------------------
    def save(self, path):
        np.savez_compressed(path, origin=self.origin, frame=self.frame, heights=self.heights,
                            hazard=self.hazard if self.hazard is not None else np.zeros(0),
                            base=self.base, cell=self.cell, params=np.array([self.params], dtype=object))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=True)
        hz = d["hazard"] if "hazard" in d and d["hazard"].size else None
        return cls(d["origin"], d["frame"], d["heights"], d["base"], float(d["cell"]), d["params"][0], hz)


def smooth_max(a, b, k):
    """Polynomial smooth maximum: max(a, b) with the crease rounded over |a - b| < k.
    Never less than max(a, b), so the terrain only gains material. -inf is allowed."""
    m = np.maximum(a, b)
    d = np.abs(np.where(np.isfinite(a) & np.isfinite(b), a - b, np.inf))
    t = np.clip(k - d, 0, None) / k
    return m + t * t * k / 4


def mat2quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(-1))
    return q


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    p = TerrainPatch.generate(30.0, 0.0, seed=0)
    print(f"generated {p.heights.shape} patch in {time.perf_counter() - t0:.1f} s")
    r = p.heights - p.base
    print(f"base relief {np.ptp(p.base):.2f} m, roughness mean {r.mean() * 100:.1f} cm, "
          f"max {r.max():.2f} m, RMS slope {np.degrees(np.arctan(np.hypot(*np.gradient(p.heights, p.cell)))).mean():.1f} deg")
