"""
Step 2: gravity models (pure numpy, no MuJoCo).

Two models with the same interface, so the simulator can swap one for the other:
    PointMass(GM)                         reference field, a = -GM r / |r|^3
    Polyhedron(vertices, faces, density)  exact field of a constant-density closed mesh
        Polyhedron.from_stl(path, scale, mass=...)   e.g. the Bennu STL

Both have
    .accel(r)      gravitational acceleration [m/s^2]
    .potential(r)  gravitational potential U [m^2/s^2], with a = -grad U
where r has shape (3,) for one point or (N, 3) for many points.
Polyhedron also has .inside(r), and .mass, .volume, .center_of_mass.

The earlier mascon model is kept below, commented out, for reference.

Run this file to check the polyhedron model:
    python gravity.py
"""
import time
import numpy as np

G = 6.674e-11  # m^3 / (kg s^2)


class PointMass:
    def __init__(self, GM):
        self.GM = GM

    def accel(self, r):
        r = np.asarray(r, dtype=float)
        d = np.linalg.norm(r, axis=-1, keepdims=True)
        return -self.GM * r / d**3

    def potential(self, r):
        r = np.asarray(r, dtype=float)
        return -self.GM / np.linalg.norm(r, axis=-1)


class Polyhedron:
    """
    Exact gravity of a constant-density closed polyhedron (Werner & Scheeres 1997).

    vertices: (n, 3) vertex positions [m]
    faces:    (m, 3) vertex indices per triangle, counter-clockwise seen from outside
              (outward normals). Every edge must be shared by exactly two faces.
    density:  bulk density sigma [kg/m^3]

    Werner & Scheeres write U_ws = G sigma * integral dV / |r| (positive) and a = +grad U_ws.
    Here potential() returns U = -U_ws so that a = -grad U, like PointMass.
    """

    def __init__(self, vertices, faces, density):
        V = np.asarray(vertices, dtype=float)
        F = np.asarray(faces, dtype=np.int64)
        self.vertices, self.faces, self.density = V, F, density
        self.G_sigma = G * density

        # Faces: outward unit normal n_f. The face dyad F_f = n_f n_f^T is never formed;
        # F_f r = n_f (n_f . r) is cheaper.
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a)
        self.face_normals = n / np.linalg.norm(n, axis=1, keepdims=True)

        # Volume and mass, from the divergence theorem (sum of signed tetrahedra).
        self.volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
        assert self.volume > 0, "faces must be counter-clockwise seen from outside"
        self.mass = density * self.volume

        # Edges. Each face contributes three directed edges i->j. For each one, the
        # in-plane edge normal n_e^face = unit((v_j - v_i) x n_face) lies in the face's
        # plane, is perpendicular to the edge, and points away from the face.
        i = F.reshape(-1)                                  # (3m,) start vertex
        j = F[:, [1, 2, 0]].reshape(-1)                    # (3m,) end vertex
        face_of = np.repeat(np.arange(len(F)), 3)          # (3m,) which face
        n_face = self.face_normals[face_of]
        n_edge = np.cross(V[j] - V[i], n_face)
        n_edge /= np.linalg.norm(n_edge, axis=1, keepdims=True)

        # Pair up the two directed copies (i->j on face A, j->i on face B) of each edge.
        key = np.minimum(i, j) * len(V) + np.maximum(i, j)
        order = np.argsort(key, kind="stable")
        assert np.all(key[order[0::2]] == key[order[1::2]]), "mesh is not closed"
        A, B = order[0::2], order[1::2]

        # Edge dyad E_e = n_A n_e^A^T + n_B n_e^B^T, stored as its four vectors.
        self.edge_i, self.edge_j = i[A], j[A]
        self.edge_nA, self.edge_neA = n_face[A], n_edge[A]
        self.edge_nB, self.edge_neB = n_face[B], n_edge[B]
        self.edge_len = np.linalg.norm(V[self.edge_j] - V[self.edge_i], axis=1)
        self.center_of_mass = ((a + b + c) * np.einsum("ij,ij->i", a, np.cross(b, c))[:, None]).sum(0) \
            / (24 * self.volume)

    @classmethod
    def from_stl(cls, path, scale=1.0, *, mass=None, density=None):
        """Load a binary STL. Give either the total mass or the density."""
        vertices, faces = mesh_from_triangles(load_stl(path, scale))
        if density is None:                        # pick the density that gives this mass
            density = mass / cls(vertices, faces, 1.0).volume
        return cls(vertices, faces, density)

    def _terms(self, x):
        """Per-edge and per-face quantities for one field point x (3,)."""
        r = self.vertices - x                          # vertex positions relative to x
        d = np.linalg.norm(r, axis=1)                  # distances to vertices

        # Edge line factor L_e = ln((r_i + r_j + e_ij) / (r_i + r_j - e_ij)), and
        # r_e = vector from x to a point on the edge (vertex i).
        s = d[self.edge_i] + d[self.edge_j]
        L = np.log((s + self.edge_len) / (s - self.edge_len))
        r_e = r[self.edge_i]

        # Signed solid angle of each face seen from x (Van Oosterom & Strackee), and
        # r_f = vector from x to a point on the face (vertex 0).
        r1, r2, r3 = r[self.faces[:, 0]], r[self.faces[:, 1]], r[self.faces[:, 2]]
        d1, d2, d3 = d[self.faces[:, 0]], d[self.faces[:, 1]], d[self.faces[:, 2]]
        num = np.einsum("ij,ij->i", r1, np.cross(r2, r3))
        den = (d1 * d2 * d3 + d1 * np.einsum("ij,ij->i", r2, r3)
               + d2 * np.einsum("ij,ij->i", r3, r1) + d3 * np.einsum("ij,ij->i", r1, r2))
        omega = 2 * np.arctan2(num, den)
        return L, r_e, omega, r1

    def _accel_one(self, x):
        L, r_e, omega, r_f = self._terms(x)
        # E_e r_e = n_A (n_e^A . r_e) + n_B (n_e^B . r_e);  F_f r_f = n_f (n_f . r_f)
        E_r = (self.edge_nA * np.einsum("ij,ij->i", self.edge_neA, r_e)[:, None]
               + self.edge_nB * np.einsum("ij,ij->i", self.edge_neB, r_e)[:, None])
        F_r = self.face_normals * np.einsum("ij,ij->i", self.face_normals, r_f)[:, None]
        # a = grad U_ws = -G sigma sum_e L_e E_e r_e + G sigma sum_f omega_f F_f r_f
        return self.G_sigma * (-(L[:, None] * E_r).sum(0) + (omega[:, None] * F_r).sum(0))

    def _potential_one(self, x):
        L, r_e, omega, r_f = self._terms(x)
        # U_ws = 1/2 G sigma sum_e L_e r_e.E_e.r_e - 1/2 G sigma sum_f omega_f r_f.F_f.r_f
        rEr = (np.einsum("ij,ij->i", self.edge_nA, r_e) * np.einsum("ij,ij->i", self.edge_neA, r_e)
               + np.einsum("ij,ij->i", self.edge_nB, r_e) * np.einsum("ij,ij->i", self.edge_neB, r_e))
        rFr = np.einsum("ij,ij->i", self.face_normals, r_f) ** 2
        U_ws = 0.5 * self.G_sigma * (np.sum(L * rEr) - np.sum(omega * rFr))
        return -U_ws

    def _solid_angle_one(self, x):
        return self._terms(x)[2].sum()

    def accel(self, r):
        return _per_point(self._accel_one, r)

    def potential(self, r):
        return _per_point(self._potential_one, r)

    def inside(self, r):
        """Sum of face solid angles is 4 pi inside the body and 0 outside (W&S Eq. 8)."""
        return _per_point(self._solid_angle_one, r) > 2 * np.pi


def _per_point(f, r):
    """Apply f (one point -> result) to r of shape (3,) or (N, 3)."""
    r = np.asarray(r, dtype=float)
    if r.ndim == 1:
        return f(r)
    return np.array([f(x) for x in r])


def mesh_from_triangles(triangles):
    """(T, 3, 3) triangle soup (as in an STL) -> shared vertices (n, 3) and faces (T, 3)."""
    vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return vertices, faces.reshape(-1, 3)


def load_stl(path, scale=1.0):
    """Read a binary STL file. Returns (T, 3, 3) triangle vertices, multiplied by scale."""
    raw = open(path, "rb").read()
    n = int.from_bytes(raw[80:84], "little")
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(raw, dtype=record, count=n, offset=84)["v"].astype(float) * scale


def save_stl(path, vertices, faces, scale=1.0):
    """Write a binary STL (vertices divided by scale, to keep the source's units)."""
    tri = (vertices[faces] / scale).astype("<f4")
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(faces), dtype=record)
    data["normal"], data["v"] = normals, tri
    with open(path, "wb") as f:
        f.write(b"binary STL".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(data.tobytes())


# --- Mascon model (replaced by Polyhedron; kept for reference) ---------------
# class Mascon:
#     """
#     Uniform-density body represented by equal point masses at grid-cell centers.
#
#     positions:  (M, 3) mascon locations [m]
#     mass:       total mass of the body [kg]
#     softening:  Plummer softening length eps [m]; use about half the grid spacing.
#                 Without it, a point just above the surface can be ~1 m from a mascon
#                 and the field spikes (errors > 100%). Each mascon's 1/d^2 pull becomes
#                 d/(d^2 + eps^2)^(3/2), i.e. a small fuzzy ball instead of a point.
#
#     Build one with from_ellipsoids() or from_mesh(), or reload saved positions with
#     Mascon(np.load(...), mass, softening).
#     """
#
#     def __init__(self, positions, mass, softening):
#         self.positions = np.asarray(positions, dtype=float)
#         self.mass = mass
#         self.gm = G * mass / len(self.positions)   # G * m_i, same for every mascon
#         self.center_of_mass = self.positions.mean(axis=0)
#         self.eps2 = softening**2
#
#     @classmethod
#     def from_ellipsoids(cls, ellipsoids, mass, spacing):
#         """ellipsoids: list of (center, semi_axes), axis-aligned, in meters."""
#         ellipsoids = [(np.asarray(c, float), np.asarray(a, float)) for c, a in ellipsoids]
#         half_extent = max(np.max(np.abs(c) + a) for c, a in ellipsoids)
#         grid = _grid(half_extent, spacing)
#
#         inside = np.zeros(len(grid), dtype=bool)
#         for c, a in ellipsoids:
#             inside |= np.sum(((grid - c) / a) ** 2, axis=1) <= 1.0
#         return cls(grid[inside], mass, 0.5 * spacing)
#
#     @classmethod
#     def from_mesh(cls, triangles, mass, spacing):
#         """triangles: (T, 3, 3) vertices of a closed, outward-facing mesh, in meters."""
#         r_vert = np.linalg.norm(triangles, axis=-1)
#         grid = _grid(r_vert.max(), spacing)
#
#         # Points beyond the farthest vertex are certainly outside, and points well
#         # inside the nearest vertex are certainly inside. Only the shell in between
#         # needs the (expensive) mesh test.
#         r = np.linalg.norm(grid, axis=1)
#         inside = r < 0.95 * r_vert.min()
#         shell = ~inside & (r <= r_vert.max())
#         inside[shell] = winding_number(grid[shell], triangles) > 0.5
#         return cls(grid[inside], mass, 0.5 * spacing)
#
#     def accel(self, r):
#         # a = -G sum_i m_i (r - r_i) / (|r - r_i|^2 + eps^2)^(3/2)
#         r = np.asarray(r, dtype=float)
#         diff = r[..., None, :] - self.positions                     # (..., M, 3)
#         d2 = np.sum(diff**2, axis=-1, keepdims=True) + self.eps2    # (..., M, 1)
#         return -self.gm * np.sum(diff / d2**1.5, axis=-2)
#
#     def potential(self, r):
#         # U = -G sum_i m_i / sqrt(|r - r_i|^2 + eps^2)   (exactly consistent with accel)
#         r = np.asarray(r, dtype=float)
#         d2 = np.sum((r[..., None, :] - self.positions) ** 2, axis=-1) + self.eps2
#         return -self.gm * np.sum(1.0 / np.sqrt(d2), axis=-1)
#
#
# def _grid(half_extent, spacing):
#     """Cubic grid of points, symmetric about the origin, covering [-half_extent, half_extent]^3."""
#     n = int(np.ceil(half_extent / spacing))
#     ticks = np.arange(-n, n + 1) * spacing
#     X, Y, Z = np.meshgrid(ticks, ticks, ticks, indexing="ij")
#     return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
#
#
# def winding_number(points, triangles, chunk=32):
#     """
#     How many times a closed mesh wraps around each point: ~1 inside, ~0 outside.
#     It is the total solid angle of all triangles seen from the point, divided by 4 pi
#     (Van Oosterom & Strackee formula for a triangle's solid angle).
#     """
#     out = np.empty(len(points))
#     for i in range(0, len(points), chunk):
#         p = points[i:i + chunk, None, None, :]           # (k, 1, 1, 3)
#         v = triangles[None] - p                          # (k, T, 3, 3) vertices relative to p
#         a, b, c = v[:, :, 0], v[:, :, 1], v[:, :, 2]
#         la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
#         num = np.einsum("ktj,ktj->kt", a, np.cross(b, c))
#         den = (la * lb * lc + np.einsum("ktj,ktj->kt", a, b) * lc
#                + np.einsum("ktj,ktj->kt", a, c) * lb + np.einsum("ktj,ktj->kt", b, c) * la)
#         out[i:i + chunk] = np.sum(2 * np.arctan2(num, den), axis=1) / (4 * np.pi)
#     return out


# --- Self-check -------------------------------------------------------------
if __name__ == "__main__":
    # A cube of side 2 m, density 1000 kg/m^3: 8 vertices, 12 triangles, outward normals.
    cube_v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    cube_f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],    # x = -1, x = +1
                       [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],    # y = -1, y = +1
                       [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])   # z = -1, z = +1
    cube = Polyhedron(cube_v, cube_f, density=1000.0)
    print(f"cube: volume {cube.volume} m^3 (expect 8), mass {cube.mass} kg")

    # 1. Compare with direct volume integration, a = G sigma int (s - x)/|s - x|^3 dV,
    #    using Gauss-Legendre quadrature (very accurate for points not too close).
    nodes, weights = np.polynomial.legendre.leggauss(60)
    S = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    W = np.einsum("i,j,k->ijk", weights, weights, weights).reshape(-1)
    print("\n1. polyhedron vs direct volume integration (relative error)")
    for x in [[3, 0, 0], [1.5, 0.2, -0.3], [1.2, 1.3, 0.4], [0.5, 0.3, 4.0]]:
        diff = S - np.array(x, float)
        a_int = G * cube.density * np.sum(W[:, None] * diff / np.linalg.norm(diff, axis=1, keepdims=True) ** 3, 0)
        a_poly = cube.accel(x)
        print(f"   x = {x}:  {np.linalg.norm(a_poly - a_int) / np.linalg.norm(a_int):.1e}")

    # 2. Far away, any body looks like a point mass (error falls off like (size/r)^2).
    print("\n2. polyhedron vs point mass far away (relative error)")
    ref = PointMass(G * cube.mass)
    for dist in [10, 100, 1000]:
        x = dist * np.array([0.6, 0.48, 0.64])
        print(f"   r = {dist:5d} m:  {np.linalg.norm(cube.accel(x) - ref.accel(x)) / np.linalg.norm(ref.accel(x)):.1e}")

    # 3. a = -grad U (finite difference), and 4. the inside test.
    x, h = np.array([1.4, -0.7, 1.1]), 1e-5
    grad = np.array([(cube.potential(x + h * e) - cube.potential(x - h * e)) / (2 * h) for e in np.eye(3)])
    print(f"\n3. |a + grad U| / |a| = {np.linalg.norm(cube.accel(x) + grad) / np.linalg.norm(cube.accel(x)):.1e}")
    print(f"4. inside: center {cube.inside([0, 0, 0])}, just inside {cube.inside([0.99, 0.5, 0])}, "
          f"just outside {cube.inside([1.01, 0.5, 0])}")
