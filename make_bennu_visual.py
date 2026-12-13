"""
Display-only Bennu mesh for the renderer. Physics and gravity never see it.

MuJoCo smooths normals across an STL's shared vertices, which blurs ridges and craters.
Here every triangle gets its own three vertices, so each face is shaded flat. Each vertex
also gets a texture coordinate equal to its normalized distance from the center, which
indexes a colormap strip: the "height" material in bennu.xml uses it, the plain
"regolith" material ignores it.

    python make_bennu_visual.py         writes assets/bennu_3000_facets.obj and
                                        assets/height_colormap.png
"""
import numpy as np
import matplotlib
import imageio.v3 as iio
from gravity import load_stl

MESH_FILE = "assets/bennu_3000.stl"          # same mesh as the asteroid geom in bennu.xml
OBJ_FILE = "assets/bennu_3000_facets.obj"
CMAP_FILE = "assets/height_colormap.png"
CMAP = "viridis"

tri = load_stl(MESH_FILE, 1.0)               # keep km, like the STL; bennu.xml scales both
radius = np.linalg.norm(tri, axis=2)         # (T, 3) distance of each vertex from the center
height = (radius - radius.min()) / (radius.max() - radius.min())
u = 0.005 + 0.99 * height                    # stay off the strip's ends (texture wraps)

with open(OBJ_FILE, "w") as f:
    f.write(f"# flat-shaded copy of {MESH_FILE}, made by make_bennu_visual.py\n")
    f.writelines(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in tri.reshape(-1, 3))
    f.writelines(f"vt {ui:.5f} 0.5\n" for ui in u.ravel())
    f.writelines(f"f {i}/{i} {i + 1}/{i + 1} {i + 2}/{i + 2}\n" for i in range(1, 3 * len(tri), 3))

strip = matplotlib.colormaps[CMAP](np.linspace(0, 1, 256))[:, :3]
iio.imwrite(CMAP_FILE, (np.tile(strip, (2, 1, 1)) * 255).astype(np.uint8))

print(f"wrote {OBJ_FILE} ({len(tri)} faces) and {CMAP_FILE}")
print(f"height colors span r = {radius.min() * 1000:.1f} m ({CMAP} dark) "
      f"to {radius.max() * 1000:.1f} m ({CMAP} bright)")
