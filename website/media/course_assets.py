"""3D model and CAD files of the team's printable terrain course (courses/course2.npz) for the website.

The course is a design: a 2.5 x 2.5 m height map on a 5 mm grid (10 x 10 tiles of 250 mm, smooth
bumps up to 95 mm on a 2 mm base plate, so 97 mm above the floor), made by sim/tb3sim/terrain.py.
Nothing in the repo shows it was printed or driven on.

    python website/media/course_assets.py

Writes
  docs/assets/model/course2.glb      the whole course at real scale (metres, glTF Y-up), top surface
                                     decimated for the web, with a baked texture (light height ramp,
                                     10 mm contours, the 250 mm tile grid) and the 2 mm base plate
  docs/assets/cad/tile_r7_c5.stl     the tile holding the peak, written by the team's own export code
                                     (terrain.tile_mesh + terrain._write_stl, as `export-tiles` does)
  docs/assets/cad/course2.npz        the design file itself (byte copy of courses/course2.npz)
  docs/assets/cad/course2_layout.png tile map (r<row>c<col>, row 0 = lowest y, as the STL names; the page
                                     shows course2_layout.webp, the enlarged view the PNG),
                                     10 mm contours and the robot start pose of each path, deck style
All 100 tiles: `cd sim && python -m tb3sim.terrain export-tiles course2 --out <folder>`.
"""
import json
import shutil
import struct
import sys
from pathlib import Path

import fast_simplification
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mediastyle as S  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "sim"))
from tb3sim import terrain  # noqa: E402  (numpy/scipy only)

MODEL = ROOT / "docs" / "assets" / "model" / "course2.glb"
CAD = ROOT / "docs" / "assets" / "cad"
META = Path(__file__).with_name("renders") / "course2.json"
PEAK_TILE = (7, 5)              # row, col of the tile with the highest point (checked below)
TARGET_FACES = 60_000           # top surface after decimation
# light sequential ramp (height -> colour), deck paper to the deck's light blues (style.py SEQ_BLUE)
RAMP = [(0.000, "#E9E6DF"), (0.020, "#DDE4EC"), (0.045, "#B6D5F8"), (0.070, "#84B9F3"), (0.097, "#338CED")]
BASE_COLOR = "#D9D6CE"
TEX_FACTOR = 0.62               # multiplies the texture (albedo) so the site viewer's bright lights do not wash it out


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ramp(z):
    zs = np.array([p for p, _ in RAMP])
    cols = np.array([[v / 255 for v in S.rgb(h)] for _, h in RAMP])
    return np.stack([np.interp(z, zs, cols[:, k]) for k in range(3)], -1)


# ------------------------------------------------------------------ STL tile, design file
def sample_tile(c):
    h, res = c["h"] + c["base"], c["res"]
    n = int(round(terrain.TILE / res))
    r, col = PEAK_TILE
    z = h[r * n:(r + 1) * n + 1, col * n:(col + 1) * n + 1]
    assert np.isclose(z.max(), h.max()), "the peak is not in the chosen tile"
    out = CAD / f"tile_r{r}_c{col}.stl"
    terrain._write_stl(out, terrain.tile_mesh(z, res))          # exactly what export_tiles writes
    tris = (out.stat().st_size - 84) // 50
    return dict(file=f"assets/cad/{out.name}", triangles=int(tris), size_kb=round(out.stat().st_size / 1024, 1),
                tile=f"r{r}c{col}", x_m=[col * terrain.TILE, (col + 1) * terrain.TILE],
                y_m=[r * terrain.TILE, (r + 1) * terrain.TILE], max_height_mm=round(float(z.max()) * 1000, 1),
                units="mm (binary STL, as slicers expect)")


# ------------------------------------------------------------------ GLB
def top_mesh(c):
    h, res = c["h"] + c["base"], c["res"]
    ny, nx = h.shape
    X, Y = np.meshgrid(np.arange(nx) * res, np.arange(ny) * res)
    v = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    f = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])        # counter-clockwise from +z
    vs, fs = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32),
                                          target_reduction=1 - TARGET_FACES / len(f))
    vs, fs = restore_corners(np.asarray(vs, float), np.asarray(fs, np.int64), h, res)
    return vs, fs, h, res


def restore_corners(v, f, h, res):
    """Decimation can cut the flat corners off the square (by a few mm); fill each notch with a fan of
    triangles from the true corner so the surface meets the base-plate walls exactly."""
    ny, nx = h.shape
    W, H = (nx - 1) * res, (ny - 1) * res
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = uniq[cnt == 1]                                    # boundary edges: used by one face only
    new_v, new_f = [v], [f]
    n = len(v)
    tol, near = 1e-6, 0.10
    for (cx, cy), z in [((0, 0), h[0, 0]), ((W, 0), h[0, -1]), ((W, H), h[-1, -1]), ((0, H), h[-1, 0])]:
        if np.hypot(v[:, 0] - cx, v[:, 1] - cy).min() < tol:
            continue
        added = False
        for a, b in bnd:
            pa, pb = v[a], v[b]
            if max(np.hypot(pa[0] - cx, pa[1] - cy), np.hypot(pb[0] - cx, pb[1] - cy)) > near:
                continue
            if (abs(pa[0] - cx) < tol and abs(pb[0] - cx) < tol) or (abs(pa[1] - cy) < tol and abs(pb[1] - cy) < tol):
                continue                                    # an edge along the side of the square
            cross = (pb[0] - pa[0]) * (cy - pa[1]) - (pb[1] - pa[1]) * (cx - pa[0])
            new_f.append(np.array([[a, b, n] if cross > 0 else [b, a, n]]))
            added = True
        if added:
            new_v.append(np.array([[cx, cy, z]]))
            n += 1
    return np.concatenate(new_v), np.concatenate(new_f)


def vertical_error(vs, fs, h, res):
    """Max / RMS |height of the decimated surface - design height| on the 5 mm grid (mm)."""
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(vs[:, 0], vs[:, 1], fs)
    ny, nx = h.shape
    X, Y = np.meshgrid(np.arange(nx) * res, np.arange(ny) * res)
    zi = mtri.LinearTriInterpolator(tri, vs[:, 2])(X, Y)
    err = np.abs(np.asarray(zi.filled(np.nan)) - h)
    return float(np.nanmax(err) * 1000), float(np.sqrt(np.nanmean(err ** 2)) * 1000), int(np.isnan(err).sum())


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])          # area-weighted
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def plate(W, H, base):
    """Base plate: 4 side walls (0 -> base) and the bottom, flat-shaded (own vertices per face)."""
    quads = [  # corners counter-clockwise seen from outside, normal
        ([(0, 0, 0), (W, 0, 0), (W, 0, base), (0, 0, base)], (0, -1, 0)),
        ([(W, 0, 0), (W, H, 0), (W, H, base), (W, 0, base)], (1, 0, 0)),
        ([(W, H, 0), (0, H, 0), (0, H, base), (W, H, base)], (0, 1, 0)),
        ([(0, H, 0), (0, 0, 0), (0, 0, base), (0, H, base)], (-1, 0, 0)),
        ([(0, 0, 0), (0, H, 0), (W, H, 0), (W, 0, 0)], (0, 0, -1)),
    ]
    v, n, f = [], [], []
    for corners, nn in quads:
        k = len(v)
        v += corners
        n += [nn] * 4
        f += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return np.array(v, float), np.array(n, float), np.array(f, np.int64)


def texture_jpeg(h, res, size=1024, quality=90):
    """Top-surface texture (sRGB JPEG): the height ramp, 10 mm contours and the tile grid. Image row 0 is
    the course's far edge (y = H), so a vertex at (x, y) samples (u, v) = (x / W, 1 - y / H)."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ny, nx = h.shape
    W, H = (nx - 1) * res, (ny - 1) * res
    zs = np.array([p for p, _ in RAMP]) / RAMP[-1][0]
    cmap = LinearSegmentedColormap.from_list("ramp", list(zip(zs, [c for _, c in RAMP])))
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(h * 1000, origin="lower", extent=[0, W, 0, H], cmap=cmap, vmin=0, vmax=RAMP[-1][0] * 1000,
              interpolation="bilinear")
    X, Y = np.meshgrid(np.arange(nx) * res, np.arange(ny) * res)
    ax.contour(X, Y, h * 1000, levels=np.arange(10, 100, 10), colors=S.TEXT2, linewidths=0.55, alpha=0.5)
    for k in range(1, int(round(W / terrain.TILE))):
        ax.axvline(k * terrain.TILE, color=S.TEXT, lw=0.7, alpha=0.32)
    for k in range(1, int(round(H / terrain.TILE))):
        ax.axhline(k * terrain.TILE, color=S.TEXT, lw=0.7, alpha=0.32)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    from PIL import Image
    im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    assert im.size == (size, size), im.size
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


def zup_to_yup(a):
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)


def write_glb(path, prims, texture=None):
    """Minimal glTF 2.0 binary writer. prims: dicts with position, normal, indices, optional uv,
    optional color (linear RGB 0-1), material index. Materials are fixed below; texture (JPEG bytes)
    becomes material 0's base colour."""
    blob = bytearray()
    views, accessors = [], []

    def add(arr, target, comp, typ, normalized=False, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        raw = np.ascontiguousarray(arr).tobytes()
        blob.extend(raw)
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(raw), target=target))
        acc = dict(bufferView=len(views) - 1, componentType=comp, count=int(arr.shape[0]), type=typ)
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    gl_prims = []
    for p in prims:
        attrs = dict(POSITION=add(p["position"].astype(np.float32), 34962, 5126, "VEC3", minmax=True),
                     NORMAL=add(p["normal"].astype(np.float32), 34962, 5126, "VEC3"))
        if "uv" in p:
            attrs["TEXCOORD_0"] = add(p["uv"].astype(np.float32), 34962, 5126, "VEC2")
        if "color" in p:
            rgba = np.concatenate([np.round(p["color"] * 255), np.full((len(p["color"]), 1), 255)], 1)
            attrs["COLOR_0"] = add(rgba.astype(np.uint8), 34962, 5121, "VEC4", normalized=True)
        idx = p["indices"].ravel()
        big = idx.max() > 65535
        ind = add(idx.astype(np.uint32 if big else np.uint16), 34963, 5125 if big else 5123, "SCALAR")
        gl_prims.append(dict(attributes=attrs, indices=ind, material=p["material"]))
    extra = {}
    if texture is not None:
        while len(blob) % 4:
            blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(texture)))
        blob.extend(texture)
        extra = dict(images=[dict(bufferView=len(views) - 1, mimeType="image/jpeg", name="course2 height ramp")],
                     samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                     textures=[dict(source=0, sampler=0)])
    base_lin = [float(x) for x in srgb_to_linear([v / 255 for v in S.rgb(BASE_COLOR)])] + [1.0]
    pbr0 = dict(baseColorFactor=[TEX_FACTOR, TEX_FACTOR, TEX_FACTOR, 1], metallicFactor=0.0, roughnessFactor=0.88)
    if texture is not None:
        pbr0["baseColorTexture"] = dict(index=0)
    doc = dict(
        asset=dict(version="2.0", generator="website/media/course_assets.py",
                   copyright="terrain design: courses/course2.npz (team repository)"),
        scene=0, scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, name="course2")],
        meshes=[dict(name="course2 (2.5 x 2.5 m, real scale)", primitives=gl_prims)],
        materials=[dict(name="terrain surface (colour = height; 10 mm contours; 250 mm tiles)", pbrMetallicRoughness=pbr0),
                   dict(name="2 mm base plate", pbrMetallicRoughness=dict(
                        baseColorFactor=base_lin, metallicFactor=0.0, roughnessFactor=0.92))],
        accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(blob))], **extra)
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def make_glb(c):
    vs, fs, h, res = top_mesh(c)
    emax, erms, nan = vertical_error(vs, fs, h, res)
    nrm = vertex_normals(vs, fs)
    W, H = (h.shape[1] - 1) * res, (h.shape[0] - 1) * res
    pv, pn, pf = plate(W, H, c["base"])
    uv = np.column_stack([vs[:, 0] / W, 1 - vs[:, 1] / H])
    tex = texture_jpeg(h, res)
    # glTF is Y-up: (x, y, z) -> (x, z, -y); centre the course on the origin
    shift = np.array([W / 2, H / 2, 0.0])
    prims = [dict(position=zup_to_yup(vs - shift), normal=zup_to_yup(nrm), indices=fs, uv=uv, material=0),
             dict(position=zup_to_yup(pv - shift), normal=zup_to_yup(pn), indices=pf, material=1)]
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    write_glb(MODEL, prims, texture=tex)
    return dict(file="assets/model/course2.glb", size_kb=round(MODEL.stat().st_size / 1024, 1),
                triangles=int(len(fs) + len(pf)), top_vertices=int(len(vs)), texture_px=1024,
                texture_kb=round(len(tex) / 1024, 1),
                source_triangles=int(2 * (h.shape[0] - 1) * (h.shape[1] - 1)),
                extent_m=[round(W, 3), round(H, 3), round(float(h.max()), 4)],
                max_vertical_error_mm=round(emax, 3), rms_vertical_error_mm=round(erms, 4), uncovered_grid_points=nan,
                frame="glTF Y-up, metres; course centred on the origin (course x -> x, course y -> -z, height -> y)")


# ------------------------------------------------------------------ layout picture (deck style)
def layout_png(c, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    for f in (S.REGULAR, S.SEMIBOLD):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": "Inter", "font.size": 12, "text.color": S.TEXT,
                         "axes.labelcolor": S.TEXT2, "xtick.color": S.TEXT2, "ytick.color": S.TEXT2,
                         "axes.edgecolor": S.AXIS})
    h, res, base = c["h"] + c["base"], c["res"], c["base"]
    nx, ny = c["tiles"]
    W, H = nx * terrain.TILE, ny * terrain.TILE
    zs = np.array([p for p, _ in RAMP]) / RAMP[-1][0]
    cmap = LinearSegmentedColormap.from_list("ramp", list(zip(zs, [col for _, col in RAMP])))
    fig = plt.figure(figsize=(8.0, 6.9), dpi=200, facecolor=S.PAPER)
    ax = fig.add_axes([0.09, 0.14, 0.71, 0.72], facecolor=S.PAPER)
    cax = fig.add_axes([0.855, 0.25, 0.022, 0.5])
    im = ax.imshow(h * 1000, origin="lower", extent=[0, W, 0, H], cmap=cmap, vmin=0, vmax=RAMP[-1][0] * 1000,
                   interpolation="bilinear")
    X, Y = np.meshgrid(np.arange(h.shape[1]) * res, np.arange(h.shape[0]) * res)
    ax.contour(X, Y, h * 1000, levels=np.arange(10, 100, 10), colors=S.TEXT2, linewidths=0.35, alpha=0.55)
    for k in range(nx + 1):
        inner = 0 < k < nx
        ax.plot([k * terrain.TILE] * 2, [0, H], color=S.TEXT, lw=0.5 if inner else 0.9, alpha=0.45 if inner else 0.8)
    for k in range(ny + 1):
        inner = 0 < k < ny
        ax.plot([0, W], [k * terrain.TILE] * 2, color=S.TEXT, lw=0.5 if inner else 0.9, alpha=0.45 if inner else 0.8)
    for r in range(ny):
        for col in range(nx):
            peak = (r, col) == PEAK_TILE
            ax.text((col + 0.5) * terrain.TILE, (r + 0.5) * terrain.TILE, f"r{r}c{col}", ha="center", va="center",
                    fontsize=6.8, color=S.TEXT if peak else S.TEXT2, fontweight="semibold" if peak else "normal")
    iy, ix = np.unravel_index(np.argmax(h), h.shape)
    ax.plot(ix * res, iy * res, marker="^", ms=6, color=S.TEXT, mec=S.CARD, mew=0.8, zorder=5)
    ax.annotate(f"peak {h.max() * 1000:.0f} mm (tile r{PEAK_TILE[0]}c{PEAK_TILE[1]})", (ix * res, iy * res - 0.03),
                xytext=(-0.05, 2.62), fontsize=9, color=S.TEXT, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=S.TEXT, lw=0.7, shrinkA=2, shrinkB=4))
    # start pose of each shared path: label position relative to the start point (m), alignment
    place = {"eight": ((0.05, -0.15), "left", "figure-eight"), "star": ((-0.06, 0.0), "right", "star*"),
             "sine": ((0.0, -0.16), "center", "sine"), "spiral": ((0.0, 0.13), "center", "spiral")}
    for traj, (sx, sy, yaw) in c["starts"].items():
        dx, dy = 0.2 * np.cos(yaw), 0.2 * np.sin(yaw)
        ax.annotate("", (sx + dx, sy + dy), (sx, sy),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.5", color=S.ACCENT, lw=1.6))
        ax.plot(sx, sy, "o", ms=4.5, color=S.ACCENT, mec=S.CARD, mew=0.8)
        (ox, oy), ha, txt = place.get(traj, ((0.05, 0.0), "left", traj))
        ax.text(sx + ox, sy + oy, txt, fontsize=9.5, color=S.TEXT, ha=ha, va="center", fontweight="semibold")
    ax.set_xlim(-0.72, W + 0.78)
    ax.set_ylim(-0.42, H + 0.45)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, course frame)", fontsize=10)
    ax.set_ylabel("y (m, course frame)", fontsize=10)
    ax.set_xticks(np.arange(0, W + 0.01, 0.5))
    ax.set_yticks(np.arange(0, H + 0.01, 0.5))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_bounds(0, H)
    ax.spines["bottom"].set_bounds(0, W)
    ax.tick_params(length=3, labelsize=9)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("height above the floor, incl. 2 mm base (mm)", color=S.TEXT2, fontsize=9.5)
    cb.outline.set_edgecolor(S.AXIS)
    cb.ax.tick_params(color=S.AXIS, labelcolor=S.TEXT2, labelsize=9)
    fig.text(0.09, 0.945, "Terrain course2: tile layout (design, not printed)", fontsize=14, fontweight="semibold",
             color=S.TEXT, ha="left")
    fig.text(0.09, 0.905, f"{nx} × {ny} tiles of {terrain.TILE * 1000:.0f} mm on a 5 mm grid, 10 mm contours; "
             "violet arrow = robot start (centre, heading) of each path", fontsize=9.5, color=S.TEXT2, ha="left")
    fig.text(0.09, 0.025, "* placed for the full-size star; the star path was halved on Dec 6, after the course was "
             "designed.\nTile files: tile_r<row>_c<col>.stl (row 0 = lowest y), written by sim/tb3sim/terrain.py "
             "export-tiles.", fontsize=8.5, color=S.TEXT2, ha="left", va="bottom", linespacing=1.45)
    fig.savefig(out, dpi=200, facecolor=S.PAPER)
    plt.close(fig)
    from PIL import Image
    w, hh = Image.open(out).size
    return dict(file=f"assets/cad/{out.name}", width=w, height=hh, size_kb=round(out.stat().st_size / 1024, 1),
                **layout_webp(out))


def layout_webp(png):
    """The copy the page shows: lossy WebP (quality 85, opaque so RGB), about a third of the PNG's bytes. The PNG
    stays, lossless, for the enlarged view."""
    from PIL import Image
    out = png.with_suffix(".webp")
    Image.open(png).convert("RGB").save(out, "WEBP", quality=85, method=6)
    return dict(webp=f"assets/cad/{out.name}", webp_kb=round(out.stat().st_size / 1024, 1))


def main():
    c = terrain.load_course("course2")
    CAD.mkdir(parents=True, exist_ok=True)
    info = dict(source="courses/course2.npz", peak_mm=round(float((c["h"] + c["base"]).max()) * 1000, 1),
                tiles=[int(x) for x in c["tiles"]], tile_mm=terrain.TILE * 1000, base_mm=c["base"] * 1000)
    info["tile"] = sample_tile(c)
    shutil.copyfile(ROOT / "courses" / "course2.npz", CAD / "course2.npz")
    info["design_file"] = dict(file="assets/cad/course2.npz", size_kb=round((CAD / "course2.npz").stat().st_size / 1024, 1))
    info["layout"] = layout_png(c, CAD / "course2_layout.png")
    info["glb"] = make_glb(c)
    META.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(info, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    META.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
