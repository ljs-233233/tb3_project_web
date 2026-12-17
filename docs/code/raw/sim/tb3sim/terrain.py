"""Uneven terrain for the Burger: smooth printable height-map patches on a flat floor.

A patch is a Gaussian-filtered random height map whose border ramps down to the
floor. Each patch must satisfy limits that let the real robot drive over it:
    peak                 highest point (default 100 mm)
    slope_max            steepest slope (default 15 deg)
    kappa_max            sharpest crest curvature (default 2 /m). The Burger's
                         base plate is only 8-10 mm above the ground
                         (burger_base.stl); a crest between the wheels (16 cm
                         apart) touches it once the curvature passes ~2.5 /m.
The Gaussian width sigma is raised until the limits hold (wider = gentler);
if none works, the peak is lowered. Heights are >= 0, since a print sits on the floor.
With reach=True (the steep patches) the peak is instead raised until the steepest
slope reaches slope_max: under the curvature limit a bump's steepest slope grows
with its height (~ sqrt(peak * kappa)), so 15 deg needs ~90-130 mm of height.
15 deg is close to the Burger's forward tip angle (~17.5 deg standing still, less
when braking downhill; see tb3_tracking/tip_guard.py).

The fine grid (5 mm) is the single source of truth: the simulation samples it
every 2 cm, and the 3D-printed tiles (0.25 m x 0.25 m) are cut from it.

The training world is one big height map: a grid of patches separated by flat
corridors, where every episode starts (the robot always starts on flat ground).

Terminal:
    python -m tb3sim.terrain stats                   # limits of a default patch
    python -m tb3sim.terrain world --png out.png     # picture of the training world
    python -m tb3sim.terrain course course2 --tiles 10 10 --seed 0  # printable course -> courses/course2.npz
    python -m tb3sim.terrain export-tiles course2    # STL per tile + layout.png -> runs/terrain/course2/
(courses/course1.npz is the earlier 50 mm / 12 deg course, kept for reference.)
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

RES_FINE = 0.005                  # m, master grid (print resolution)
SIM_RES = 0.02                    # m, simulation height-field cell
TILE = 0.25                       # m, printed tile edge
PEAK = 0.10                       # m (starting peak; reach=True may raise it to PEAK_MAX)
PEAK_MAX = 0.14                   # m
SLOPE_MAX = 15.0                  # deg
KAPPA_MAX = 2.0                   # 1/m, crest curvature limit (ground clearance)
BORDER = 0.7                      # m, ramp from the floor to the full terrain (wide enough for 100+ mm)
FLAT_RADIUS = 0.15                # m, a start spot is flat if everything this close is floor
FLAT_EPS = 1e-4                   # m, "floor" means height below this


def _smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)       # zero slope and curvature at both ends


def patch_stats(h, res):
    """(max slope deg, max crest curvature 1/m, peak m) of a height grid."""
    gy, gx = np.gradient(h, res)
    hyy, hyx = np.gradient(gy, res)
    hxy, hxx = np.gradient(gx, res)
    tr, det = hxx + hyy, hxx * hyy - 0.5 * (hxy + hyx) ** 2
    lam_min = tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0.0))   # most convex direction
    return float(np.degrees(np.arctan(np.hypot(gx, gy).max()))), float(max(0.0, -lam_min.min())), float(h.max())


def _shape(noise, sigma, res, border):
    f = gaussian_filter(noise, sigma / res, mode="reflect")
    f = (f - f.min()) / (f.max() - f.min())
    ny, nx = f.shape
    wy = _smootherstep(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) * res / border)
    wx = _smootherstep(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) * res / border)
    h = f * wy[:, None] * wx[None, :]
    return h / h.max()


def make_patch(seed, size=(2.5, 2.5), peak=PEAK, slope_max=SLOPE_MAX, kappa_max=KAPPA_MAX,
               border=BORDER, res=RES_FINE, reach=False):
    """Height grid [ny, nx] (m) on a res grid covering size (x, y) meters, plus info.
    Smallest sigma that meets the limits (= most varied terrain); the peak is
    lowered in 5 % steps if even sigma = 1 m fails. reach=True: raise the peak in
    7 % steps (up to PEAK_MAX) until the steepest slope is within 0.3 deg of slope_max."""
    nx, ny = (int(round(s / res)) + 1 for s in size)
    noise = np.random.default_rng(seed).normal(size=(ny, nx))

    def ok(sigma, pk):
        s, k, _ = patch_stats(pk * _shape(noise, sigma, res, border), res)
        return s <= slope_max and k <= kappa_max

    def build(pk):
        while not ok(1.0, pk):
            pk *= 0.95
            if pk < 0.002:
                raise ValueError("no terrain meets the limits; widen the border")
        lo, hi = 0.03, 1.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if ok(mid, pk) else (mid, hi)
        h = pk * _shape(noise, hi, res, border)
        return h, hi, patch_stats(h, res)

    h, sigma, (s, k, p) = build(peak)
    pk = peak
    while reach and s < slope_max - 0.3 and pk * 1.07 <= PEAK_MAX:
        pk *= 1.07
        h2, sigma2, st2 = build(pk)
        if st2[0] <= s:                    # the border limit capped the peak: no gain
            break
        h, sigma, (s, k, p) = h2, sigma2, st2
    return h, dict(seed=seed, sigma=sigma, peak=p, max_slope_deg=s, max_curvature=k, border=border)


# ---------------------------------------------------------------- training world
@dataclass
class World:
    """Height grid h[iy, ix] at point (x0 + ix*res, y0 + iy*res); flat[iy, ix] marks
    points where the robot may start (floor within FLAT_RADIUS)."""
    h: np.ndarray
    res: float
    x0: float
    y0: float
    flat: np.ndarray
    patches: list          # dicts: x, y (lower-left corner), size, peak, info

    @property
    def size(self):
        return (self.h.shape[1] - 1) * self.res, (self.h.shape[0] - 1) * self.res


def flat_mask(h, res, radius=FLAT_RADIUS):
    r = int(np.ceil(radius / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_erosion(h < FLAT_EPS, structure=(xx ** 2 + yy ** 2) <= r * r, border_value=1)


def make_world(seed=0, n=4, patch=2.5, corridor=1.0, peaks=(0.03, 0.05, 0.07, PEAK), margin=3.0,
               res=SIM_RES):
    """n x n patches of `patch` m with `corridor` m of flat floor between them and
    `margin` m of flat floor around the whole grid (so no path runs off the map),
    centered on the origin. Peaks cycle through `peaks` (gentle to full height);
    patches with peak >= PEAK are steepened to the full slope_max (reach=True).
    Seed 0 is the training world; other seeds are held-out test worlds."""
    step = int(round(res / RES_FINE))                    # fine points per sim cell
    pitch = patch + corridor
    size = n * pitch - corridor + 2 * margin
    N = int(round(size / res)) + 1
    h = np.zeros((N, N))
    x0 = y0 = -size / 2
    patches = []
    rng = np.random.default_rng(seed)
    for i in range(n):
        for j in range(n):
            pk = peaks[(i * n + j) % len(peaks)]
            fine, info = make_patch(int(rng.integers(1 << 31)), (patch, patch), peak=pk, reach=pk >= PEAK)
            coarse = fine[::step, ::step]
            ix = int(round((margin + j * pitch) / res))
            iy = int(round((margin + i * pitch) / res))
            h[iy:iy + coarse.shape[0], ix:ix + coarse.shape[1]] = coarse
            patches.append(dict(x=x0 + ix * res, y=y0 + iy * res, size=patch, peak=pk, info=info))
    return World(h=h, res=res, x0=x0, y0=y0, flat=flat_mask(h, res), patches=patches)


# ------------------------------------------------------------------ placement
def start_candidates(world, near=1.0):
    """Flat points (robot may start there) within `near` m of terrain: [K, 2] xy."""
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(world.h < FLAT_EPS) * world.res     # m to the nearest terrain point
    iy, ix = np.nonzero(world.flat & (dist <= near))
    return np.stack([world.x0 + ix * world.res, world.y0 + iy * world.res], 1)


def transform_ref(ref, phi, offset, xp=np):
    """Reference rows (x, y, xdot, ydot, theta, thetadot) rotated by phi, then shifted."""
    c, s = xp.cos(phi), xp.sin(phi)
    x, y, vx, vy = ref[..., 0], ref[..., 1], ref[..., 2], ref[..., 3]
    return xp.stack([c * x - s * y + offset[0], s * x + c * y + offset[1], c * vx - s * vy, s * vx + c * vy,
                     ref[..., 4] + phi, ref[..., 5]], -1)


def place_path(ref, world, rng, l_point=0.10, n_try=256, edge=0.5, cand=None, flat_path=False):
    """Put a path (starting at the origin, heading +x) on the world for a test run:
    the robot starts on flat floor with its point l_point ahead on the path start,
    the whole path stays on the map, and as much of it as possible runs over terrain
    (flat_path=True: none of it). cand: start spots to choose from (default: flat
    floor within 0.6 m of terrain).
    Returns (ref in world frame, robot start pose (x, y, yaw), fraction over terrain)."""
    cand = start_candidates(world, near=0.6) if cand is None else cand
    W = (world.h, world.res, world.x0, world.y0)
    lo = np.array([world.x0 + edge, world.y0 + edge])
    hi = lo + np.array(world.size) - 2 * edge
    best = None
    for _ in range(n_try):
        c = cand[rng.integers(len(cand))]
        phi = rng.uniform(-np.pi, np.pi)
        th = ref[0, 4] + phi                              # robot faces along the path start
        start_pt = c + l_point * np.array([np.cos(th), np.sin(th)])
        r = transform_ref(ref, phi, start_pt - transform_ref(ref[:1], phi, np.zeros(2))[0, :2])
        if (r[:, :2] < lo).any() or (r[:, :2] > hi).any():
            continue
        frac = float((height_at(W, r[:, :2]) > 0.002).mean())
        if flat_path and frac > 0:
            continue
        if best is None or frac > best[2]:
            best = (r, np.array([c[0], c[1], th]), frac)
    if best is None:
        raise RuntimeError("could not place the path on the map")
    return best


# ----------------------------------------------------------- MuJoCo / JAX helpers
def add_to_spec(spec, world, floor_name="floor"):
    """Turn the spec's floor plane into the world's height field (same friction/material)."""
    floor = spec.geom(floor_name)
    ny, nx = world.h.shape
    top = max(float(world.h.max()), 1e-3)
    hf = spec.add_hfield(name="terrain", nrow=ny, ncol=nx,
                         size=[world.size[0] / 2, world.size[1] / 2, top, 0.05])
    hf.userdata = (world.h / top).ravel().tolist()      # row 0 = lowest y, as MuJoCo expects
    import mujoco
    floor.type = mujoco.mjtGeom.mjGEOM_HFIELD
    floor.hfieldname = "terrain"
    floor.pos = [world.x0 + world.size[0] / 2, world.y0 + world.size[1] / 2, 0.0]
    return spec


def height_at(world_arrays, xy, xp=np):
    """Bilinear height at points xy [..., 2]; world_arrays = (h, res, x0, y0)."""
    h, res, x0, y0 = world_arrays
    ny, nx = h.shape
    fx = xp.clip((xy[..., 0] - x0) / res, 0, nx - 1.001)
    fy = xp.clip((xy[..., 1] - y0) / res, 0, ny - 1.001)
    ix, iy = fx.astype(np.int32), fy.astype(np.int32)
    ax, ay = fx - ix, fy - iy
    return ((1 - ax) * (1 - ay) * h[iy, ix] + ax * (1 - ay) * h[iy, ix + 1]
            + (1 - ax) * ay * h[iy + 1, ix] + ax * ay * h[iy + 1, ix + 1])


def is_flat(world_arrays, flat, xy, xp=np):
    """True where the robot may start at xy (nearest grid point of the flat mask)."""
    _, res, x0, y0 = world_arrays
    ny, nx = flat.shape
    ix = xp.clip(xp.round((xy[..., 0] - x0) / res), 0, nx - 1).astype("int32")
    iy = xp.clip(xp.round((xy[..., 1] - y0) / res), 0, ny - 1).astype("int32")
    return flat[iy, ix]


# ------------------------------------------------------------ printed course
BASE = 0.002             # m, printed base under the surface (the outer edge is a 2 mm lip)


def _course_dir():
    from .trajectories import ROOT
    return ROOT / "courses"


def make_course(name, tiles=(10, 10), seed=0, peak=PEAK, l_point=0.10):
    """One printable patch of tiles[0] x tiles[1] tiles (x, y), plus a start pose for each
    shared trajectory: robot on flat floor, path over as much terrain as possible.
    Course frame = patch lower-left corner at (0, 0), x along the tile columns.
    Saved to courses/<name>.npz (heights on the 5 mm grid = what gets printed)."""
    from .trajectories import SHARED, load
    size = (tiles[0] * TILE, tiles[1] * TILE)
    h, info = make_patch(seed, size, peak=peak, reach=True)
    world = course_world(h)
    rng = np.random.default_rng(seed)
    starts, fracs = {}, {}
    for traj in SHARED:
        _, start, frac = place_path(load(traj), world, rng, l_point=l_point, n_try=2000)
        starts[traj], fracs[traj] = start, frac
    out = _course_dir() / f"{name}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, h=h.astype(np.float32), res=RES_FINE, tile=TILE, tiles=np.array(tiles), base=BASE,
                        names=np.array(list(starts)), starts=np.stack(list(starts.values())),
                        over_terrain=np.array(list(fracs.values())), **{f"info_{k}": v for k, v in info.items()})
    return out, info, starts, fracs


def load_course(name_or_path):
    from pathlib import Path
    p = Path(name_or_path)
    p = p if p.suffix == ".npz" else _course_dir() / f"{name_or_path}.npz"
    d = np.load(p)
    return dict(h=d["h"].astype(float), res=float(d["res"]), tiles=tuple(d["tiles"]), base=float(d["base"]),
                starts={str(n): s for n, s in zip(d["names"], d["starts"])}, path=p)


def course_world(h_fine, margin=3.0, res=SIM_RES):
    """Simulation world of a printed patch: the patch at (0, 0)..(W, H) (course frame),
    flat floor around it. Heights include the printed base (a 2 mm plate under
    the whole patch), so the simulated and the printed surface are the same."""
    step = int(round(res / RES_FINE))
    coarse = h_fine[::step, ::step] + BASE
    m = int(round(margin / res))
    hw = np.zeros((coarse.shape[0] + 2 * m, coarse.shape[1] + 2 * m))
    hw[m:m + coarse.shape[0], m:m + coarse.shape[1]] = coarse
    return World(h=hw, res=res, x0=-m * res, y0=-m * res, flat=flat_mask(hw, res), patches=[
        dict(x=0.0, y=0.0, size=(h_fine.shape[1] - 1) * RES_FINE, peak=float(h_fine.max()), info={})])


def make_test_world(course_h, seed=1, peaks=(0.03, 0.06, PEAK), patch=2.5, corridor=1.0, margin=2.0,
                    gap=3.0, flat_zone=5.0, res=SIM_RES):
    """One held-out world holding every benchmark condition, so each controller is
    compiled once: a 3 x 3 grid of new random patches (column j has peak peaks[j];
    seed != 0, never seen in training or tuning), the printed course (with its 2 mm
    base), and a flat zone. patches[k]["group"] names the condition:
    "peak 30 mm", "peak 60 mm", "steep 15 deg" (raised to the full slope), "course", "flat". The course frame origin is patches[...]["x", "y"]."""
    step = int(round(res / RES_FINE))
    grid = 3 * patch + 2 * corridor
    cx_size, cy_size = (course_h.shape[1] - 1) * RES_FINE, (course_h.shape[0] - 1) * RES_FINE
    W = margin + grid + gap + cx_size + gap + flat_zone + margin
    Hh = 2 * margin + max(grid, cy_size)
    nx, ny = int(round(W / res)) + 1, int(round(Hh / res)) + 1
    h = np.zeros((ny, nx))
    patches = []
    rng = np.random.default_rng(seed)

    def put(arr, x, y):
        ix, iy = int(round(x / res)), int(round(y / res))
        h[iy:iy + arr.shape[0], ix:ix + arr.shape[1]] = arr
        return ix * res, iy * res
    for i in range(3):
        for j in range(3):
            fine, info = make_patch(int(rng.integers(1 << 31)), (patch, patch), peak=peaks[j], reach=peaks[j] >= PEAK)
            x, y = put(fine[::step, ::step], margin + j * (patch + corridor), margin + i * (patch + corridor))
            patches.append(dict(x=x, y=y, size=patch, peak=peaks[j], group=(f"steep {info['max_slope_deg']:.0f} deg" if peaks[j] >= PEAK
                                                                    else f"peak {peaks[j] * 1000:.0f} mm"), info=info))
    x, y = put(course_h[::step, ::step] + BASE, margin + grid + gap, margin + (max(grid, cy_size) - cy_size) / 2)
    patches.append(dict(x=x, y=y, size=cx_size, peak=float(course_h.max() + BASE), group="course", info={}))
    patches.append(dict(x=margin + grid + gap + cx_size + gap, y=margin, size=flat_zone, peak=0.0, group="flat", info={}))
    return World(h=h, res=res, x0=0.0, y0=0.0, flat=flat_mask(h, res), patches=patches)


def candidates_near(world, patches, near=0.6):
    """Start spots (flat floor within `near` m of terrain) next to the given patches only."""
    c = start_candidates(world, near)
    keep = np.zeros(len(c), bool)
    for p in patches:
        keep |= ((c[:, 0] > p["x"] - near - 0.1) & (c[:, 0] < p["x"] + p["size"] + near + 0.1)
                 & (c[:, 1] > p["y"] - near - 0.1) & (c[:, 1] < p["y"] + p["size"] + near + 0.1))
    return c[keep]


def _write_stl(path, tris):
    """Binary STL; tris [n, 3, 3] in meters (written in millimeters, as slicers expect)."""
    tris = np.asarray(tris, np.float32) * 1000.0
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"tb3 terrain tile".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())


def tile_mesh(z, res):
    """Watertight solid: top surface z[ny, nx] (m, > 0), flat bottom at 0, four side walls.
    Returns triangles [n, 3, 3] with outward normals."""
    ny, nx = z.shape
    X, Y = np.meshgrid(np.arange(nx) * res, np.arange(ny) * res)
    top = np.stack([X, Y, z], -1)
    bot = np.stack([X, Y, np.zeros_like(z)], -1)
    a, b, c, d = top[:-1, :-1], top[:-1, 1:], top[1:, 1:], top[1:, :-1]
    tris = [np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)]
    a, b, c, d = bot[:-1, :-1], bot[:-1, 1:], bot[1:, 1:], bot[1:, :-1]
    tris += [np.stack([a, c, b], -2).reshape(-1, 3, 3), np.stack([a, d, c], -2).reshape(-1, 3, 3)]

    def wall(t, bt, flip):
        p0, p1, q0, q1 = t[:-1], t[1:], bt[:-1], bt[1:]
        w = [np.stack([q0, q1, p1], 1), np.stack([q0, p1, p0], 1)]
        return [x[:, ::-1] for x in w] if flip else w
    tris += wall(top[0], bot[0], False) + wall(top[-1], bot[-1], True)
    tris += wall(top[:, 0], bot[:, 0], True) + wall(top[:, -1], bot[:, -1], False)
    return np.concatenate(tris)


def export_tiles(name, out_dir=None):
    """One STL per tile (tile_r<row>_c<col>.stl, row 0 = lowest y), a layout picture,
    and a summary. Neighboring tiles share their edge heights exactly."""
    from .trajectories import ROOT
    c = load_course(name)
    h, res = c["h"] + c["base"], c["res"]
    n = int(round(TILE / res))
    out = Path(out_dir) if out_dir else ROOT / "runs" / "terrain" / name
    out.mkdir(parents=True, exist_ok=True)
    vol = 0.0
    for r in range(c["tiles"][1]):
        for col in range(c["tiles"][0]):
            z = h[r * n:(r + 1) * n + 1, col * n:(col + 1) * n + 1]
            _write_stl(out / f"tile_r{r}_c{col}.stl", tile_mesh(z, res))
            vol += float(z[:-1, :-1].sum() * res * res)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W, Hh = c["tiles"][0] * TILE, c["tiles"][1] * TILE
    fig, ax = plt.subplots(figsize=(7, 6.5))
    im = ax.imshow(h * 1000, origin="lower", extent=[0, W, 0, Hh], cmap="terrain")
    for k in range(1, c["tiles"][0]):
        ax.axvline(k * TILE, color="k", lw=0.6)
    for k in range(1, c["tiles"][1]):
        ax.axhline(k * TILE, color="k", lw=0.6)
    for r in range(c["tiles"][1]):
        for col in range(c["tiles"][0]):
            ax.text((col + 0.5) * TILE, (r + 0.5) * TILE, f"r{r}c{col}", ha="center", va="center", fontsize=7)
    for traj, s in c["starts"].items():
        ax.annotate(traj, (s[0], s[1]), fontsize=8, color="r")
        ax.arrow(s[0], s[1], 0.12 * np.cos(s[2]), 0.12 * np.sin(s[2]), color="r", width=0.008)
    ax.set_xlim(min(-0.5, *(s[0] - 0.2 for s in c["starts"].values())), max(W + 0.5, *(s[0] + 0.2 for s in c["starts"].values())))
    ax.set_ylim(min(-0.5, *(s[1] - 0.2 for s in c["starts"].values())), max(Hh + 0.5, *(s[1] + 0.2 for s in c["starts"].values())))
    ax.set_aspect("equal")
    fig.colorbar(im, label="height incl. 2 mm base (mm)")
    ax.set_title(f"Course {name}: {c['tiles'][0]} x {c['tiles'][1]} tiles of {TILE} m; red = robot start (center, heading)")
    fig.savefig(out / "layout.png", dpi=110, bbox_inches="tight")
    lines = [f"course {name}: {c['tiles'][0] * c['tiles'][1]} tiles, {TILE * 1000:.0f} x {TILE * 1000:.0f} mm, "
             f"peak {h.max() * 1000:.1f} mm incl. {c['base'] * 1000:.0f} mm base, solid volume {vol * 1e6:.0f} cm^3"]
    lines += [f"start {traj}: x={s[0]:.3f} y={s[1]:.3f} m, yaw={np.degrees(s[2]):.1f} deg (course frame)"
              for traj, s in c["starts"].items()]
    (out / "README.txt").write_text("\n".join(lines) + "\n")
    return out, lines


# ------------------------------------------------------------------ terminal
def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m tb3sim.terrain", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats", help="make one patch and print its limits")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--size", type=float, default=2.5)
    s.add_argument("--peak", type=float, default=PEAK)
    s.add_argument("--reach", action="store_true", help="raise the peak until the slope reaches the cap")
    c = sub.add_parser("course", help="make a printable course (courses/<name>.npz)")
    c.add_argument("name")
    c.add_argument("--tiles", type=int, nargs=2, default=[10, 10], metavar=("NX", "NY"))
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--peak", type=float, default=PEAK)
    e = sub.add_parser("export-tiles", help="STL per tile of a course, plus layout.png")
    e.add_argument("name")
    e.add_argument("--out", help="output folder (default runs/terrain/<name>)")
    w = sub.add_parser("world", help="make the training world and save a picture")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--png", default="terrain_world.png")
    a = p.parse_args(argv)
    if a.cmd == "stats":
        h, info = make_patch(a.seed, (a.size, a.size), peak=a.peak, reach=a.reach)
        coarse = h[::int(round(SIM_RES / RES_FINE)), ::int(round(SIM_RES / RES_FINE))]
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()})
        print(f"tiles: {int(np.ceil(a.size / TILE)) ** 2} of {TILE} m; border at floor: {h[0].max() == 0 and h[:, 0].max() == 0}; "
              f"sim grid ({SIM_RES * 100:.0f} cm) slope/curvature: {patch_stats(coarse, SIM_RES)[:2]}")
    elif a.cmd == "course":
        out, info, starts, fracs = make_course(a.name, tuple(a.tiles), a.seed, a.peak)
        print(f"saved {out}: sigma {info['sigma']:.3f} m, peak {info['peak'] * 1000:.1f} mm, "
              f"max slope {info['max_slope_deg']:.1f} deg, max crest curvature {info['max_curvature']:.2f} /m")
        for k in starts:
            print(f"  {k}: start {np.round(starts[k], 3)}, {fracs[k] * 100:.0f} % of the path over terrain")
    elif a.cmd == "export-tiles":
        out, lines = export_tiles(a.name, a.out)
        print("\n".join(lines))
        print("saved", out)
    elif a.cmd == "world":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        wd = make_world(a.seed)
        fig, ax = plt.subplots(figsize=(8, 7))
        ext = [wd.x0, wd.x0 + wd.size[0], wd.y0, wd.y0 + wd.size[1]]
        im = ax.imshow(wd.h * 1000, origin="lower", extent=ext, cmap="terrain")
        ax.contour(wd.flat, levels=[0.5], origin="lower", extent=ext, colors="k", linewidths=0.6)
        fig.colorbar(im, label="height (mm)")
        ax.set_title("Training world (black lines: edge of the flat start area)")
        fig.savefig(a.png, dpi=110, bbox_inches="tight")
        print("saved", a.png)


if __name__ == "__main__":
    main()
