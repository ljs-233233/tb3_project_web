"""Proposed training set for the RL policies: two groups of random trajectories,
each family built to teach one thing. Nothing here re-uses the generators of
the four test trajectories (figure-8, random waypoints with rounded corners =
star, growing sine, log spiral), so the test stays a test.

  smooth   heading changes continuously, the robot never stops to turn
    arc        circle / ellipse arcs: a steady turn at one radius (left or right)
    clothoid   turn rate ramps up and down gradually (like road on-ramps)
    straightarc straights joined by circular arcs: the turn starts and stops all at
               once, at speed (no corner, no gradual ramp)
    curl       little loops along a line (trochoid): tight, fast, repeated turning
    lanechange long straights with smooth sideways shifts: holding a straight line
               and making small corrections

  corner   smooth pieces joined at sharp corners (differentiable except at those
           points): the reference stops at each corner, then leaves in a new direction
    jagged     short random segments, any corner angle 20-160 degrees
    polygon    regular convex polygons, 3-8 sides, 1-2 laps: the same corner over and over
    zigzag     irregular teeth: sharp alternating left / right reversals
    manhattan  random 90 degree turns, left or right
    arcline    arcs and lines joined at kinks: a corner straight into a curve

Each trajectory also gets its own random speed limits (top speed 0.10-0.20 m/s,
turn rate 0.8-1.5 rad/s, acceleration 0.25-0.5 m/s^2), so the same shape is
driven fast or slow. The test trajectories use 0.20 / 1.5 / 0.5, inside that range.

    python -m tb3sim.dataset --show gallery.png --features features.png
"""
import argparse

import numpy as np

from .trajectories import DT, _normalize, resample, time_parameterize

DS = 0.002                       # m between path points before timing


def _rot(p, a):
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, -s], [s, c]]).T


def _integrate(heading, ds=DS):
    """Path from a heading profile sampled every ds meters."""
    step = ds * np.stack([np.cos(heading), np.sin(heading)], 1)
    return np.vstack([np.zeros((1, 2)), np.cumsum(step, 0)])


# ----------------------------------------------------------------- smooth
def arc(rng):
    A = rng.uniform(0.15, 1.0)
    B = A * rng.uniform(0.5, 1.0)
    s = np.linspace(0, rng.uniform(np.pi / 2, 2.5 * np.pi), 3000)
    return np.stack([A * np.sin(s), rng.choice([-1, 1]) * B * (1 - np.cos(s))], 1)


def clothoid(rng):
    """Curvature changes linearly with distance between random values (|k| <= 6 /m).
    Half the paths weave: the knots alternate left / right, so the turn rate keeps
    swinging from one side to the other at irregular spacing and strength."""
    n = rng.integers(6, 12)
    k = rng.uniform(1.0, 6.0, n + 1) * (rng.choice([-1, 1]) * (-1.0) ** np.arange(n + 1)
                                        if rng.random() < 0.5 else rng.choice([-1, 1], n + 1))
    k[0] = 0.0
    lens = rng.uniform(0.2, 0.7, n)
    kappa = np.concatenate([np.linspace(k[i], k[i + 1], int(lens[i] / DS)) for i in range(n)])
    return _integrate(np.cumsum(kappa) * DS)


def straightarc(rng):
    """Straights joined by circular arcs, no corners (heading is continuous), but the turn
    rate jumps from zero to full the moment an arc starts and back to zero when it ends."""
    n = rng.integers(3, 7)
    kappa = [np.zeros(int(rng.uniform(0.3, 1.0) / DS))]
    for _ in range(n):
        r, sweep = rng.uniform(0.15, 0.6), rng.uniform(np.pi / 4, np.pi)
        kappa.append(np.full(int(r * sweep / DS), rng.choice([-1, 1]) / r))
        kappa.append(np.zeros(int(rng.uniform(0.2, 1.0) / DS)))
    return _integrate(np.cumsum(np.concatenate(kappa)) * DS)


def curl(rng):
    """Prolate trochoid: a point on a rolling wheel's spoke, outside the rim -> loops."""
    d = rng.uniform(0.12, 0.35)
    r = d * rng.uniform(0.25, 0.6)
    th = np.linspace(0, 2 * np.pi * rng.integers(3, 7), 6000)
    return np.stack([r * th - d * np.sin(th), -d * np.cos(th)], 1)


def lanechange(rng):
    """Straights with 3-6 sideways shifts of 0.1-0.4 m (quintic blend: curvature continuous)."""
    pts, x, y = [np.zeros((1, 2))], 0.0, 0.0
    for _ in range(rng.integers(3, 7)):
        L = rng.uniform(0.3, 1.0)
        xs = np.linspace(x, x + L, int(L / DS))
        pts.append(np.stack([xs, np.full_like(xs, y)], 1)[1:])
        x += L
        h, Lc = rng.uniform(0.1, 0.4) * rng.choice([-1, 1]), rng.uniform(0.5, 1.0)
        u = np.linspace(0, 1, int(Lc / DS))
        pts.append(np.stack([x + Lc * u, y + h * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)], 1)[1:])
        x, y = x + Lc, y + h
    xs = np.linspace(x, x + rng.uniform(0.3, 1.0), 300)
    pts.append(np.stack([xs, np.full_like(xs, y)], 1)[1:])
    return np.vstack(pts)


# ----------------------------------------------------------------- corner
def _walk(lengths, turns):
    heading = np.concatenate([[0.0], np.cumsum(turns)])
    steps = lengths[:, None] * np.stack([np.cos(heading), np.sin(heading)], 1)
    return np.vstack([np.zeros((1, 2)), np.cumsum(steps, 0)])


def jagged(rng):
    n = rng.integers(7, 13)
    turns = rng.uniform(np.radians(20), np.radians(160), n - 1) * rng.choice([-1, 1], n - 1)
    return _walk(rng.uniform(0.15, 0.5, n), turns)


def polygon(rng):
    n = rng.integers(3, 9)
    laps = rng.integers(1, 3)
    side = rng.uniform(0.3, 0.9) * (1.0 if n <= 4 else 4.0 / n)
    return _walk(np.full(n * laps, side), np.full(n * laps - 1, rng.choice([-1, 1]) * 2 * np.pi / n))


def zigzag(rng):
    n = rng.integers(5, 11)
    pts = [np.zeros(2)]
    for i in range(n):
        pts.append([pts[-1][0] + rng.uniform(0.15, 0.4), (1 if i % 2 == 0 else -1) * rng.uniform(0.1, 0.4)])
    return np.array(pts, dtype=float)


def manhattan(rng):
    n = rng.integers(6, 13)
    return _walk(rng.uniform(0.2, 0.7, n), rng.choice([-1, 1], n - 1) * np.pi / 2)


def arcline(rng):
    """4-7 pieces, each a straight line or a circular arc; most joints are sharp kinks."""
    p, heading, out = np.zeros(2), 0.0, [np.zeros((1, 2))]
    for _ in range(rng.integers(4, 8)):
        if rng.random() < 0.7:
            heading += rng.uniform(np.radians(30), np.radians(120)) * rng.choice([-1, 1])
        if rng.random() < 0.5:
            L = rng.uniform(0.3, 0.8)
            seg = p + np.outer(np.linspace(0, L, 100), [np.cos(heading), np.sin(heading)])
        else:
            r, sweep = rng.uniform(0.2, 0.6), rng.uniform(np.pi / 3, np.pi) * rng.choice([-1, 1])
            c = p + r * np.sign(sweep) * np.array([-np.sin(heading), np.cos(heading)])
            phi = heading - np.sign(sweep) * np.pi / 2 + np.linspace(0, sweep, 200)
            seg = c + r * np.stack([np.cos(phi), np.sin(phi)], 1)
            heading += sweep
        p = seg[-1]
        out.append(seg[1:])
    return np.vstack(out)


GROUPS = {"smooth": dict(arc=arc, clothoid=clothoid, straightarc=straightarc, curl=curl, lanechange=lanechange),
          "corner": dict(jagged=jagged, polygon=polygon, zigzag=zigzag, manhattan=manhattan, arcline=arcline)}
FAMILIES = {name: f for g in GROUPS.values() for name, f in g.items()}
TEST_LIMITS = dict(v_max=0.2, w_max=1.5, a_max=0.5)


def random_limits(rng):
    return dict(v_max=rng.uniform(0.10, 0.20), w_max=rng.uniform(0.8, 1.5), a_max=rng.uniform(0.25, 0.5))


def make(family, rng, dt=DT, t_max=120.0):
    """One timed reference [L, 6] (x, y, xdot, ydot, theta, thetadot) of a family, at most t_max s.
    A smooth-family draw that has to stop somewhere in the middle (a hidden cusp) is drawn
    again, so 'smooth' really never stops to turn."""
    smooth = family in GROUPS["smooth"]
    while True:
        path = _rot(FAMILIES[family](rng), rng.uniform(-np.pi, np.pi))
        traj = time_parameterize(_normalize(resample(path, DS)), dt, **random_limits(rng))
        v = np.hypot(traj[:, 2], traj[:, 3])
        if len(traj) * dt <= t_max and not (smooth and np.any(v[5:-5] < 0.03)):
            return traj.astype(np.float32)


def make_set(n_per_family, seed, families=FAMILIES, dt=DT, t_max=120.0):
    """[(family, traj)] with n_per_family of each family."""
    out = []
    for i, fam in enumerate(families):
        rng = np.random.default_rng(seed + 100 * i)
        out += [(fam, make(fam, rng, dt, t_max)) for _ in range(n_per_family)]
    return out


def make_bank(n_per_family, seed, t_max=120.0, centers=False):
    """The set as padded tables for training / scoring, like rl.make_bank: refs [N, T, 6]
    float32 (each x(t), y(t), ... held at its last point after it ends), lens [N], and the
    center references pure pursuit follows (if centers). Cached in runs/rl/."""
    from .rl import P, SETTLE, center_refs, pad
    from .trajectories import ROOT

    cache = ROOT / "runs" / "rl" / f"dataset_{n_per_family}_{seed}_{t_max:g}.npz"
    if cache.exists():
        d = dict(np.load(cache))
    else:
        trajs = [t for _, t in make_set(n_per_family, seed, t_max=t_max)]
        lens = np.array([len(t) for t in trajs])
        T = lens.max() + int(SETTLE / DT) + max(P.LOOKAHEAD)
        d = dict(refs=np.stack([pad(t, T) for t in trajs]), lens=lens)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **d)
    if centers and "centers" not in d:
        d["centers"] = center_refs(d["refs"], d["lens"])
        np.savez_compressed(cache, **d)
    return (d["refs"], d["lens"]) + ((d["centers"],) if centers else ())


def features(traj, dt=DT):
    """What a trajectory asks of the robot: average speed, average turn rate, share of the
    time stopped at corners, and left/right switches per meter."""
    v = np.hypot(traj[:, 2], traj[:, 3])
    w = traj[:, 5]
    moving = v > 0.03
    length = np.sum(v) * dt
    sw = np.sign(w[np.abs(w) > 0.15])
    return dict(speed=v[moving].mean(), turn=np.abs(w[moving]).mean(), stopped=100 * np.mean(~moving[1:-1]),
                switches=np.sum(sw[1:] != sw[:-1]) / length, dur=len(traj) * dt, length=length)


def show(gallery, feat_png=None, n_show=4, n_stats=60, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .trajectories import load

    fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    feats = {}
    print("| group | family | avg duration s | avg length m | avg speed m/s | avg turn rate rad/s "
          "| time stopped at corners % | left/right switches per m |")
    print("|---|---|---|---|---|---|---|---|")
    for row, (group, fams) in enumerate(GROUPS.items()):
        for col, fam in enumerate(fams):
            ax = axes[row, col]
            rng = np.random.default_rng(seed + 1000 * row + 10 * col)
            for j in range(n_show):
                t = make(fam, rng)
                ax.plot(t[:, 0], t[:, 1], lw=1.3, color=f"C{j}")
                ax.plot(t[0, 0], t[0, 1], "o", color=f"C{j}", ms=4)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_title(f"{group}: {fam}", fontsize=12)
            ax.tick_params(labelsize=7)
            feats[fam] = [features(make(fam, rng)) for _ in range(n_stats)]
            m = {k: np.mean([x[k] for x in feats[fam]]) for k in feats[fam][0]}
            print(f"| {group} | {fam} | {m['dur']:.0f} | {m['length']:.1f} | {m['speed']:.2f} | {m['turn']:.2f} "
                  f"| {m['stopped']:.0f} | {m['switches']:.2f} |")
    fig.suptitle("Proposed RL training set: 4 random samples per family (dot = start, axes in m)", fontsize=14)
    fig.tight_layout()
    fig.savefig(gallery, dpi=100)
    if feat_png is None:
        return
    test = {n: features(load(n)) for n in ("eight", "star", "sine", "spiral")}
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    for (a, b), axi in zip((("turn", "switches"), ("stopped", "speed")), ax):
        for i, fam in enumerate(FAMILIES):
            mk = "o" if fam in GROUPS["smooth"] else "^"
            axi.scatter([f[a] for f in feats[fam]], [f[b] for f in feats[fam]], s=14, marker=mk,
                        color=plt.cm.tab10(i), alpha=0.6, label=fam)
        for n, f in test.items():
            axi.scatter(f[a], f[b], s=220, marker="*", color="k", zorder=5)
            axi.annotate(f"test: {n}", (f[a], f[b]), textcoords="offset points", xytext=(7, 5), fontsize=10)
    ax[0].set_xlabel("average turn rate (rad/s)"); ax[0].set_ylabel("left/right switches per meter")
    ax[0].set_title("How hard it turns vs how often it changes turn direction")
    ax[1].set_xlabel("time stopped at corners (%)"); ax[1].set_ylabel("average speed while moving (m/s)")
    ax[1].set_title("How sharp the corners are vs how fast it drives")
    ax[1].legend(fontsize=9, ncol=2, title="circle = smooth, triangle = corner")
    fig.suptitle(f"Each dot is one training path ({n_stats} per family); black stars are the 4 test paths", fontsize=13)
    fig.tight_layout()
    fig.savefig(feat_png, dpi=100)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", required=True, help="gallery PNG")
    ap.add_argument("--features", help="feature scatter PNG")
    a = ap.parse_args()
    show(a.show, a.features)
