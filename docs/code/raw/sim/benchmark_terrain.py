"""Terrain benchmark: every controller on held-out uneven terrain, the printed course
and flat floor, in MuJoCo (MJX), all on equal terms.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python benchmark_terrain.py --smoke          # quick pipeline check (2 placements per condition)
    python benchmark_terrain.py --publish        # full run -> results/terrain_eval.{md,json,png}

Controllers (the robot never sees the terrain; slopes reach it only through the IMU):
    lab8              class Lab 8 (k1 = k2 = 1, l = 0.10)
    lab8_int_terrain  Lab 8 + integral action, gains tuned on terrain by tune_gains.py (no IMU)
    lab8_imu_terrain  the same + IMU slope feedforward, tuned
    pp                pure pursuit, (tau, kv) = (0.4, 4)
    pp_terrain        pure pursuit, (tau, kv) tuned on terrain by tune_gains.py (no IMU)
    pp_imu_terrain    the same + IMU slope feedforward, tuned
    rl_lab8, rl_pp    residual RL on Lab 8 / pure pursuit, flat floor, hand-set settings
    rl_lab8_op, rl_pp_op      residual RL, flat floor (the main flat-floor policies)
    rl_lab8_smo, rl_pp_smo    the same, trained with late position data
    rl_lab8_terrain, rl_pp_terrain              terrain-trained with IMU
    rl_lab8_terrain_noimu, rl_pp_terrain_noimu  terrain-trained, IMU hidden
(Pure RL is not part of the comparison.)
Missing gains fall back to the defaults (marked "untuned"); missing policies fall back
to runs/rl/<name>/policy.npz (marked "run") or are skipped.

Conditions, all in one held-out world (terrain.make_test_world: patches never seen
in training or tuning): flat floor; new random patches with 30 / 60 mm peaks and steep
patches raised to the full 15 deg;
the printed course (courses/<course>.npz) with its recorded start poses. Every run
starts on flat floor. The four shared trajectories; --placements random placements
each (rotation and start spot), the same for every controller. Same robot for all:
velocity-PI motor, nominal parameters, IMU noise with a fixed seed.

Scores (cm, point 0.10 m ahead of the robot vs the reference): RMS over the run,
plus the RMS on the steps where the robot is on flat ground / a head-on slope
(pitch dominant) / a sideways slope (roll dominant), from the true IMU tilt;
tipped / scraped runs counted, and runs where the rear caster came off the ground
(the robot rocked forward: the start of a forward tip, e.g. when braking downhill).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tb3sim import terrain
from tb3sim.controllers import PPC, RL_ROWS, SENSOR_CONTROLLERS, lab8_imu, rl_policy, rl_sensor, sensor_refs
from tb3sim.rl import SETTLE, pad
from tb3sim.sim import DT_CTRL, MjxBurger, make_sensor_rollout, metrics
from tb3sim.trajectories import ROOT, SHARED, load

L_POINT = 0.10
FLAT_DEG = 2.0                          # tilt below this counts as flat ground
IMU_VARIANTS = ("lab8_imu_terrain", "pp_imu_terrain")
# residual RL policies tested (pure RL is left out of the comparison); missing files are skipped
RL_VARIANTS = ("rl_lab8", "rl_pp", "rl_lab8_op", "rl_pp_op", "rl_lab8_smo", "rl_pp_smo",
               "rl_lab8_terrain", "rl_pp_terrain", "rl_lab8_terrain_noimu", "rl_pp_terrain_noimu")


def find(*paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def build_cases(world, course, placements, seed):
    """refs [N,T,6], init [N,3], case labels (condition, trajectory) for every run."""
    names = list(SHARED)
    raw = [load(n).astype(np.float32) for n in names]
    T = max(len(r) for r in raw) + int(SETTLE / DT_CTRL) + RL_ROWS
    rng = np.random.default_rng(seed)
    refs, init, labels, lens = [], [], [], []
    groups = {}
    for p in world.patches:
        groups.setdefault(p["group"], []).append(p)
    for group, ps in groups.items():
        for j, (n, r) in enumerate(zip(names, raw)):
            rp = pad(r, T)
            if group == "course":
                cp = ps[0]
                sx, sy, syaw = course["starts"][n]
                start = np.array([cp["x"] + sx, cp["y"] + sy, syaw])
                phi = syaw - rp[0, 4]
                pt = start[:2] + L_POINT * np.array([np.cos(syaw), np.sin(syaw)])
                off = pt - terrain.transform_ref(rp[:1], phi, np.zeros(2))[0, :2]
                runs = [(terrain.transform_ref(rp, phi, off), start)]
            elif group == "flat":
                fz = ps[0]
                c = np.stack(np.meshgrid(np.linspace(fz["x"] + 0.5, fz["x"] + fz["size"] - 0.5, 9),
                                         np.linspace(fz["y"] + 0.5, fz["y"] + fz["size"] - 0.5, 9)), -1).reshape(-1, 2)
                runs = [terrain.place_path(rp, world, rng, cand=c, flat_path=True)[:2] for _ in range(placements)]
            else:
                c = terrain.candidates_near(world, ps)
                runs = [terrain.place_path(rp, world, rng, cand=c)[:2] for _ in range(placements)]
            for rr, st in runs:
                refs.append(rr)
                init.append(st)
                labels.append((group, n))
                lens.append(len(r))
    return np.stack(refs).astype(np.float32), np.stack(init).astype(np.float32), labels, np.array(lens)


def score(out, refs, lens):
    m = metrics(jnp.asarray(refs[..., :6]), jnp.asarray(lens), out["poses"], out["cmds"],
                eval_offset=jnp.full(len(refs), L_POINT), w_max=2.0)
    poses, grav = np.asarray(out["poses"]), np.asarray(out["grav"])
    T = refs.shape[1]
    pt = poses[..., :2] + L_POINT * np.stack([np.cos(poses[..., 2]), np.sin(poses[..., 2])], -1)
    err = np.linalg.norm(pt - refs[..., :2], axis=-1)
    active = np.arange(T)[None] < lens[:, None]
    tilt = np.degrees(np.arccos(np.clip(-grav[..., 2], -1, 1)))
    flat = tilt < FLAT_DEG
    head = ~flat & (np.abs(grav[..., 0]) >= np.abs(grav[..., 1]))
    side = ~flat & ~head
    res = {k: np.asarray(v) for k, v in m.items()}
    for name, mask in (("flat", flat), ("head_on", head), ("sideways", side)):
        mk = mask & active
        res[f"sq_{name}"] = np.where(mk, err ** 2, 0).sum(1)
        res[f"n_{name}"] = mk.sum(1)
    res["max_tilt_deg"] = np.where(active, tilt, 0).max(1)
    res["tipped"], res["scrape"] = np.asarray(out["tipped"]), np.asarray(out["scrape"])
    res["lifted"] = np.asarray(out["lifted"])
    return res, poses


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--placements", type=int, default=8, help="random placements per trajectory and terrain condition")
    ap.add_argument("--course", default="course2")
    ap.add_argument("--gains", help="tuned gains JSON (default policies/tuned_gains.json, else runs/tune/)")
    ap.add_argument("--only", nargs="+", help="run only these controllers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="2 placements; results stay in runs/")
    ap.add_argument("--publish", action="store_true", help="copy the report to results/")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.placements = 2
    out_dir = ROOT / "runs" / "benchmark_terrain"
    out_dir.mkdir(parents=True, exist_ok=True)

    course = terrain.load_course(cfg.course)
    world = terrain.make_test_world(course["h"])
    refs, init, labels, lens = build_cases(world, course, cfg.placements, cfg.seed)
    print(f"{len(refs)} runs per controller ({cfg.placements} placements x 4 trajectories x terrain conditions, "
          f"+ course), {refs.shape[1]} steps each", flush=True)
    sim = MjxBurger(world=world, motor="pi")
    refs12 = sensor_refs(refs, lens)            # + center reference (pure pursuit, residual on pp)

    gpath = find(*([cfg.gains] if cfg.gains else []), ROOT / "policies" / "tuned_gains.json",
                 ROOT / "runs" / "tune" / "tuned_gains.json")
    gains = json.loads(gpath.read_text()) if gpath else {}
    variants = {}                       # name -> (controller key or rl spec, params, note)
    variants["lab8"] = ("lab8", lab8_imu.DEFAULT, "class gains")
    variants["pp"] = ("pp", PPC.DEFAULT, "default tau, kv")
    for v, key, mod in (("lab8_int_terrain", "lab8", lab8_imu), ("lab8_imu_terrain", "lab8", lab8_imu),
                        ("pp_terrain", "pp", PPC), ("pp_imu_terrain", "pp", PPC)):
        g = gains.get(v)
        imu = v in IMU_VARIANTS
        note = ("tuned" + (" (smoke)" if g and g.get("tuning", {}).get("smoke") else "")) if g else "untuned defaults"
        variants[v] = (key, mod.full_params(g["params"], imu) if g else (mod.DEFAULT_IMU if imu else mod.DEFAULT),
                       note + (" + tip guard" if imu else ""))
    for v in RL_VARIANTS:                           # published policy, else the training run's output
        pub = ROOT / "policies" / rl_policy.policy_file(v)
        p = find(pub, ROOT / "runs" / "rl" / v[3:] / "policy.npz")
        if p is None:
            print(f"skip {v}: no policy file", flush=True)
            continue
        d = np.load(p)
        steps = int(d["steps"]) if "steps" in d else None
        note = ("published" if p == pub else "run") + (f", {steps / 1e6:.0f}M steps" if steps else "")
        variants[v] = (("rl", p), None, note)
    if cfg.only:
        variants = {k: v for k, v in variants.items() if k in cfg.only}

    results, paths = {}, {}
    for name, (key, params, note) in variants.items():
        t0 = time.time()
        if isinstance(key, tuple):
            pol = key[1]
            ver = rl_policy.obs_version(pol)
            imu = bool(np.load(pol).get("imu", 1))
            layers = [tuple(map(jnp.asarray, wb)) for wb in rl_policy.load(pol)]
            roll = make_sensor_rollout(sim, rl_sensor(layers, ver, rl_policy.base_of(pol), rl_policy.bounds(pol)),
                                       jnp.zeros(2), RL_ROWS, imu=imu)
            prm = np.zeros((len(refs), 1), np.float32)
        else:
            ctrl, cs0, nr = SENSOR_CONTROLLERS[key]
            roll = make_sensor_rollout(sim, ctrl, cs0, nr)
            prm = np.tile(np.asarray(params, np.float32), (len(refs), 1))
        res, poses = score(roll(refs12, prm, init), refs, lens)
        results[name] = dict(note=note, **{k: v.tolist() for k, v in res.items()})
        paths[name] = poses
        print(f"{name:17s} ({note}): mean RMS {res['rms_err'].mean() * 100:.2f} cm, tipped {int(res['tipped'].sum())}, "
              f"scraped {int(res['scrape'].sum())}, caster lifted {int(res['lifted'].sum())}  "
              f"[{time.time() - t0:.0f} s]", flush=True)

    # ---------------------------------------------------------------- report
    groups = list(dict.fromkeys(g for g, _ in labels))
    lab = np.array([g for g, _ in labels])
    lines = ["# Terrain benchmark (MuJoCo MJX)" + (" - SMOKE RUN, not for conclusions" if cfg.smoke else ""), "",
             f"Error of the point 0.10 m ahead of the robot vs the reference, RMS in cm, mean over runs. "
             f"Held-out world (never used in training or tuning), velocity-PI motor, IMU noise. "
             f"{cfg.placements} placements per trajectory and terrain condition; the course uses its recorded starts. "
             f"Every run starts on flat floor. Gains: {gpath or 'defaults'}.", "",
             "| controller | " + " | ".join(groups) + " | tipped | scraped | caster lifted |",
             "|---|" + "---|" * (len(groups) + 3)]
    for name, r in results.items():
        rms = np.array(r["rms_err"]) * 100
        cells = [f"{rms[lab == g].mean():.2f}" for g in groups]
        lines.append(f"| {name} ({r['note']}) | " + " | ".join(cells) +
                     f" | {int(np.sum(r['tipped']))} | {int(np.sum(r['scrape']))} | {int(np.sum(r['lifted']))} |")
    lines += ["", "## By terrain under the robot (all terrain runs: patches + course)", "",
              "RMS of the tracking error over the steps spent on flat ground, on a head-on slope "
              f"(pitch dominant) and on a sideways slope (roll dominant); tilt < {FLAT_DEG:.0f} deg counts as flat.", "",
              "| controller | flat parts | head-on slope | sideways slope |", "|---|---|---|---|"]
    terr = lab != "flat"
    for name, r in results.items():
        cells = []
        for k in ("flat", "head_on", "sideways"):
            sq, n = np.array(r[f"sq_{k}"])[terr].sum(), np.array(r[f"n_{k}"])[terr].sum()
            cells.append(f"{np.sqrt(sq / max(n, 1)) * 100:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    any_r = next(iter(results.values()))
    tilt = np.array(any_r["max_tilt_deg"])
    lines += ["", "Max tilt reached per condition (deg, first controller): " +
              ", ".join(f"{g} {tilt[lab == g].max():.1f}" for g in groups), ""]
    report = "\n".join(lines)
    (out_dir / "eval.md").write_text(report)
    (out_dir / "eval.json").write_text(json.dumps(dict(groups=groups, labels=labels, results=results,
                                                       placements=cfg.placements, smoke=cfg.smoke), indent=1))
    print("\n" + report)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = [i for i, (g, _) in enumerate(labels) if g == "course"]
    fig, axes = plt.subplots(1, len(idx), figsize=(5 * len(idx), 4.8))
    cp = next(p for p in world.patches if p["group"] == "course")
    for ax, i in zip(np.atleast_1d(axes), idx):
        L = lens[i]
        ext = [cp["x"], cp["x"] + cp["size"], cp["y"], cp["y"] + (course["h"].shape[0] - 1) * terrain.RES_FINE]
        ax.imshow(course["h"] * 1000, origin="lower", extent=ext, cmap="Greys", alpha=0.5)
        ax.plot(refs[i, :L, 0], refs[i, :L, 1], "k--", lw=1.2, label="reference")
        for k, (name, po) in enumerate(paths.items()):
            p = po[i, :L]
            pt = p[:, :2] + L_POINT * np.stack([np.cos(p[:, 2]), np.sin(p[:, 2])], 1)
            ax.plot(pt[:, 0], pt[:, 1], color=f"C{k}", lw=1.0, label=name)
        ax.set_title(f"course: {labels[i][1]}")
        ax.set_aspect("equal", "datalim")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "course_paths.png", dpi=100)
    print("saved", out_dir)
    if cfg.publish and not cfg.smoke:
        shutil.copy(out_dir / "eval.md", ROOT / "results" / "terrain_eval.md")
        shutil.copy(out_dir / "eval.json", ROOT / "results" / "terrain_eval.json")
        shutil.copy(out_dir / "course_paths.png", ROOT / "results" / "terrain_course_paths.png")
        print("published to results/terrain_eval.*")


if __name__ == "__main__":
    main()
