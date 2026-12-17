"""Render MuJoCo videos of the Burger driving a shared path, for the website.

The robot is the simulator's model (sim/tb3sim/burger.xml) and the controllers are the ROS
node's own NumPy code (ros2_ws/src/tb3_tracking), stepped exactly like
`python -m tb3sim.trajectories view` does: 20 Hz control, 200 Hz physics, the tracked point
0.10 m ahead of the robot scored against the reference at the same time. So a video shows the
code that ran on the real robot, driving the simulated robot. The RMS printed for each run uses
the repo's benchmark convention (tb3sim.sim.metrics: tracked point at the start of control tick
i vs reference row i, over the path), so it can be compared with results/classical_vs_rl.md.
RL policies: rl_lab8_op = v3, rl_pp_smo = v4, rl = pure RL (policies/*.npz, see rl_policy.py).

    # hero (one panel, label card on the picture)
    MUJOCO_GL=egl python website/media/render_sim.py single --path eight --controller lab8 --speed 2 --out hero_eight_lab8
    # panels with a label strip each, a footer, optional grid / close-up window
    MUJOCO_GL=egl python website/media/render_sim.py compare --path star_slow \
        --controllers lab8 pp rl_lab8_op rl_pp_smo --cols 2 --speed 3 --out sim_star_slow_4up
    MUJOCO_GL=egl python website/media/render_sim.py compare --path star --controllers lab8 pp \
        --window 23 30 --speed 0.5 --error-line --out sim_star_corner_lab8_vs_pp

Output: docs/assets/video/<name>.mp4 (H.264, yuv420p, faststart) and <name>.jpg (poster), plus
website/media/renders/<name>.json with the tracking error of each run.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mediastyle as S  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking import pure_pursuit, rl_policy  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402

OUT = ROOT / "docs" / "assets" / "video"
META = Path(__file__).with_name("renders")
XML = ROOT / "sim" / "tb3sim" / "burger.xml"
DT = 0.05            # control period (sim.DT_CTRL)
WHEEL_R, HALF_TRACK = 0.033, 0.08
FAMILY = S.FAMILY
INK = S.rgb(S.TEXT)
FONT, FONT_R = S.SEMIBOLD, S.REGULAR
STRIP = 64
GUTTER = 4


def family(controller):
    return S.family(controller)


def label(c):
    return S.names(c)["strip"]


def rgba(hex_, a=1.0):
    return np.array([v / 255 for v in S.rgb(hex_)] + [a], np.float32)


def model_xml():
    """burger.xml with a light lab-floor scene and a large offscreen buffer (visual changes only)."""
    s = XML.read_text()
    s = s.replace('meshdir="assets"', f'meshdir="{XML.parent / "assets"}"')
    s = s.replace('<global azimuth="140" elevation="-30"/>',
                  '<global azimuth="140" elevation="-30" offwidth="1920" offheight="1080"/>')
    s = s.replace('<rgba haze="0.15 0.25 0.35 1"/>', '<rgba haze="0.93 0.92 0.9 1"/>')
    s = s.replace('rgb1="0.3 0.5 0.7" rgb2="0 0 0"', 'rgb1="0.97 0.965 0.955" rgb2="0.9 0.89 0.87"')
    s = s.replace('rgb1="0.16 0.38 0.65" rgb2="0.08 0.24 0.46"\n             markrgb="0.9 0.9 0.9"',
                  'rgb1="0.955 0.95 0.935" rgb2="0.955 0.95 0.935"\n             markrgb="0.84 0.83 0.8"')
    s = s.replace('texrepeat="5 5" reflectance="0.2"', 'texrepeat="5 5" reflectance="0.04" emission="2.8"')
    s = s.replace('<quality shadowsize="4096"/>', '<quality shadowsize="2048" offsamples="4"/>')
    # no shadow: after the segmentation pass, MuJoCo 4.2 keeps a stale shadow map of the first frame,
    # which shows as a ghost of the robot's start pose in every later frame
    s = s.replace('directional="true" diffuse="0.8 0.8 0.8"', 'directional="true" diffuse="0.8 0.8 0.8" castshadow="false"')
    s = s.replace('rgba="0.12 0.12 0.13 1" specular="0.4" shininess="0.4"', 'rgba="0.1 0.1 0.11 1" specular="0.12" shininess="0.3"')
    s = s.replace('rgba="0.3 0.3 0.32 1" specular="0.5" shininess="0.6"', 'rgba="0.22 0.22 0.24 1" specular="0.2" shininess="0.4"')
    return s


def light(m):
    """Lights for a paper-white floor and a dark robot. With MuJoCo 4.2's renderer the stock lights
    leave a white floor at ~15% grey, so the floor gets its brightness from emission (model_xml)
    and the lights stay moderate, which keeps the black Burger looking black."""
    m.vis.headlight.ambient[:] = 0.3
    m.vis.headlight.diffuse[:] = 0.6
    m.light_diffuse[:] = 1.3


def yaw_of(q):
    return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def simulate(path, controller, tail=2.0):
    """Closed loop exactly as tb3sim.trajectories.view(). Keeps the state after every physics step
    (5 ms) for rendering, and the error per control tick as the repo's benchmarks score it."""
    sys.path.insert(0, str(ROOT / "sim"))
    from tb3sim.trajectories import load
    ref = load(path)
    file = rl_policy.policy_file(controller)
    policy = rl_policy.Policy(ROOT / "policies" / file) if file else None
    if policy is not None:
        base = None if policy.base == "none" else policy.base
        k, l = rl_policy.LAB8_K, rl_policy.L_POINT
    else:
        base = "pp" if controller == "pp" else "lab8"
        k = {"lab8": 1.0, "lab8_shift": 2.0}.get(controller)
        l = {"lab8_shift": 0.05}.get(controller, 0.10)
    shift = controller == "lab8_shift"
    L = len(ref)
    T = L + int(round(tail / DT))
    center = pure_pursuit.center_reference(ref, l, DT) if base == "pp" else None
    n_tau = int(round(pure_pursuit.TAU / DT))

    def ref_row(i, table=ref):                   # past the end: hold the last point, zero velocity
        r = table[min(i, L - 1)].copy()
        if i >= L:
            r[[2, 3, 5]] = 0.0
        return r

    m = mujoco.MjModel.from_xml_string(model_xml())
    light(m)
    d = mujoco.MjData(m)
    d.qpos[0] = 0.0 if shift else -l            # the tracked point starts on the path, heading +x
    mujoco.mj_forward(m, d)
    n_sub = int(round(DT / m.opt.timestep))

    def point():
        yaw = yaw_of(d.qpos[3:7])
        return (d.qpos[0], d.qpos[1]) if shift else (d.qpos[0] + l * np.cos(yaw), d.qpos[1] + l * np.sin(yaw))

    qpos, pts, errs, cmds = [d.qpos.copy()], [point()], [], []
    for i in range(T):
        x, y = d.qpos[0], d.qpos[1]
        th = yaw_of(d.qpos[3:7])
        r = ref_row(i)
        if i < L:                                # benchmark convention: pose at the start of tick i vs row i
            px, py = point()
            errs.append(np.hypot(px - r[0], py - r[1]))
        if base == "lab8":
            bc = lab8_point_offset((x, y, th), r, k, k, l, shift_ref=shift, w_max=2.0)
        elif base == "pp":
            bc = pure_pursuit.pure_pursuit((x, y, th), ref_row(i, center), ref_row(i + n_tau, center),
                                           pure_pursuit.KV, w_max=2.0)
        else:
            bc = None
        if policy is not None:
            v, w = policy((x, y, th), [ref_row(i + j) for j in rl_policy.LOOKAHEAD], bc)
        else:
            v, w = bc
        cmds.append((v, w))
        d.ctrl[:] = [(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R]
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
            qpos.append(d.qpos.copy())
            pts.append(point())
    errs = np.array(errs)
    h = m.opt.timestep
    return dict(model=m, path=path, controller=controller, ref=ref, L=L, h=h, qpos=np.array(qpos),
                point=np.array(pts), t=np.arange(len(qpos)) * h, errs=errs, cmds=np.array(cmds),
                rms_cm=float(np.sqrt(np.mean(errs ** 2)) * 100), max_cm=float(errs.max() * 100),
                duration_s=T * DT)


def ref_at(sim, t):
    """Reference point at time t (linear between the 20 Hz rows; held after the end)."""
    ref, L = sim["ref"], sim["L"]
    u = t / DT
    i = int(np.floor(u))
    if i >= L - 1:
        return ref[L - 1, :2].copy()
    a = u - i
    return (1 - a) * ref[i, :2] + a * ref[i + 1, :2]


def _cam_basis(az, el):
    a, e = np.radians(az), np.radians(el)
    fwd = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    up = np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    return fwd, up, np.cross(fwd, up)


def camera_for(pts, elevation, azimuth, zoom=1.0, W=1280, H=720, fovy=45.0, margin=(0.2, 0.06, 0.06, 0.06),
               pad=0.12):
    """Free camera that fits the floor points pts [n, 2] (plus `pad` m around them) in the frame.
    margin = (top, right, bottom, left) as fractions of the frame."""
    cam = mujoco.MjvCamera()
    pts = np.asarray(pts)[:, :2]
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    box = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    pts = np.concatenate([pts, box])
    pts3 = np.column_stack([pts, np.zeros(len(pts))])
    fwd, up, right = _cam_basis(azimuth, elevation)
    f = (H / 2) / np.tan(np.radians(fovy) / 2)
    look = np.array([*(lo + hi) / 2, 0.0])
    dist = 0.95 * max(hi - lo) + 0.55
    t, r, b, l = margin
    for _ in range(14):
        P = pts3 - (look - dist * fwd)
        u = W / 2 + f * (P @ right) / (P @ fwd)
        v = H / 2 - f * (P @ up) / (P @ fwd)
        sx = (u.max() - u.min()) / (W * (1 - l - r))
        sy = (v.max() - v.min()) / (H * (1 - t - b))
        dist *= max(sx, sy) ** 0.8
        cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
        tu, tv = W * (l + (1 - l - r) / 2), H * (t + (1 - t - b) / 2)
        depth = np.median(P @ fwd)
        g = np.array([fwd[0], fwd[1], 0.0])
        g /= max(np.linalg.norm(g), 1e-9)
        look = look + right * (cu - tu) * depth / f + g * (tv - cv) * depth / f / max(np.sin(np.radians(-elevation)), 0.2)
        look[2] = 0.0
    cam.lookat[:] = look
    cam.distance = dist / zoom
    cam.elevation, cam.azimuth = elevation, azimuth
    return cam


class Panel:
    """One simulated run seen by one camera. The 2D overlay (reference, trail of the tracked point,
    markers) is drawn under the robot using a segmentation pass, so the robot stays in front."""

    def __init__(self, sim, controller, w, h, cam, trail_from=0.0, ref_window=None, error_line=False):
        self.sim, self.c, self.cam = sim, controller, cam
        self.m = sim["model"]
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, h, w, max_geom=4000)
        self.color = S.rgb(FAMILY[family(controller)])
        ref = sim["ref"]
        if ref_window is not None:
            i0, i1 = (max(0, int(ref_window[0] / DT)), min(len(ref), int(ref_window[1] / DT) + 1))
            ref = ref[i0:i1]
        step = max(1, len(ref) // 400)
        self.ref_pts = ref[::step, :2]
        self.trail_from = trail_from
        self.error_line = error_line

    def project(self, pts, z=0.0):
        """World (x, y) points on the floor -> pixel (u, v) for the current camera (pinhole, MuJoCo fovy)."""
        c0, c1 = self.r.scene.camera[0], self.r.scene.camera[1]
        pos = (np.array(c0.pos) + np.array(c1.pos)) / 2
        fwd = np.array(c0.forward)
        up = np.array(c0.up)
        right = np.cross(fwd, up)
        P = np.column_stack([pts[:, 0], pts[:, 1], np.full(len(pts), z)]) - pos
        xc, yc, zc = P @ right, P @ up, P @ fwd
        W, H = self.r.width, self.r.height
        f = (H / 2) / np.tan(np.radians(self.m.vis.global_.fovy) / 2)
        return np.column_stack([W / 2 + f * xc / zc, H / 2 - f * yc / zc])

    def render(self, t):
        sim = self.sim
        k = int(np.clip(round(t / sim["h"]), 0, len(sim["qpos"]) - 1))
        self.d.qpos[:] = sim["qpos"][k]
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam)
        img = self.r.render()
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, self.cam)
        seg = self.r.render()[..., 0]
        self.r.disable_segmentation_rendering()
        robot = seg > 0                                   # anything but the floor (geom 0) and the sky
        W, H, SS = self.r.width, self.r.height, 2
        lay = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        dr = ImageDraw.Draw(lay)
        lw = max(2, round(W / 300)) * SS
        dr.line([tuple(p) for p in self.project(self.ref_pts) * SS], fill=S.rgb(S.REF) + (255,), width=lw, joint="curve")
        k0 = int(round(self.trail_from / sim["h"]))
        trail = np.concatenate([sim["point"][k0:k + 1:5], sim["point"][k:k + 1]])
        if len(trail) > 1:
            dr.line([tuple(p) for p in self.project(trail) * SS], fill=self.color + (255,), width=round(lw * 1.5),
                    joint="curve")
        lay = lay.resize((W, H), Image.LANCZOS)
        a = np.asarray(lay).astype(np.float32)
        alpha = a[..., 3:4] / 255 * (~robot)[..., None]
        out = img.astype(np.float32) * (1 - alpha) + a[..., :3] * alpha
        im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
        # markers on top, drawn at 3x and downsampled: reference now (dark ring), tracked point (family colour)
        SS = 3
        big = im.resize((W * SS, H * SS), Image.NEAREST)
        mk = Image.new("RGBA", big.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(mk)
        ref_now = ref_at(sim, t)
        pt = sim["point"][k]
        (ru, rv), (pu, pv) = self.project(np.array([ref_now, pt])) * SS
        r0 = max(4.5, W / 125) * SS
        if self.error_line:
            dr.line([(ru, rv), (pu, pv)], fill=INK + (255,), width=round(1.6 * SS))
        dr.ellipse([ru - r0, rv - r0, ru + r0, rv + r0], outline=INK + (255,), width=round(2.2 * SS))
        rp = r0 * 0.78
        dr.ellipse([pu - rp, pv - rp, pu + rp, pv + rp], fill=self.color + (255,), outline=(252, 252, 250, 255),
                   width=round(1.6 * SS))
        mk = mk.resize((W, H), Image.LANCZOS)
        im.paste(mk, (0, 0), mk)
        err_now = float(np.hypot(*(pt - ref_now)))
        return np.asarray(im), dict(k=k, err_cm=err_now * 100)


def overlay(img, title, sub, color_hex):
    """Label card on the picture (used by the single-panel hero video)."""
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    W = im.width
    f1 = ImageFont.truetype(FONT, max(16, W // 34))
    f2 = ImageFont.truetype(FONT_R, max(13, W // 46))
    pad = W // 40
    tw = max(dr.textlength(title, font=f1) + f1.size + 10, dr.textlength(sub, font=f2))
    dr.rounded_rectangle([pad - 10, pad - 8, pad + tw + 14, pad + f1.size + f2.size + 22], radius=10,
                         fill=(252, 252, 250, 225))
    sw = f1.size * 0.7
    dr.rounded_rectangle([pad, pad + 4, pad + sw, pad + 4 + sw], radius=3, fill=color_hex)
    dr.text((pad + sw + 10, pad - 2), title, font=f1, fill=INK)
    dr.text((pad, pad + f1.size + 8), sub, font=f2, fill=(91, 97, 112))
    return np.asarray(im)


def encode(frames_iter, w, h, fps, out_mp4, poster_at=None, crf=26, poster_q=86):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_mp4)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    poster, n = None, -1
    for n, img in enumerate(frames_iter):
        p.stdin.write(np.ascontiguousarray(img).tobytes())
        if poster_at is not None and (n == poster_at or poster_at == "end"):
            poster = img
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    if poster is not None:
        Image.fromarray(poster).save(out_mp4.with_suffix(".jpg"), quality=poster_q, optimize=True, progressive=True)
    return n + 1


def write_meta(name, info):
    META.mkdir(parents=True, exist_ok=True)
    (META / f"{name}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")


def speed_text(speed):
    if speed == 1:
        return "real time"
    return f"{speed:g}× speed" if speed > 1 else f"slowed to {speed:g}×"


def cmd_single(a):
    sim = simulate(a.path, a.controller)
    cam = camera_for(sim["ref"], a.elevation, a.azimuth, a.zoom, a.width, a.height)
    pan = Panel(sim, a.controller, a.width, a.height, cam)
    times = np.arange(0, sim["duration_s"] + 1e-9, a.speed / a.fps)
    col = FAMILY[family(a.controller)]
    path_name = S.PATHS.get(a.path, a.path)

    def frames():
        for t in times:
            img, _ = pan.render(t)
            if not a.no_overlay:
                img = overlay(img, label(a.controller),
                              f"MuJoCo · {path_name} · t = {min(t, sim['L'] * DT):4.1f} s"
                              + (f" · {a.speed:g}x" if a.speed != 1 else ""), col)
            yield img
    name = a.out or f"sim_{a.path}_{a.controller}"
    n = encode(frames(), a.width, a.height, a.fps, OUT / f"{name}.mp4", poster_at=int(len(times) * a.poster),
               crf=a.crf)
    info = dict(kind="mujoco_single", path=a.path, speed=a.speed, fps=a.fps, frames=n,
                runs=[dict(controller=a.controller, rms_cm=round(sim["rms_cm"], 3), max_cm=round(sim["max_cm"], 3))])
    write_meta(name, info)
    print(json.dumps(info))


def cmd_compare(a):
    ctrls = a.controllers
    sims = [simulate(a.path, c) for c in ctrls]
    for c, s in zip(ctrls, sims):
        print(f"{a.path} {c}: RMS {s['rms_cm']:.3f} cm, max {s['max_cm']:.2f} cm (MuJoCo, benchmark convention)",
              flush=True)
    cols = a.cols or len(ctrls)
    rows = (len(ctrls) + cols - 1) // cols
    pw, ph = a.width - a.width % 2, a.height - a.height % 2
    t_end = max(s["duration_s"] for s in sims)
    t0, t1 = (a.window if a.window else (0.0, t_end))
    if a.window:      # close-up: frame the reference and every tracked point inside the window (+ the robot)
        pts = [s["ref"][int(t0 / DT):int(t1 / DT) + 1, :2] for s in sims]
        pts += [s["point"][int(t0 / s["h"]):int(t1 / s["h"]) + 1:20] for s in sims]
        pts += [s["qpos"][int(t0 / s["h"]):int(t1 / s["h"]) + 1:20, :2] for s in sims]
        fit = np.concatenate(pts)
        cam_pad = 0.09
    else:
        fit = sims[0]["ref"][:, :2]
        cam_pad = 0.12
    margin = (a.top_margin, 0.04, 0.05, 0.04)          # top: room for the robot's height above the floor
    cam = camera_for(fit, a.elevation, a.azimuth, a.zoom, pw, ph, margin=margin, pad=cam_pad)
    trail_from = max(0.0, t0 - a.trail) if a.window else 0.0
    ref_win = (max(0.0, t0 - a.trail), t1 + 1.0) if a.window else None
    panels = [Panel(s, c, pw, ph, cam, trail_from=trail_from, ref_window=ref_win, error_line=a.error_line)
              for s, c in zip(sims, ctrls)]
    W = cols * pw + (cols - 1) * GUTTER
    H_cell = STRIP + ph
    path_name = S.PATHS.get(a.path, a.path)
    note = a.note or f"{path_name}"
    foot_left = f"{S.SIM_LABEL} · {note} · {speed_text(a.speed)}"
    foot_right = "grey: reference · coloured line: tracked point, 10 cm ahead of the axle · ring: where it should be now"
    probe_ft = S.footer(W, foot_left, foot_right + " · t = 00.0 s", size=17)
    H = rows * H_cell + (rows - 1) * GUTTER + probe_ft.height
    H += H % 2
    times = list(np.arange(t0, t1 + 1e-9, a.speed / a.fps))
    hold = int(round(a.hold * a.fps))
    times += [times[-1]] * hold
    nm = [S.names(c) for c in ctrls]

    def frames():
        for t in times:
            frame = Image.new("RGB", (W, H), S.WHITE)
            for j, (pan, s) in enumerate(zip(panels, sims)):
                img, info = pan.render(t)
                r, c = divmod(j, cols)
                x, y = c * (pw + GUTTER), r * (H_cell + GUTTER)
                if a.live_error:
                    r1, r2 = f"{S.fmt_cm(s['rms_cm'])} RMS, whole path", f"error now {info['err_cm']:.2f} cm"
                else:
                    r1, r2 = f"{S.fmt_cm(s['rms_cm'])} RMS", f"max {S.fmt_cm(s['max_cm'])}"
                frame.paste(S.strip(pw, nm[j]["strip"], nm[j]["detail"], r1, r2, family(ctrls[j])), (x, y))
                frame.paste(Image.fromarray(img), (x, y + STRIP))
            tt = min(t, t_end)
            ft = S.footer(W, foot_left, f"{foot_right} · t = {tt:4.1f} s", size=17)
            frame.paste(ft, (0, H - ft.height))
            yield np.asarray(frame)
    name = a.out or f"compare_{a.path}_{'_'.join(ctrls)}"
    if a.poster_t is not None:
        poster_at = int(np.argmin(np.abs(np.array(times) - a.poster_t)))
    else:
        poster_at = "end"
    n = encode(frames(), W, H, a.fps, OUT / f"{name}.mp4", poster_at=poster_at, crf=a.crf, poster_q=a.poster_q)
    info = dict(kind="mujoco_compare", path=a.path, speed=a.speed, fps=a.fps, frames=n, window_s=[t0, t1],
                cols=cols, elevation=a.elevation, azimuth=a.azimuth,
                rms_convention="tb3sim.sim.metrics: tracked point at the start of control tick i vs reference row i, "
                               "i < path length (same as results/classical_vs_rl.md)",
                runs=[dict(controller=c, policy=rl_policy.policy_file(c), rms_cm=round(s["rms_cm"], 4),
                           max_cm=round(s["max_cm"], 3)) for c, s in zip(ctrls, sims)])
    if a.window:
        for rr, s in zip(info["runs"], sims):
            i0, i1 = int(t0 / DT), min(int(t1 / DT) + 1, s["L"])
            rr["max_in_window_cm"] = round(float(s["errs"][i0:i1].max() * 100), 3)
            rr["t_max_in_window_s"] = round((i0 + int(np.argmax(s["errs"][i0:i1]))) * DT, 2)
    write_meta(name, info)
    print(json.dumps(info))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("single", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--path", default="eight")
        if name == "single":
            p.add_argument("--controller", default="lab8")
            p.add_argument("--no-overlay", action="store_true")
            p.add_argument("--width", type=int, default=1280)
            p.add_argument("--height", type=int, default=720)
            p.add_argument("--fps", type=int, default=40)
            p.add_argument("--elevation", type=float, default=-42)
            p.add_argument("--azimuth", type=float, default=120)
            p.add_argument("--poster", type=float, default=0.55, help="poster frame position (0-1)")
        else:
            p.add_argument("--controllers", nargs="+", default=["lab8", "pp"])
            p.add_argument("--cols", type=int, help="panels per row (default: all in one row)")
            p.add_argument("--width", type=int, default=640, help="panel width")
            p.add_argument("--height", type=int, default=360, help="panel height")
            p.add_argument("--fps", type=int, default=20)
            p.add_argument("--elevation", type=float, default=-60)
            p.add_argument("--azimuth", type=float, default=90, help="90 = x to the right, y up, as in the run plots")
            p.add_argument("--window", type=float, nargs=2, metavar=("T0", "T1"),
                           help="only this time span (s); the camera frames what happens in it")
            p.add_argument("--trail", type=float, default=3.0, help="with --window: trail drawn from T0 minus this (s)")
            p.add_argument("--error-line", action="store_true", help="line from the reference point to the tracked point")
            p.add_argument("--live-error", action="store_true", help="show the error now in each strip")
            p.add_argument("--hold", type=float, default=1.0, help="hold the last frame (s)")
            p.add_argument("--note", help="footer text after 'MuJoCo simulation'")
            p.add_argument("--poster-t", type=float, help="poster at this simulated time (default: last frame)")
            p.add_argument("--poster-q", type=int, default=84)
            p.add_argument("--top-margin", type=float, default=0.1, help="fraction of the panel kept free at the top")
        p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time, 0.5 = slow motion)")
        p.add_argument("--zoom", type=float, default=1.0)
        p.add_argument("--crf", type=int, default=26)
        p.add_argument("--out")
    a = ap.parse_args()
    (cmd_single if a.cmd == "single" else cmd_compare)(a)


if __name__ == "__main__":
    main()
