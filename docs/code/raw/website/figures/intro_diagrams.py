"""Draw the three inline SVG diagrams of the introduction and design sections.

    cd website/figures && ../../.venv-sim/bin/python -B intro_diagrams.py

writes website/diagrams/intro-task.svg, design-lab8-pp.svg and design-residual.svg (included by
website/sections/10-intro.html and 20-design.html). Only the shared d-* classes of site.css are used.

The robot's top view is to scale, from our MuJoCo model (sim/tb3sim/burger.xml): chassis box
x in [-0.102, 0.038] m and y in [-0.07, 0.07] m around the wheel axle, wheels (radius 0.033 m) at
y = +-0.08 m, rear ball caster at x = -0.081 m, lidar (radius 0.035 m) at x = -0.032 m; the tracked
point is 0.10 m ahead of the axle (track.py, offset_l). Paths, errors, lookahead and arrows are
schematic and say so in the figure captions.
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "diagrams"

ACCENT, TEXT, TEXT2, REF, AXIS, CARD = "#5b47e0", "#1c1f2a", "#5b6170", "#a3a6ae", "#c4c1b9", "#fcfcfa"
LAB8, PP = "#257de0", "#f47230"
BODY, BODY_EDGE, TYRE, LIDAR = "#e2e0d9", "#5b6170", "#2b2f3a", "#cfccc4"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def n(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def text(x, y, s, cls="d-bs", anchor=None, raw=False, extra=""):
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text class="{cls}" x="{n(x)}" y="{n(y)}"{a}{extra}>{s if raw else esc(s)}</text>'


def sub(base, low, rest="\u200b", size=12):
    """'base' with subscript 'low', then 'rest' back on the baseline (raw SVG text content)."""
    return f'{esc(base)}<tspan dy="4" font-size="{size}">{esc(low)}</tspan><tspan dy="-4">{esc(rest)}</tspan>'


def sup(s, size=12):
    """Superscript tspan followed by a zero-width space back on the baseline (raw SVG text content)."""
    return f'<tspan dy="-6" font-size="{size}">{esc(s)}</tspan><tspan dy="6">\u200b</tspan>'


def rot(x, y, th):
    c, s = math.cos(th), math.sin(th)
    return x * c - y * s, x * s + y * c


class Robot:
    """Burger top view. Robot frame: x forward, y to the robot's right (SVG y points down); mm."""

    def __init__(self, cx, cy, th_deg, scale):
        self.cx, self.cy, self.th, self.s = cx, cy, math.radians(th_deg), scale
        self.th_deg = th_deg

    def w(self, x_mm, y_mm):
        dx, dy = rot(x_mm * self.s, y_mm * self.s, self.th)
        return self.cx + dx, self.cy + dy

    def svg(self):
        ns = 'vector-effect="non-scaling-stroke"'
        g = [f'<g transform="translate({n(self.cx)} {n(self.cy)}) rotate({n(self.th_deg)}) scale({self.s})">']
        for y0 in (-89, 71):
            g.append(f'<rect x="-33" y="{y0}" width="66" height="18" rx="5" fill="{TYRE}"/>')
        g.append(f'<rect x="-102" y="-70" width="140" height="140" rx="20" fill="{BODY}" stroke="{BODY_EDGE}" '
                 f'stroke-width="1.4" {ns}/>')
        g.append(f'<circle cx="-32" cy="0" r="35" fill="{LIDAR}" stroke="{BODY_EDGE}" stroke-width="1" {ns}/>')
        g.append(f'<circle cx="-81" cy="0" r="10" fill="none" stroke="{BODY_EDGE}" stroke-width="1.2" '
                 f'stroke-dasharray="3 3" {ns}/>')
        g.append(f'<path d="M0 -80 V80" stroke="{BODY_EDGE}" stroke-width="1.2" stroke-dasharray="5 4" {ns}/>')
        g.append("</g>")
        return "\n".join(g)


def curve(start, heading, curv_fn, s_from, s_to, step=2.0):
    """Integrate a path through `start` (arc length 0) with heading(s) = heading + integral of curv_fn.
    Returns {s: (x, y, heading)} sampled every `step` px, for s in [s_from, s_to]."""
    out = {0.0: (start[0], start[1], heading)}
    for sign, lim in ((1, s_to), (-1, s_from)):
        x, y, ph, s = start[0], start[1], heading, 0.0
        while abs(s) < abs(lim) - 1e-9:
            ds = sign * min(step, abs(lim) - abs(s))
            k = curv_fn(s + ds / 2)
            phm = ph + k * ds / 2
            x, y = x + ds * math.cos(phm), y + ds * math.sin(phm)
            ph += k * ds
            s += ds
            out[round(s, 6)] = (x, y, ph)
    return dict(sorted(out.items()))


def near(c, s):
    """Sample of curve c closest to arc length s."""
    key = min(c, key=lambda k: abs(k - s))
    return c[key]


def poly(pts):
    return "M" + " L".join(f"{n(x)} {n(y)}" for x, y in pts)


def cpath(c):
    return poly([(v[0], v[1]) for v in c.values()])


def arrow(p0, p1, marker, color, width=2.2, dash=None, shorten=0.0):
    if shorten:
        L = math.dist(p0, p1)
        p1 = (p1[0] - shorten * (p1[0] - p0[0]) / L, p1[1] - shorten * (p1[1] - p0[1]) / L)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="M{n(p0[0])} {n(p0[1])} L{n(p1[0])} {n(p1[1])}" fill="none" stroke="{color}" '
            f'stroke-width="{width}"{d} marker-end="url(#{marker})"/>')


def line(p0, p1, color=TEXT2, width=1.2, dash=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="M{n(p0[0])} {n(p0[1])} L{n(p1[0])} {n(p1[1])}" fill="none" stroke="{color}" '
            f'stroke-width="{width}"{d}{extra}/>')


def dot(p, r, fill, stroke=CARD, sw=2.0):
    return f'<circle cx="{n(p[0])}" cy="{n(p[1])}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def markers(prefix):
    out = []
    for name, col in (("a", ACCENT), ("g", TEXT2), ("k", TEXT), ("b", LAB8), ("o", PP)):
        out.append(f'<marker id="{prefix}-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{col}"/></marker>')
    return "<defs>\n" + "\n".join(out) + "\n</defs>"


def svg_open(pid, h, title, desc):
    return (f'<svg class="diagram" viewBox="0 0 1200 {h}" role="img" aria-labelledby="{pid}-t {pid}-d" '
            f'xmlns="http://www.w3.org/2000/svg">\n<title id="{pid}-t">{esc(title)}</title>\n'
            f'<desc id="{pid}-d">{esc(desc)}</desc>\n')


def unit(deg):
    return math.cos(math.radians(deg)), math.sin(math.radians(deg))


def add(p, v, k=1.0):
    return p[0] + k * v[0], p[1] + k * v[1]


# ------------------------------------------------------------------------------------------ 1. the task
def task():
    P = "intro-task"
    H = 520
    o = [svg_open(P, H, "The task: keep a point 10 cm ahead of the robot on a timed reference",
                  "Top view of the TurtleBot3 Burger at one moment of a run, drawn to scale from our MuJoCo "
                  "model: two wheels on one axle, a rear ball caster and the lidar on top. The tracked point p sits "
                  "0.10 m ahead of the midpoint of the wheel axle, beyond the robot's front edge. A grey reference "
                  "path shows where p must be and when: the reference point p_d(t) moves along it on a timetable "
                  "(dots mark where it will be 0.5, 1 and 1.5 s later). The error e(t) is the arrow from p to p_d(t), "
                  "exaggerated here. The robot has only two commands: forward speed v and turn rate omega; it cannot "
                  "move sideways. The pose (x, y, heading theta) is the axle midpoint and comes from wheel odometry. "
                  "Right: what is asked and how it is scored. 1, the reference is a timetable x_d(t), y_d(t) "
                  "sampled every 50 ms, so being late counts as error just like being off the path. 2, every "
                  "controller steers and is scored on the same point 10 cm ahead of the axle. 3, the same limits "
                  "for all: |v| at most 0.22 m/s and |omega| at most 2.0 rad/s, a new command every 50 ms. 4, the "
                  "score is the RMS of the error over the path in cm; a run reaches the goal if the error is below "
                  "5 cm after the path ends."),
         markers(P)]
    o.append('<rect class="d-lane" x="0" y="0" width="770" height="520" rx="16"/>')
    o.append('<rect class="d-lane" x="790" y="0" width="410" height="520" rx="16"/>')
    o.append(text(22, 34, "One moment of a run, seen from above", "d-lt"))
    o.append(text(22, 54, "robot to scale (our MuJoCo model); the error is exaggerated", "d-ls"))

    # reference path: an S-bend through p_d, steepest at p_d and flattening both ways
    pd = (392.0, 246.0)
    ref = curve(pd, math.radians(-38), lambda s: 0.0017 if s > 0 else -0.0017, -430, 400)
    o.append(f'<path d="{cpath(ref)}" fill="none" stroke="{REF}" stroke-width="3" stroke-linecap="round"/>')
    # the tracked point: 44 px behind p_d along the path, 16 px to its right
    qx, qy, qph = near(ref, -44)
    p = (qx - 16 * math.sin(qph), qy + 16 * math.cos(qph))
    scale, th = 1.2, -30.0
    h = unit(th)
    A = add(p, h, -100 * scale)
    rb = Robot(A[0], A[1], th, scale)

    for k, lab in ((1, "t + 0.5 s"), (2, "t + 1 s"), (3, "t + 1.5 s")):
        x, y, _ = near(ref, 95 * k)
        o.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="4.5" fill="{REF}"/>')
        o.append(text(x + 4, y + 22, lab, "d-small"))
    ex, ey, _ = near(ref, 400)
    o.append(text(ex - 2, ey - 14, "timed reference path", "d-bs", anchor="end"))

    o.append(rb.svg())
    o.append(dot(A, 5, TEXT, sw=0))
    o.append(line(A, p, TEXT, 1.6))
    # dimension of l on the robot's right side
    rgt = (-h[1], h[0])
    d0, d1 = add(A, rgt, 108), add(p, rgt, 108)
    for e in (d0, d1):
        o.append(line(add(e, rgt, -9), add(e, rgt, 9), AXIS, 1.4))
    o.append(f'<path d="M{n(d0[0])} {n(d0[1])} L{n(d1[0])} {n(d1[1])}" stroke="{TEXT2}" stroke-width="1.4" '
             f'marker-start="url(#{P}-g)" marker-end="url(#{P}-g)"/>')
    mid = add(((d0[0] + d1[0]) / 2, (d0[1] + d1[1]) / 2), rgt, 22)
    o.append(text(mid[0], mid[1], "l = 0.10 m", "d-bt", anchor="middle",
                  extra=f' transform="rotate({n(th)} {n(mid[0])} {n(mid[1])})"'))

    # error vector and the two points
    o.append(arrow(p, pd, f"{P}-a", ACCENT, 3, shorten=9))
    o.append(dot(pd, 8, CARD, TEXT, 2.4))
    o.append(dot(p, 6.5, ACCENT))
    em = ((p[0] + pd[0]) / 2, (p[1] + pd[1]) / 2)
    o.append(text(em[0] + 14, em[1] + 6, "error e(t)", "d-fl"))
    o.append(text(pd[0] - 14, pd[1] - 46, sub("reference point p", "d", "(t)"), "d-bt", anchor="end", raw=True))
    o.append(text(pd[0] - 14, pd[1] - 27, "where p must be at time t", "d-bs", anchor="end"))
    o.append(line((pd[0] - 12, pd[1] - 22), (pd[0] - 5, pd[1] - 9), TEXT2, 1.2))
    o.append(text(p[0] + 20, p[1] + 40, "tracked point p", "d-bt"))
    o.append(text(p[0] + 20, p[1] + 58, "steered and scored, 10 cm", "d-bs"))
    o.append(text(p[0] + 20, p[1] + 75, "ahead of the axle", "d-bs"))

    # commands: v along the heading on the robot's left, omega as an arc behind the robot
    v0, v1 = rb.w(-95, -122), rb.w(5, -122)
    o.append(arrow(v0, v1, f"{P}-k", TEXT, 2.4))
    o.append(text(v1[0] + 8, v1[1] + 2, "v", "d-bt"))
    o.append(text(36, v0[1] - 36, "forward speed", "d-bs"))
    R = 140
    a0, a1 = math.radians(202), math.radians(158)
    arc0 = rb.w(R * math.cos(a0), R * math.sin(a0))
    arc1 = rb.w(R * math.cos(a1), R * math.sin(a1))
    o.append(f'<path d="M{n(arc0[0])} {n(arc0[1])} A{n(R * scale)} {n(R * scale)} 0 0 0 {n(arc1[0])} {n(arc1[1])}" '
             f'fill="none" stroke="{TEXT}" stroke-width="2.4" marker-end="url(#{P}-k)"/>')
    om = rb.w(R * math.cos(math.radians(180)), 0)
    o.append(text(om[0] - 14, om[1] + 2, "ω", "d-bt", anchor="end"))
    o.append(text(om[0] - 14, om[1] + 20, "turn rate", "d-bs", anchor="end"))

    # axle label with a leader
    lab = (300, 500)
    o.append(line((A[0] + 3, A[1] + 5), (lab[0] + 6, lab[1] - 16), TEXT2, 1.2))
    o.append(text(lab[0], lab[1], "axle midpoint (x, y) and heading θ: the pose from wheel odometry", "d-bs"))

    # right lane: what is asked and how it is scored
    o.append(text(812, 34, "What is asked, and how it is scored", "d-lt"))
    o.append(text(812, 54, "the same for every controller, simulator and the robot", "d-ls"))
    cards = [
        ("1 · A timetable, not just a shape",
         ["the reference gives " + sub("x", "d", "(t), ") + sub("y", "d", "(t) every 50 ms,"),
          "so being late counts as error, just like", "being off the path"]),
        ("2 · One point for everyone",
         ["every controller steers and is scored on", "the point p, 10 cm ahead of the wheel axle"]),
        ("3 · Two commands, the same limits",
         ["forward speed |v| ≤ 0.22 m/s and turn rate", "|ω| ≤ 2.0 rad/s, a new command every 50 ms;",
          "the robot cannot move sideways"]),
        ("4 · One score",
         ["RMS of the error |e| over the path, in cm;", "the goal is reached if |e| < 5 cm after the",
          "path ends"]),
    ]
    y = 74
    for title, lines in cards:
        hh = 40 + 19 * len(lines)
        o.append(f'<rect class="d-box" x="812" y="{y}" width="366" height="{hh}" rx="12"/>')
        o.append(text(830, y + 27, title, "d-bt"))
        for i, ln in enumerate(lines):
            o.append(text(830, y + 48 + 19 * i, ln if "<tspan" in ln else esc(ln), "d-bs", raw=True))
        y += hh + 12
    o.append("</svg>\n")
    return "\n".join(o)


# ------------------------------------------------------------------------------------------ 2. Lab 8 vs PP
def lab8_pp():
    P = "design-lab8-pp"
    H = 580
    o = [svg_open(P, H, "Lab 8 and our pure pursuit steer different things",
                  "Two panels, the robot drawn to scale. Left, Lab 8 steers the tracked point p itself. The "
                  "reference point p_d moves along the point's path with velocity p_d dot. Lab 8 tells the point "
                  "to move with u = p_d dot + k e: the reference velocity fed forward plus a correction along the "
                  "error e = p_d - p (with k = 1 per second, u points from p to roughly where the reference will be 1 s "
                  "later). The part of u along the heading becomes the speed v, the sideways part becomes l omega, "
                  "so speed and turn rate are chosen independently and the robot can turn on the spot or back up. "
                  "Right, our pure pursuit steers the robot's centre (the axle midpoint) along a centre path "
                  "computed in advance, the path that keeps p on the reference. Its target is a carrot on that "
                  "centre path 0.4 s ahead in time. It drives the circular arc that leaves along the heading and "
                  "passes through the carrot: curvature kappa = 2 y_b / L_d squared, where L_d is the distance to "
                  "the carrot (never taken below 5 cm) and y_b its sideways offset. The speed keeps the timetable: "
                  "the centre reference's speed plus 4 per second times d, how far the centre is behind the centre "
                  "reference c(t), capped at 0.22 m/s and so that the turn rate stays within 2 rad/s. The turn rate "
                  "is omega = v kappa, so it cannot turn while v passes through zero, as at the star's sharp tips. "
                  "The point p is scored but not steered directly."),
         markers(P)]
    W = 590
    for x0 in (0, 610):
        o.append(f'<rect class="d-lane" x="{x0}" y="0" width="{W}" height="{H}" rx="16"/>')
    o.append(text(22, 34, "Lab 8: steer the tracked point itself", "d-lt"))
    o.append(text(22, 54, "feedback linearisation of the point 10 cm ahead, gains k = 1 /s", "d-ls"))
    o.append(text(632, 34, "Pure pursuit (ours): steer the centre along an arc", "d-lt"))
    o.append(text(632, 54, "adapted to timed paths: a carrot 0.4 s ahead on a precomputed centre path", "d-ls"))

    scale, th = 1.0, -20.0
    h = unit(th)
    left = (h[1], -h[0])

    # ---------- left: Lab 8 (1 px = 1 mm; arrows = 1 s of motion)
    A = (150.0, 372.0)
    rb = Robot(A[0], A[1], th, scale)
    p = rb.w(100, 0)
    pd = add(add(p, h, 22), left, 56)
    ref = curve(pd, math.radians(-40), lambda s: -0.0009, -330, 300)
    o.append(f'<path d="{cpath(ref)}" fill="none" stroke="{REF}" stroke-width="3" stroke-linecap="round"/>')
    ex, ey, _ = near(ref, 300)
    o.append(text(ex - 8, ey + 26, "the point's reference path", "d-small", anchor="end"))
    o.append(rb.svg())
    o.append(dot(A, 4.5, TEXT, sw=0))
    o.append(line(A, p, TEXT, 1.4))
    vd = unit(-40)
    T = add(pd, vd, 150)                     # where the reference will be 1 s later
    u = (T[0] - p[0], T[1] - p[1])
    along = u[0] * h[0] + u[1] * h[1]
    V = add(p, h, along)
    o.append(line(V, T, LAB8, 1.8, "6 4"))
    o.append(arrow(p, V, f"{P}-b", LAB8, 2.2, shorten=1))
    o.append(line(pd, add(T, vd, -6), "#fcfcfa", 7))
    o.append(arrow(pd, T, f"{P}-k", TEXT, 2.4, shorten=3))
    o.append(arrow(p, pd, f"{P}-a", ACCENT, 2.2, dash="6 4", shorten=8))
    o.append(arrow(p, T, f"{P}-b", LAB8, 3.4, shorten=1))
    o.append(dot(pd, 7, CARD, TEXT, 2.2))
    o.append(dot(p, 6, ACCENT))
    o.append(text(T[0] + 10, T[1] - 2, "u = " + sub("ṗ", "d", " + k e"), "d-bt", raw=True))
    o.append(text(T[0] + 10, T[1] + 16, "how the point is told to move", "d-small"))
    gm = ((pd[0] + T[0]) / 2, (pd[1] + T[1]) / 2)
    o.append(text(gm[0] - 12, gm[1] - 8, sub("ṗ", "d", ": reference velocity,"), "d-bs", anchor="end", raw=True))
    o.append(text(gm[0] - 12, gm[1] + 9, "fed forward", "d-bs", anchor="end"))
    o.append(text(pd[0] - 12, pd[1] + 4, sub("p", "d"), "d-bt", anchor="end", raw=True))
    em = ((p[0] + pd[0]) / 2, (p[1] + pd[1]) / 2)
    o.append(text(em[0] - 10, em[1] + 14, "e", "d-fl", anchor="end"))
    o.append(text(p[0] + 2, p[1] + 24, "p", "d-bt", anchor="middle"))
    o.append(text(V[0] + 10, V[1] + 18, "v: the part along the heading", "d-bs"))
    sm = ((V[0] + T[0]) / 2, (V[1] + T[1]) / 2)
    o.append(text(sm[0] + 12, sm[1] + 4, "l ω: the sideways part", "d-bs"))

    # ---------- right: pure pursuit
    off = 610
    cnow = (A[0] + off + 34.0, A[1] - 40.0)          # centre reference now, c(t)
    cref = curve(cnow, math.radians(-26), lambda s: -0.0034, -150, 250)
    o.append(f'<path d="{cpath(cref)}" fill="none" stroke="{REF}" stroke-width="3" stroke-dasharray="10 7" '
             f'stroke-linecap="round"/>')
    ex, ey, _ = near(cref, 250)
    o.append(text(ex - 12, ey + 6, "centre path, computed in advance", "d-small", anchor="end"))
    A2 = (A[0] + off, A[1])
    rb2 = Robot(A2[0], A2[1], th, scale)
    cx, cy, _ = near(cref, 160)
    carrot = (cx, cy)
    o.append(rb2.svg())
    # arc from the centre, leaving along the heading, through the carrot
    dx, dy = carrot[0] - A2[0], carrot[1] - A2[1]
    xb = dx * h[0] + dy * h[1]
    yb = dx * left[0] + dy * left[1]          # > 0: carrot on the robot's left
    Ld2 = xb * xb + yb * yb
    Rr = Ld2 / (2 * yb)
    o.append(f'<path d="M{n(A2[0])} {n(A2[1])} A{n(Rr)} {n(Rr)} 0 0 0 {n(carrot[0])} {n(carrot[1])}" '
             f'fill="none" stroke="{PP}" stroke-width="3.2"/>')
    foot = add(A2, h, xb)
    o.append(line(A2, add(foot, h, 36), AXIS, 1.4))
    o.append(line(A2, carrot, TEXT2, 1.4, "5 4"))
    o.append(f'<path d="M{n(foot[0])} {n(foot[1])} L{n(carrot[0])} {n(carrot[1])}" stroke="{TEXT2}" '
             f'stroke-width="1.4" marker-start="url(#{P}-g)" marker-end="url(#{P}-g)"/>')
    fm = ((foot[0] + carrot[0]) / 2, (foot[1] + carrot[1]) / 2)
    o.append(text(fm[0] + 10, fm[1] + 8, sub("y", "b"), "d-bt", raw=True))
    o.append(dot(cnow, 6, CARD, TEXT2, 2))
    o.append(dot(carrot, 8, CARD, PP, 3))
    o.append(dot(A2, 4.5, TEXT, sw=0))
    o.append(text(carrot[0] + 14, carrot[1] - 8, "carrot c(t + 0.4 s)", "d-bt"))
    o.append(text(carrot[0] + 14, carrot[1] + 10, "on the centre path", "d-small"))
    bx, by = 936, 352
    o.append(text(bx, by, "the orange arc through the carrot:", "d-bs"))
    o.append(text(bx, by + 21, "κ = 2 " + sub("y", "b", " / ") + sub("L", "d", "²,  ω = v κ"), "d-bt", raw=True))
    o.append(text(bx, by + 41, sub("L", "d", " (dashed): never below 5 cm"), "d-bs", raw=True))
    p2 = rb2.w(100, 0)
    o.append(dot(p2, 5.5, CARD, ACCENT, 2))
    o.append(text(p2[0] + 2, p2[1] + 26, "p (scored)", "d-small", anchor="middle"))
    cl = (632, 176)
    o.append(text(cl[0], cl[1], "c(t): the centre's reference now", "d-bs"))
    o.append(text(cl[0], cl[1] + 18, "d: how far the centre is behind it", "d-bs"))
    o.append(line((cl[0] + 96, cl[1] + 26), (cnow[0] - 4, cnow[1] - 6), TEXT2, 1.1))

    # ---------- bottom notes
    yl = 478
    o.append(f'<rect class="d-box" x="22" y="{yl}" width="546" height="84" rx="12"/>')
    o.append(text(38, yl + 25, "Exact feed-forward plus feedback: the error decays as e" + sup("−kt") + ", a 1 s",
                  "d-bs", raw=True))
    o.append(text(38, yl + 44, "time constant at k = 1, whatever the path's shape. v and ω are set", "d-bs"))
    o.append(text(38, yl + 63, "independently, so the robot can turn on the spot and back up.", "d-bs"))
    o.append(f'<rect class="d-box" x="632" y="{yl}" width="546" height="84" rx="12"/>')
    o.append(text(648, yl + 25, "Speed keeps the timetable: v = " + sub("v", "c", " + 4 d (per second), capped at"),
                  "d-bs", raw=True))
    o.append(text(648, yl + 44, "0.22 m/s and so that |ω| ≤ 2 rad/s. Turn rate ω = v κ: no turning while", "d-bs"))
    o.append(text(648, yl + 63, "v passes through zero, as at the star's tips. No turn-rate feed-forward.", "d-bs"))
    o.append("</svg>\n")
    return "\n".join(o)


# ------------------------------------------------------------------------------------------ 3. residual RL
def flow(p0, p1, marker):
    """An accent flow arrow in the house style (class d-flow)."""
    return f'<path class="d-flow" d="M{n(p0[0])} {n(p0[1])} L{n(p1[0])} {n(p1[1])}" marker-end="url(#{marker})"/>'


def residual():
    P = "design-residual"
    H = 512
    o = [svg_open(P, H, "Residual RL: a trusted controller drives, a small network may only nudge it",
                  "Every 50 ms in the ROS node, with plain NumPy: from the odometry pose and the reference (now and "
                  "8 points over the next second), the base controller, Lab 8 or pure pursuit, computes its command "
                  "v_b, omega_b. The policy sees 25 numbers in the robot's frame: the tracking error, a 1 s preview of "
                  "the reference, the reference velocity, its own last command and the base command. A network with "
                  "two hidden layers of 256 tanh units (72,962 weights) outputs two numbers, clipped to between -1 "
                  "and 1 and scaled by the correction band, plus or minus 0.05 m/s and 0.5 rad/s for the first "
                  "version (each later policy stores its own band). The correction is added to the base command and "
                  "the sum is clipped to the robot's limits, 0.22 m/s and 2.0 rad/s, then published on /cmd_vel. "
                  "Bottom left, "
                  "training only: PPO in MuJoCo MJX with 2,048 simulated robots at once; the reward is high when the tracked "
                  "point is on the reference (two exponentials with 5 cm and 1 cm scales) minus small penalties for "
                  "changing the command; the network starts near zero, so training starts at the base controller; "
                  "the smo policies saw poses 0 to 100 ms old, sometimes not updated, while the reward used the true "
                  "pose. Bottom right: the final command can never leave the band around the base command."),
         markers(P)]
    o.append('<rect class="d-lane" x="0" y="0" width="1200" height="312" rx="16"/>')
    o.append(text(22, 34, "Every 50 ms in the ROS node (rl_policy.py, plain NumPy)", "d-lt"))
    o.append(text(22, 54, "the same functions run batched under JAX during training", "d-ls"))

    def box(x, y, w, h, title, lines, hot=False):
        cls = "d-box d-hot" if hot else "d-box"
        r = [f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>', text(x + 14, y + 26, title, "d-bt")]
        for i, ln in enumerate(lines):
            r.append(text(x + 14, y + 46 + 18 * i, ln[1:] if ln.startswith("!") else ln, "d-mono" if ln.startswith("!") else "d-bs",
                          raw="<tspan" in ln))
        return "\n".join(r)

    o.append(box(22, 74, 168, 196, "Inputs", ["odometry pose", "x, y, θ", "", "reference now", "and 8 points over", "the next 1 s"]))
    o.append(box(226, 74, 200, 78, "Base controller", ["Lab 8 or pure pursuit", sub("→ v", "b") + ", " + sub("ω", "b")]))
    o.append(box(226, 182, 200, 88, "Observation", ["25 numbers, robot frame:", "error, 1 s preview, ref. speed,", "last and base command"]))
    o.append(box(462, 182, 176, 88, "Network", ["25 → 256 → 256 → 2", "tanh; 72,962 weights", "(the only learned part)"], hot=True))
    o.append(box(674, 182, 138, 88, "Squash", ["a = clip(output,", "−1, 1)"]))
    o.append(box(848, 182, 150, 88, "Scale to band", ["Δv·a₀, Δω·a₁", "rl_lab8: ±0.05 m/s,", "±0.5 rad/s"]))
    o.append(box(1034, 74, 146, 78, "Clip to limits", ["|v| ≤ 0.22 m/s", "|ω| ≤ 2.0 rad/s"]))
    # sum node
    sx, sy = 920, 113
    o.append(f'<circle class="d-box" cx="{sx}" cy="{sy}" r="16"/>')
    o.append(f'<path d="M{sx - 8} {sy} H{sx + 8} M{sx} {sy - 8} V{sy + 8}" stroke="{TEXT}" stroke-width="2"/>')
    # flows
    o.append(flow((190, 113), (224, 113), f"{P}-a"))
    o.append(flow((190, 226), (224, 226), f"{P}-a"))
    o.append(flow((426, 113), (sx - 18, sy), f"{P}-a"))
    o.append(text(560, 104, "base command " + sub("v", "b") + ", " + sub("ω", "b"), "d-fl", raw=True))
    o.append(flow((326, 152), (326, 180), f"{P}-a"))
    o.append(text(334, 171, "base command", "d-small"))
    o.append(flow((426, 226), (460, 226), f"{P}-a"))
    o.append(flow((638, 226), (672, 226), f"{P}-a"))
    o.append(flow((812, 226), (846, 226), f"{P}-a"))
    o.append(flow((sx, 182), (sx, sy + 18), f"{P}-a"))
    o.append(text(sx + 8, 160, "correction", "d-fl"))
    o.append(flow((sx + 16, sy), (1032, 113), f"{P}-a"))
    o.append(flow((1107, 152), (1107, 222), f"{P}-a"))
    o.append(text(1107, 244, "/cmd_vel", "d-mono", anchor="middle"))
    o.append(text(1107, 262, "to the robot, 20 Hz", "d-small", anchor="middle"))

    # bottom left: training
    o.append('<rect class="d-lane" x="0" y="332" width="770" height="180" rx="16"/>')
    o.append(text(22, 364, "Training only: PPO in MuJoCo MJX, 2,048 robots at once", "d-lt"))
    o.append(text(22, 392, "Reward per step: high when the tracked point is on the reference", "d-bs"))
    o.append(text(22, 410, "(two exponentials, 5 cm and 1 cm scales), minus small penalties for changing the command.", "d-bs"))
    o.append(text(22, 436, "The network's last layer starts near zero, so training starts from the base controller.", "d-bs"))
    o.append(text(22, 462, "smo policies (late-pose data): the pose the policy and its base see is 0–100 ms old and sometimes", "d-bs"))
    o.append(text(22, 480, "not updated, like odometry over WiFi; the reward always uses the true pose.", "d-bs"))

    # bottom right: the envelope
    o.append('<rect class="d-lane" x="790" y="332" width="410" height="180" rx="16"/>')
    o.append(text(812, 364, "The envelope", "d-lt"))
    o.append(text(812, 384, "the final command can never leave base ± band", "d-ls"))
    xs = [812 + i * 3 for i in range(121)]
    base = [444 + 26 * math.sin((x - 812) / 46.0) for x in xs]
    band = 17
    top = " L".join(f"{x} {n(b - band)}" for x, b in zip(xs, base))
    bot = " L".join(f"{x} {n(b + band)}" for x, b in reversed(list(zip(xs, base))))
    o.append(f'<path d="M{top} L{bot} Z" fill="{ACCENT}" fill-opacity="0.14"/>')
    o.append(f'<path d="M{" L".join(f"{x} {n(b)}" for x, b in zip(xs, base))}" fill="none" stroke="{TEXT2}" stroke-width="2"/>')
    fin = []
    for x, b in zip(xs, base):
        wob = 15 * math.sin((x - 812) / 9.0) * (0.6 + 0.4 * math.sin((x - 812) / 31.0))
        fin.append((x, b + max(-band, min(band, wob))))
    o.append(f'<path d="M{" L".join(f"{x} {n(y)}" for x, y in fin)}" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    o.append(text(1176, 416, "base", "d-small", anchor="end"))
    o.append(text(1176, 498, "final command", "d-fl", anchor="end"))
    o.append("</svg>\n")
    return "\n".join(o)


def drop_unused_markers(svg):
    """Keep only the <marker> definitions the drawing refers to."""
    import re
    used = set(re.findall(r'url\(#([^)]+)\)', svg))
    return re.sub(r'<marker id="([^"]+)".*?</marker>\n?', lambda m: m.group(0) if m.group(1) in used else "", svg, flags=re.S)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("intro-task", task), ("design-lab8-pp", lab8_pp), ("design-residual", residual)):
        (OUT / f"{name}.svg").write_text(drop_unused_markers(fn()))
        print(f"website/diagrams/{name}.svg")


if __name__ == "__main__":
    main()
