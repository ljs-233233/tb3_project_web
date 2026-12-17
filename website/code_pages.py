"""Render the team's source files as readable pages under docs/code/ (called by build.py).

Every file gets a syntax-highlighted page with line numbers (docs/code/<flat-name>.html) and a
raw copy for download (docs/code/raw/<original path>). The course-provided Lab 8 planner
(sim/tb3sim/lab8_ref/) is deliberately left out.
"""
import ast
import html
import json
import re
import shutil
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_for_filename
from pygments.style import Style
from pygments.token import (Comment, Error, Generic, Keyword, Name, Number, Operator, Punctuation,
                            String, Text)

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
OUT = ROOT / "docs" / "code"
PKG = "ros2_ws/src/tb3_tracking"

GROUPS = [
    ("ROS 2 tracking node",
     "The package that drives the real TurtleBot3 (and the Gazebo one): it reads odometry, runs a controller every 50 ms and publishes velocity commands.",
     [f"{PKG}/tb3_tracking/track.py", f"{PKG}/tb3_tracking/reference.py", f"{PKG}/tb3_tracking/controllers.py",
      f"{PKG}/tb3_tracking/pure_pursuit.py", f"{PKG}/tb3_tracking/rl_policy.py", f"{PKG}/tb3_tracking/lab8_imu.py",
      f"{PKG}/tb3_tracking/tip_guard.py", f"{PKG}/tb3_tracking/pose_fusion.py", f"{PKG}/tb3_tracking/artag.py",
      f"{PKG}/tb3_tracking/tag_tools.py", f"{PKG}/tb3_tracking/live_plot.py", f"{PKG}/tb3_tracking/plot_run.py"]),
    ("Launch file, package and configuration",
     "How the node is built and started (ROS 2 Humble, ament_python).",
     [f"{PKG}/launch/sim_world.launch.py", f"{PKG}/package.xml", f"{PKG}/setup.py", f"{PKG}/setup.cfg",
      f"{PKG}/config/arena_tags.yaml"]),
    ("Robot model and simulator",
     "The MuJoCo/MJX model of the Burger (our MJCF in place of a URDF), batched GPU rollouts, reference paths and terrain.",
     ["sim/tb3sim/burger.xml", "sim/tb3sim/sim.py", "sim/tb3sim/trajectories.py", "sim/tb3sim/dataset.py",
      "sim/tb3sim/terrain.py", "sim/tb3sim/runners.py", "sim/tb3sim/controllers.py"]),
    ("Reinforcement learning",
     "Environment, reward and PPO training of the pure and residual policies.",
     ["sim/tb3sim/rl.py", "sim/train_rl.py", "sim/tune_rl.py"]),
    ("Tuning, benchmarks and analysis",
     "Gain tuning with Optuna, the simulation benchmarks and the scripts that compare simulated and logged runs.",
     ["sim/tune_gains.py", "sim/tune_classical.py", "sim/benchmark_lab8.py", "sim/benchmark_controllers.py",
      "sim/benchmark_terrain.py", "sim/analyze_difficulty.py", "sim/check_residual.py", "sim/compare_ros_runs.py",
      "sim/make_gifs.py", "sim/sanity_check.py"]),
    ("Tests",
     "Checks that the ROS node computes exactly what was simulated and trained.",
     ["sim/test_controller_parity.py", "sim/test_rl_parity.py", "sim/test_node_offline.py", "sim/test_artag.py"]),
    ("Python environment", "Package lists for the laptop and the lab PC.",
     ["requirements-sim.txt", "requirements-train.txt"]),
    ("Analysis for this website",
     "Not part of the team's project: these scripts were written for this website to compute its tables, figures' data and "
     "numbers from the team's run logs, policies and simulators (read-only); see website/analysis/README.md.",
     [f"website/analysis/{n}" for n in (
         "run_all.py", "common.py", "01_run_metrics.py", "14_policy_replay.py", "15_inventory.py", "02_sim_rollouts.py",
         "07_identified_model.py", "03_plant_id.py", "04_pp_vs_lab8.py", "05_sensitivity.py", "06_residual_usage.py",
         "08_sim2real.py", "09_ablation.py", "10_jitter_effects.py", "13_odom_timing_stats.py", "16_pp_mechanism.py",
         "17_sim_benchmarks.py", "18_terrain.py", "19_compute_cost.py", "data.py", "tables.py", "canonical_numbers.py", "fmt.py")]),
    ("Figures, videos and pages of this website",
     "Not part of the team's project either: the scripts that drew this website's figures and diagrams, made its videos, "
     "3D models and run replays from the team's files (read-only), and build its pages; see website/media/README.md.",
     ["website/build.py", "website/code_pages.py", "website/runs_page.py",
      *[f"website/figures/{n}" for n in ("webstyle.py", "intro_diagrams.py", "results_slow_runs.py",
                                         "results_repeatability.py", "deep_common.py", "deep_s2r.py", "deep_jitter.py",
                                         "deep_pp.py")],
      *[f"website/media/{n}" for n in ("mediastyle.py", "render_sim.py", "real_videos.py", "deck_figures.py",
                                       "course_assets.py", "export_burger_glb.py", "social_image.py",
                                       "make_media_json.py")]]),
]
SITE_GROUPS = {"Analysis for this website", "Figures, videos and pages of this website"}   # not in the team's line total
SITE_GROUP = "Analysis for this website"     # the group the footer links to (#analysis)
# Personal e-mail addresses (package.xml's maintainer) are not republished on the website.
EMAIL = re.compile(r"""(?<=["'<\s])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}(?=["'>\s])""")
EXCLUDE = re.compile(r"(lab8_ref/|__init__\.py$|/resource/)")


class SiteStyle(Style):
    background_color = "#fcfcfa"
    highlight_color = "#efecfd"
    styles = {
        Text: "#1c1f2a",
        Comment: "italic #6b7080",
        Comment.Preproc: "noitalic #6b7080",
        Keyword: "#4a37c7",
        Keyword.Constant: "#4a37c7",
        Keyword.Namespace: "#4a37c7",
        Keyword.Type: "#1b64be",
        Operator: "#5b6170",
        Operator.Word: "#4a37c7",
        Punctuation: "#5b6170",
        Name: "#1c1f2a",
        Name.Builtin: "#1b64be",
        Name.Builtin.Pseudo: "#4a37c7",
        Name.Function: "#0f4a96",
        Name.Class: "#0f4a96",
        Name.Decorator: "#8a4b00",
        Name.Tag: "#4a37c7",
        Name.Attribute: "#1b64be",
        Name.Exception: "#a3262a",
        String: "#0a6e4c",
        String.Doc: "italic #6b7080",
        String.Escape: "#8a4b00",
        Number: "#a8461a",
        Generic.Emph: "italic",
        Generic.Strong: "bold",
        Error: "#a3262a",
    }


def flat(path):
    return path.replace("/", "__") + ".html"


def breakable(path):
    """A file path as HTML that may wrap after a slash (not in the middle of a name)."""
    return html.escape(path).replace("/", "/<wbr>")


def first_sentence(doc):
    """The docstring's first line if it is a whole sentence, else the first sentence of its first
    paragraph; a very long sentence is cut at a colon (what follows it is detail)."""
    first = next((ln.strip() for ln in doc.splitlines() if ln.strip()), "")
    if not first or re.search(r"[.!?]$", first):
        return first
    para = " ".join(doc.strip().split("\n\n")[0].split())
    m = re.match(r"(.+?[.!?])(?=\s|$)", para)
    line = m.group(1) if m else para
    if len(line) > 160:
        depth = 0
        for i, ch in enumerate(line):
            depth += (ch == "(") - (ch == ")")
            if ch == ":" and depth == 0 and i >= 25 and line[i + 1:i + 2] == " ":
                return line[:i]
    return line


def describe(path):
    p = ROOT / path
    text = p.read_text(errors="replace")
    if p.suffix == ".py":
        try:
            doc = ast.get_docstring(ast.parse(text)) or ""
        except SyntaxError:
            doc = ""
        line = first_sentence(doc)
    elif p.suffix == ".xml":
        m = re.search(r"<!--\s*(.*?)-->", text, re.S)
        line = first_sentence(m.group(1) if m else "")
        if p.name == "package.xml":
            m = re.search(r"<description>(.*?)</description>", text, re.S)
            line = " ".join(m.group(1).split()) if m else line
    else:   # the first block of # comment lines
        block = []
        for ln in text.splitlines():
            if ln.strip().startswith("#"):
                block.append(ln.strip().lstrip("#").strip())
            elif block:
                break
        line = first_sentence("\n".join(block))
    return line.rstrip(":")


def presentation_count():
    """The team's code size as counted for the project's presentation (website/data/numbers.json)."""
    try:
        topics = json.loads((WEB / "data" / "numbers.json").read_text())["topics"]
        return next(n["display"] for t in topics for n in t["numbers"] if n["key"] == "team_code_lines")
    except (OSError, KeyError, StopIteration, ValueError):
        return None


# Pygments marks each line with <a id="L-n" name="L-n"></a> (no href, obsolete name attribute);
# an empty <span id="L-n"> is the same link target.
LINE_ANCHOR = re.compile(r'<a id="(L-\d+)" name="L-\d+"></a>')


def build(page):
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "raw").mkdir(parents=True)
    fmt = HtmlFormatter(style=SiteStyle, linenos="table", cssclass="hl", lineanchors="L", anchorlinenos=True)
    css = fmt.get_style_defs(".hl")
    listed = {f for _, _, files in GROUPS for f in files}
    team_files = {str(p.relative_to(ROOT)) for d in ("sim", PKG) for p in (ROOT / d).rglob("*")
                  if p.is_file() and p.suffix in (".py", ".xml", ".yaml", ".cfg") and not EXCLUDE.search(str(p))}
    for missing in sorted(team_files - listed):
        print(f"note: not on the code pages: {missing}")

    cards = []
    total_lines = 0
    for title, blurb, files in GROUPS:
        items = []
        for path in files:
            src = ROOT / path
            if not src.exists():
                print(f"warning: missing {path}")
                continue
            code = src.read_text(errors="replace")
            n = code.count("\n") + (0 if code.endswith("\n") else 1)
            if title not in SITE_GROUPS:
                total_lines += n
            raw = OUT / "raw" / path
            raw.parent.mkdir(parents=True, exist_ok=True)
            redacted = EMAIL.sub("[e-mail removed]", code) if src.suffix in (".xml", ".cfg", ".yaml", ".txt") else code
            if redacted != code:
                code = redacted
                raw.write_text(code)
            else:
                shutil.copy2(src, raw)
            desc = describe(path)
            try:
                lexer = get_lexer_for_filename(src.name, code)
            except Exception:
                lexer = get_lexer_for_filename("x.txt")
            body = (f'<section class="band"><div class="wrap">'
                    f'<p class="kicker"><a href="index.html">Source code</a> · {html.escape(title)}</p>'
                    f'<div class="code-head"><h1>{breakable(path)}</h1>'
                    f'<p><a href="raw/{html.escape(path)}" download>Download</a> · {n} lines</p></div>'
                    + (f'<p class="lede">{html.escape(desc)}</p>' if desc else "")
                    + LINE_ANCHOR.sub(r'<span id="\1"></span>', highlight(code, lexer, fmt)) + "</div></section>")
            (OUT / flat(path)).write_text(page(body, root="../", title=f"{path} · TurtleBot3 tracking",
                                               description=desc or path, head=f"<style>{css}</style>",
                                               url=f"code/{flat(path)}"))
            items.append(f'<li><a href="{flat(path)}">{breakable(path)}</a>'
                         f'<span>{html.escape(desc) + " · " if desc else ""}{n} lines</span></li>')
        hid = ' id="analysis"' if title == SITE_GROUP else ""
        cards.append(f'<h2 class="sub"{hid} style="font-size:clamp(22px,2.4vw,28px);margin-top:1.6em">{html.escape(title)}</h2>'
                     f'<p>{html.escape(blurb)}</p><ul class="files">{"".join(items)}</ul>')
    counted = presentation_count()
    intro = ('<section class="band"><div class="wrap"><p class="kicker"><a href="../index.html">Project home</a></p>'
             '<h1>Source code</h1>'
             f'<p class="lede">Everything we wrote for the robot, the simulator and the analysis: {total_lines:,} lines, '
             'blank lines included, across the files below ('
             + (f"the project's presentation counted {html.escape(counted)}; " if counted else "")
             + 'the last two groups, written for this website, are not counted). '
             'Each page shows the file with line numbers and a download link. '
             'The Lab 8 trajectory planner provided by the course is not reproduced here.</p>'
             + "".join(cards) + "</div></section>")
    (OUT / "index.html").write_text(page(intro, root="../", title="Source code · TurtleBot3 tracking",
                                         description="Source code of the TurtleBot3 tracking project.", url="code/"))
    print(f"docs/code: {sum(len(f) for _, _, f in GROUPS)} files, {total_lines} lines")
