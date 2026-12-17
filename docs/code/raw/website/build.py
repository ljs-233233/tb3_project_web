"""Build the project website into docs/ (served by GitHub Pages from the /docs folder).

    python website/build.py            # everything
    python website/build.py --fast     # skip the 3D-viewer bundle and code pages

What it does:
  1. copies fonts, CSS and JS into docs/assets/ (fonts from website/node_modules; run
     `npm install` in website/ once),
  2. bundles the three.js model viewer (website/js/viewer.js -> docs/assets/js/viewer.min.js),
  3. assembles docs/index.html from website/templates/page.html and website/sections/*.html
     (in file-name order), expanding <!-- include: path --> (relative to website/) and
     rendering TeX written as \\( inline \\) or \\[ display \\] with KaTeX (HTML + MathML),
  4. renders each extra page website/pages/<name>.html to docs/<name>/index.html the same way,
  5. renders the team's source files to docs/code/ (website/code_pages.py).

CSS: website/css/site.css plus every website/css/parts/*.css (file-name order) are joined into
docs/assets/css/site.css.

Figures, videos and the 3D model are made by the scripts in website/figures and
website/media; they write into docs/assets/ directly and are not rebuilt here.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"

# Where GitHub Pages serves the site (used for the social-preview image, which must be an absolute URL).
# Change it if the site moves (another repository, a custom domain); leave "" to fall back to a relative path.
SITE_URL = "https://ljs-233233.github.io/tb3_project_fork/"

TITLE = "TurtleBot3 trajectory tracking: classical control vs. reinforcement learning"
DESCRIPTION = ("EECS C106A final project: a TurtleBot3 Burger follows reference paths with the course's Lab 8 "
               "controller, pure pursuit and reinforcement-learning policies, tested in MuJoCo, Gazebo and on the real robot.")
NAV = [("intro", "Introduction"), ("design", "Design"), ("implementation", "Implementation"),
       ("results", "Results"), ("conclusion", "Conclusion"), ("team", "Team"), ("materials", "Materials")]
FONTS = {
    "@fontsource/inter": ["inter-latin-400-normal", "inter-latin-400-italic", "inter-latin-500-normal",
                          "inter-latin-600-normal", "inter-latin-700-normal", "inter-latin-800-normal"],
    "@fontsource/jetbrains-mono": ["jetbrains-mono-latin-400-normal", "jetbrains-mono-latin-600-normal"],
}
FAVICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" '
           'fill="#13151f"/><path d="M6 22c4-9 8-12 11-8s6 1 9-6" fill="none" stroke="#a99cff" stroke-width="2.4" '
           'stroke-linecap="round"/><circle cx="26" cy="8" r="3" fill="#fff"/></svg>\n')


def copy_static():
    nm = WEB / "node_modules"
    (ASSETS / "fonts").mkdir(parents=True, exist_ok=True)
    for pkg, names in FONTS.items():
        for n in names:
            src = nm / pkg / "files" / f"{n}.woff2"
            if src.exists():
                shutil.copy2(src, ASSETS / "fonts" / src.name)
            elif not (ASSETS / "fonts" / src.name).exists():
                print(f"warning: missing font {src} (run npm install in website/)")
    (ASSETS / "css").mkdir(parents=True, exist_ok=True)
    (ASSETS / "css" / "site.css").write_text("\n".join(p.read_text() for p in css_files()))
    (ASSETS / "js").mkdir(parents=True, exist_ok=True)
    shutil.copy2(WEB / "js" / "site.js", ASSETS / "js" / "site.js")
    katex = nm / "katex" / "dist"
    if katex.exists():
        dst = ASSETS / "vendor" / "katex"
        (dst / "fonts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(katex / "katex.min.css", dst / "katex.min.css")
        for f in (katex / "fonts").glob("*.woff2"):
            shutil.copy2(f, dst / "fonts" / f.name)
    (ASSETS / "img").mkdir(parents=True, exist_ok=True)
    (ASSETS / "img" / "favicon.svg").write_text(FAVICON)
    (DOCS / ".nojekyll").touch()


def bundle_viewer():
    if not (WEB / "node_modules" / "esbuild").exists():
        print("warning: website/node_modules missing; keeping the existing viewer bundle")
        return
    subprocess.run(["npm", "run", "-s", "viewer"], cwd=WEB, check=True)


def css_files():
    return [WEB / "css" / "site.css", *sorted((WEB / "css" / "parts").glob("*.css"))]


def version():
    h = hashlib.sha1()
    for p in (*css_files(), WEB / "js" / "site.js"):
        h.update(p.read_bytes())
    return h.hexdigest()[:8]


INCLUDE = re.compile(r"<!--\s*include:\s*([^\s]+)\s*-->")
COMMENT = re.compile(r"<!--(?!\s*include:).*?-->\n?", re.S)

# Short labels for the "In this section" links under each section heading (h3.sub ids, in page order).
SECNAV = {
    "intro-goal": "End goal", "intro-why": "Why it is interesting", "intro-apps": "Applications",
    "design-criteria": "Design criteria", "design-chosen": "The design chosen", "design-tradeoffs": "Trade-offs",
    "design-robustness": "Robustness, durability, efficiency",
    "impl-hardware": "Hardware", "impl-parts": "Parts", "impl-software": "Software", "impl-system": "How it works, step by step",
    "results-table": "Results table", "results-tasks": "Tasks performed", "sim-to-real": "Sim-to-real gap",
    "jitter": "Jitter", "lab8-vs-pp": "Lab 8 vs pure pursuit", "results-terrain": "Uneven floor and terrain",
    "results-media": "Pictures and videos",
    "concl-criteria": "Results vs criteria", "concl-difficulties": "Difficulties", "concl-flaws": "Flaws and improvements",
    "team-members": "Members", "team-contrib": "Contributions",
    "mat-code": "Code", "mat-cad": "CAD models", "mat-datasheets": "Data sheets", "mat-more": "More videos, images and data",
    "mat-links": "Links",
}
SECTION = re.compile(r'(<section id="([\w-]+)" class="sec"[^>]*>)(.*?)(</section>)', re.S)
H3SUB = re.compile(r'<h3 id="([\w-]+)" class="sub"[^>]*>(.*?)</h3>', re.S)


def strip_comments(html):
    """Drop authoring comments (sources, notes) from the published HTML, outside <pre>/<script>/<style>."""
    keep = []

    def protect(m):
        keep.append(m.group(0))
        return f"\x01{len(keep) - 1}\x01"
    html = re.sub(r"<(pre|script|style|textarea)\b.*?</\1>", protect, html, flags=re.S | re.I)
    html = COMMENT.sub("", html)
    return re.sub(r"\x01(\d+)\x01", lambda m: keep[int(m.group(1))], html)


def add_section_nav(html):
    """Put an 'In this section' row of links at the end of each section's header."""
    def sec(m):
        body = m.group(3)
        links = [(i, SECNAV.get(i) or re.sub(r"<[^>]+>", "", t).split(":")[0].strip()) for i, t in H3SUB.findall(body)]
        if len(links) < 2 or "</header>" not in body:
            return m.group(0)
        nav = ('<nav class="secnav" aria-label="In this section">'
               + "".join(f'<a href="#{i}">{t}</a>' for i, t in links) + "</nav>\n    ")
        return m.group(1) + body.replace("</header>", nav + "</header>", 1) + m.group(4)
    return SECTION.sub(sec, html)
MATH = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)


def expand_includes(html, depth=0):
    def sub(m):
        p = WEB / m.group(1)
        if not p.exists():
            print(f"warning: include not found: {m.group(1)}")
            return f"<!-- missing include: {m.group(1)} -->"
        return expand_includes(p.read_text(), depth + 1) if depth < 5 else p.read_text()
    return INCLUDE.sub(sub, html)


def render_math(html):
    # leave <pre>/<code>/<script> blocks alone
    protected = []

    def protect(m):
        protected.append(m.group(0))
        return f"\x00{len(protected) - 1}\x00"
    html = re.sub(r"<(pre|code|script|style)\b.*?</\1>", protect, html, flags=re.S | re.I)
    items = [{"tex": (m.group(1) or m.group(2)).strip(), "display": m.group(1) is not None} for m in MATH.finditer(html)]
    if items:
        if not (WEB / "node_modules" / "katex").exists():
            sys.exit("katex missing: run npm install in website/")
        out = subprocess.run(["node", str(WEB / "js" / "katex_render.cjs")], input=json.dumps(items),
                             capture_output=True, text=True, check=True, cwd=WEB).stdout
        rendered = iter(json.loads(out))
        html = MATH.sub(lambda m: (f'<div class="eq">{next(rendered)}</div>' if m.group(1) is not None
                                   else next(rendered)), html)
    return re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], html)


def page(content, *, root="", title=TITLE, description=DESCRIPTION, head="", scripts="", nav_root=None):
    tpl = (WEB / "templates" / "page.html").read_text()
    nr = root if nav_root is None else nav_root
    nav = "".join(f'<a href="{nr}index.html#{i}">{t}</a>' if nr else f'<a href="#{i}">{t}</a>' for i, t in NAV)
    for k, v in dict(title=title, description=description, head=head, scripts=scripts, nav=nav,
                     content=content, version=version(), site=SITE_URL or root).items():
        tpl = tpl.replace("{{" + k + "}}", v)
    return tpl.replace("{{root}}", root)


def extras(content, root):
    scripts = f'<script type="module" src="{root}assets/js/viewer.min.js"></script>' if 'class="viewer"' in content else ""
    head = f'<link rel="stylesheet" href="{root}assets/vendor/katex/katex.min.css">' if 'class="katex' in content else ""
    return dict(scripts=scripts, head=head)


def build_index():
    parts = [p.read_text() for p in sorted((WEB / "sections").glob("*.html"))]
    content = add_section_nav(render_math(strip_comments(expand_includes("\n".join(parts)))))
    (DOCS / "index.html").write_text(page(content, **extras(content, "")))
    print(f"docs/index.html: {len(parts)} sections, {len(content) // 1024} KB")


PAGE_TITLE = re.compile(r"<!--\s*title:\s*(.+?)\s*-->")


def build_pages():
    """website/pages/<name>.html -> docs/<name>/index.html. Links in a page are relative to docs/<name>/,
    so write ../ before site paths (or {{root}}, which becomes ../). An optional first-line comment
    <!-- title: Page title --> sets the <title>."""
    for src in sorted((WEB / "pages").glob("*.html")):
        raw = src.read_text()
        m = PAGE_TITLE.search(raw)
        title = f"{m.group(1)} · TurtleBot3 tracking" if m else TITLE
        content = render_math(strip_comments(expand_includes(raw))).replace("{{root}}", "../")
        out = DOCS / src.stem / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page(content, root="../", title=title, **extras(content, "../")))
        print(f"docs/{src.stem}/index.html: {len(content) // 1024} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the viewer bundle and the code pages")
    a = ap.parse_args()
    copy_static()
    if not a.fast:
        bundle_viewer()
    build_index()
    build_pages()
    if not a.fast:
        sys.path.insert(0, str(WEB))
        import code_pages
        code_pages.build(page)


if __name__ == "__main__":
    main()
