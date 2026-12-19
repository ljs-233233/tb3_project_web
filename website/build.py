"""Build the project website into docs/ (served by GitHub Pages from the /docs folder).

    python website/build.py            # everything
    python website/build.py --fast     # skip the 3D-viewer bundle and code pages

What it does:
  1. copies fonts, CSS and JS into docs/assets/ (fonts from website/node_modules; run
     `npm install` in website/ once),
  2. bundles the three.js model viewer (website/js/viewer.js -> docs/assets/js/viewer.min.js),
  3. renders the hero to docs/index.html and each section to docs/<section>.html,
     expanding <!-- include: path --> (relative to website/) and
     rendering TeX written as \\( inline \\) or \\[ display \\] with KaTeX (HTML + MathML),
  4. renders each extra page website/pages/<name>.html to docs/<name>/index.html the same way,
  5. writes docs/404.html (GitHub Pages shows it for a missing page),
  6. renders the team's source files to docs/code/ (website/code_pages.py).

On the home page and the extra pages it also keeps a number and its unit (and "Lab 8") on one line,
and moves the posters of the gallery videos to data-poster (js/site.js loads each one when its
video comes near the screen). The three.js bundle is loaded only when a 3D viewer comes near.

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
from html import escape
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"

# Where GitHub Pages serves the site: the social-preview image and the canonical links (link rel=canonical,
# og:url) need absolute URLs, and so does docs/404.html, which GitHub serves at any depth.
# Change it if the site moves (another repository, a custom domain); leave "" to fall back to relative
# paths (no canonical links then, and 404.html works only at the top level).
SITE_URL = "https://ljs-233233.github.io/tb3_project_clone/"

TITLE = "TurtleBot3 trajectory tracking: classical control vs reinforcement learning"
DESCRIPTION = ("EECS C106A final project: a TurtleBot3 Burger follows timed paths with the course's Lab 8 "
               "controller, an adapted pure pursuit and reinforcement-learning policies, tested in MuJoCo, Gazebo "
               "and on the real robot.")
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
    "results-table": "Results table", "results-tasks": "Runs and failures", "sim-to-real": "Sim-to-real gap",
    "jitter": "Why it zigzagged", "lab8-vs-pp": "Lab 8 vs pure pursuit", "results-terrain": "The shower mat",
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
        name = dict(NAV).get(m.group(2))   # screen readers list the landmarks: tell the seven apart
        label = f"{name}: in this section" if name else "In this section"
        nav = (f'<nav class="secnav" aria-label="{label}">'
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


def page(content, *, root="", title=TITLE, description=DESCRIPTION, head="", scripts="", url=None):
    """Fill templates/page.html. title and description are plain text (escaped here). url: the page's
    address relative to SITE_URL ("" for the home page), for the canonical link and og:url; None leaves
    them out. Placeholders are filled in one pass over the template, so text inside content (such as a
    code page showing this file) is never substituted: replace {{root}} in content before calling."""
    tpl = (WEB / "templates" / "page.html").read_text()
    nav = ""
    for slug, label in NAV:
        path = f"{slug}.html"
        active = ' class="on" aria-current="page"' if url == path else ""
        nav += f'<a href="{root}{path}"{active}>{label}</a>'
    canonical = SITE_URL + url if SITE_URL and url is not None else ""
    if not canonical:
        tpl = re.sub(r"^.*\{\{canonical\}\}.*\n", "", tpl, flags=re.M)
    values = dict(title=escape(title), description=escape(description), canonical=canonical, head=head,
                  scripts=scripts, nav=nav, content=content, version=version(), site=SITE_URL or root, root=root)
    return re.sub(r"\{\{(\w+)\}\}", lambda m: values.get(m.group(1), m.group(0)), tpl)


def extras(content, root):
    scripts = ""
    if 'class="viewer"' in content:
        # The three.js bundle is the biggest file of the page and the viewers are far down: fetch it only
        # when a viewer comes within 1500 px of the screen (viewer.js then starts each viewer as before).
        spec = (root or "./") + "assets/js/viewer.min.js"
        scripts = ('<script type="module">const v=document.querySelectorAll(".viewer[data-model]");'
                   'const o=new IntersectionObserver((e)=>{if(e.some((x)=>x.isIntersecting)){o.disconnect();'
                   'import("' + spec + '");}},{rootMargin:"1500px"});v.forEach((x)=>o.observe(x));</script>')
    head = f'<link rel="stylesheet" href="{root}assets/vendor/katex/katex.min.css">' if 'class="katex' in content else ""
    return dict(scripts=scripts, head=head)


# Keep a number and its unit, and "Lab 8", on one line: the space between them becomes a no-break space,
# in the text of a page only (not in tags, attributes, code, maths or SVG).
NO_TEXT = re.compile(r"<(pre|code|script|style|textarea|svg|math)\b.*?</\1>", re.S | re.I)
TAG = re.compile(r"<(?:[^>\"']|\"[^\"]*\"|'[^']*')*>")
UNIT = re.compile(r"(\d) (cm|mm|m/s|rad/s|ms|µs|s|min|Hz|m|kg|%|°)(?![\w/])")
LAB8 = re.compile(r"\bLab 8\b")


def keep_together(html):
    kept = []

    def protect(m):
        kept.append(m.group(0))
        return f"\x02{len(kept) - 1}\x02"

    def fix(text):
        return UNIT.sub(r"\1&nbsp;\2", LAB8.sub("Lab&nbsp;8", text))
    html = NO_TEXT.sub(protect, html)
    out, pos = [], 0
    for m in TAG.finditer(html):
        out += [fix(html[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(fix(html[pos:]))
    return re.sub(r"\x02(\d+)\x02", lambda m: kept[int(m.group(1))], "".join(out))


# Browsers fetch every poster as the page opens, even with preload="none". The gallery videos (not
# the autoplaying hero) get theirs from js/site.js when they come near the screen.
LAZY_POSTER = re.compile(r'<video(?![^>]*autoplay)([^>]*?) poster="')


def build_sections():
    sections = {}
    targets = {}
    for src in sorted((WEB / "sections").glob("*.html")):
        slug = src.stem.split("-", 1)[1]
        content = add_section_nav(render_math(strip_comments(expand_includes(src.read_text()))))
        content = keep_together(content.replace("{{root}}", ""))
        sections[slug] = LAZY_POSTER.sub(r'<video\1 data-poster="', content)
        if slug != "hero":
            for anchor in re.findall(r'\bid="([\w-]+)"', content):
                targets[anchor] = f"{slug}.html"

    for slug, content in sections.items():
        home = slug == "hero"
        path = "index.html" if home else f"{slug}.html"
        title = TITLE if home else f"{dict(NAV)[slug]} · TurtleBot3 tracking"

        # Keep local jumps local and route cross-references to the page owning the ID.
        def link(match):
            target = targets.get(match.group(1))
            return f'href="{target}#{match.group(1)}"' if target and target != path else match.group(0)

        content = re.sub(r'href="#([\w-]+)"', link, content)
        options = extras(content, "")
        if home:
            # Preserve bookmarks to sections of the former single-page site.
            options["head"] += ('<script>{const pages=' + json.dumps(targets) + ';'
                                'const id=location.hash.slice(1);'
                                'if(Object.hasOwn(pages,id))location.replace(pages[id]+location.hash);}</script>')
        (DOCS / path).write_text(page(content, title=title, url="" if home else path, **options))
        print(f"docs/{path}: {len(content) // 1024} KB")


PAGE_TITLE = re.compile(r"<!--\s*title:\s*(.+?)\s*-->")
PAGE_DESCRIPTION = re.compile(r"<!--\s*description:\s*(.+?)\s*-->", re.S)


def build_pages():
    """website/pages/<name>.html -> docs/<name>/index.html. Links in a page are relative to docs/<name>/,
    so write ../ before site paths (or {{root}}, which becomes ../). Optional comments
    <!-- title: Page title --> and <!-- description: One plain sentence. --> set the <title> and the
    page description (link previews, search results; the home page's description otherwise)."""
    for src in sorted((WEB / "pages").glob("*.html")):
        raw = src.read_text()
        m = PAGE_TITLE.search(raw)
        title = f"{m.group(1)} · TurtleBot3 tracking" if m else TITLE
        m = PAGE_DESCRIPTION.search(raw)
        description = " ".join(m.group(1).split()) if m else DESCRIPTION
        content = keep_together(render_math(strip_comments(expand_includes(raw))).replace("{{root}}", "../"))
        out = DOCS / src.stem / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page(content, root="../", title=title, description=description, url=f"{src.stem}/",
                            **extras(content, "../")))
        print(f"docs/{src.stem}/index.html: {len(content) // 1024} KB")


def build_404():
    """docs/404.html. GitHub Pages serves it for any missing path, at any depth, so its links and assets
    are absolute (SITE_URL)."""
    home = SITE_URL or ""
    body = ('<section class="band"><div class="wrap"><p class="kicker">Page not found</p>'
            '<h1>This page does not exist</h1>'
            '<p class="lede">The address may be mistyped, or the page may have moved. '
            f'Start again from the <a href="{home}index.html">project home page</a>, or open the '
            f'<a href="{home}code/index.html">source code</a>, the <a href="{home}data/index.html">data</a> '
            f'or <a href="{home}runs/index.html">every run</a>.</p></div></section>')
    (DOCS / "404.html").write_text(page(body, root=home, title="Page not found · TurtleBot3 tracking"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the viewer bundle and the code pages")
    a = ap.parse_args()
    copy_static()
    if not a.fast:
        bundle_viewer()
    build_sections()
    build_pages()
    build_404()
    if not a.fast:
        sys.path.insert(0, str(WEB))
        import code_pages
        code_pages.build(page)


if __name__ == "__main__":
    main()
