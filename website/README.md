# Project website

The source of the project website. `website/build.py` turns it into a static site in `docs/`, and
GitHub Pages serves `docs/` as it is. There is no server code and no Jekyll (`docs/.nojekyll`).

The site presents the team's work: the code, run logs, results and presentation figures in this
repository. Everything it computes from them (tables, figures, data files, videos, the 3D models) is
made by the scripts in this folder. They only **read** the rest of the repository.

## Folder map

| path | what |
|---|---|
| `sections/*.html` | the home page, one file per section, joined in file-name order: `00-hero`, `10-intro`, `20-design`, `30-implementation`, `40-results`, `50-conclusion`, `60-team`, `70-materials` |
| `parts/*.html` | larger pieces that sections include: `glossary.html`, `materials-more.html` (the three staff questions are blocks 02–04 of `sections/40-results.html`; every table is also on `pages/tables.html`) |
| `partials/tables/*.html` | the generated results tables (do not edit; see below) |
| `diagrams/*.svg` | inline diagrams (hardware, ROS graph, control loop, pipeline, task, design, delay loop) |
| `pages/*.html` | extra pages: `data.html` → `docs/data/`, `runs.html` → `docs/runs/` (both generated) |
| `templates/page.html` | the page shell: head (description, canonical link, social preview), header, navigation, footer |
| `css/site.css`, `css/parts/*.css` | styles; the parts are appended in file-name order |
| `js/site.js`, `js/viewer.js` | small page script (phone table labels, current-section highlight, figure zoom, one video at a time, video posters loaded on approach, reduced motion, scroll hints, the demo's synced video pairs); the three.js 3D viewer |
| `analysis/` | the analysis behind every table and number: see `analysis/README.md` |
| `figures/` | scripts for the site's own figures (`docs/assets/fig/*.png`) and the intro/design diagrams |
| `media/` | scripts for the videos, run replays, presentation-figure WebPs, 3D models and CAD files: see `media/README.md` |
| `data/numbers.md`, `numbers.json` | every number the text quotes, with its definition and source |
| `data/media.json`, `run_videos.json` | every video, figure and 3D file, with honest labels and the runs it shows |
| `code_pages.py` | renders the source files into the code browser (`docs/code/`) |
| `runs_page.py` | writes `pages/runs.html`, the list of all 181 logged runs with their replays |

## Build

One-time setup. Use Node 18 or newer, and the project's simulation venv (`.venv-sim`) with these extra
packages: `pandas pygments pillow imageio imageio-ffmpeg trimesh fast-simplification`.

```bash
cd website && npm install && cd ..
```

Then rebuild the site after any edit:

```bash
.venv-sim/bin/python -B website/build.py          # everything (about 2 s)
.venv-sim/bin/python -B website/build.py --fast   # skip the 3D-viewer bundle and the code pages
```

To preview it, serve `docs/` and open http://localhost:8000:

```bash
python3 -m http.server 8000 --directory docs
```

Rebuild the generated parts when their inputs change:

| what changed | run |
|---|---|
| run logs, analysis code | `.venv-sim/bin/python -B website/analysis/run_all.py` (about 28 min; `--from data.py` re-publishes in seconds) |
| table wording or layout | edit `analysis/tables.py`, then `run_all.py --only tables.py` |
| the "every run" page | `.venv-sim/bin/python -B website/runs_page.py` |
| a site figure | `cd website/figures && ../../.venv-sim/bin/python -B <script>.py` |
| videos, replays, 3D models | see `media/README.md`, then `media/make_media_json.py` |

Run `website/build.py` again afterwards.

## Editing the text

- Write plain HTML in `sections/` and `parts/`. `<!-- include: path -->` pulls in another file
  (the path is relative to `website/`). Comments are removed from the published pages. A page in
  `pages/` may start with `<!-- title: … -->` and `<!-- description: … -->` (its link-preview text).
- The build keeps a number and its unit (`0.97 cm`, `150 ms`, `0.19 m/s`) and "Lab 8" on one line by
  turning the space between them into a no-break space, in text only (not in code, maths or SVG).
- Videos: write `poster="…"` as usual. On the home page the build moves the posters of the gallery
  videos (every video without `autoplay`) to `data-poster`, and `js/site.js` loads each poster, and the
  video's metadata, when the video comes near the screen. Without JavaScript those videos show no poster.
- Phone tables (`class="stack"`) stack into label/value rows only after `js/site.js` has labelled the
  cells; without JavaScript they keep their header row and scroll sideways.
- Math: `\( inline \)` and `\[ display \]` are rendered with KaTeX at build time, so the browser needs
  no script.
- Numbers: quote them from `data/numbers.md` or the CSVs in `docs/data/`. Use cm with 2 decimals (1 decimal from 10 cm up).
  Give jitter in rad/s per 50 ms step.
- Honesty labels: the real-robot "videos" are animated plots of the robot's logged wheel odometry,
  not video footage, labelled "Real robot · odometry animation". The only video footage is the
  Implementation demo (three phone clips on the shower mats, labelled "Real robot · phone video", each synced
  to the odometry animation of the same run) and the two presentation clips on Google Drive. Real-robot errors are measured by odometry, not ground truth. Terrain control,
  the tip guard, the v5 policies and the AR tags were tested in simulation only. Keep these labels
  when you edit.
- The course-provided Lab 8 planner (`sim/tb3sim/lab8_ref/`) is deliberately not published.
- `SITE_URL` in `build.py` must point at the published site: the social-preview image, the canonical
  links (`<link rel="canonical">`, `og:url`) and `docs/404.html` (which GitHub Pages serves at any
  depth) use absolute URLs made from it.

## Placeholders for the team

The site has no placeholder boxes left. To mark a spot that still needs content (a photo, footage, a
link), add a dashed box, `<div class="placeholder">Team: …</div>`, and list any that remain with:

```bash
grep -rn 'class="placeholder' website/sections website/parts
```

## Publishing on GitHub Pages

1. Commit `docs/` and `website/`. `website/node_modules/` and `website/analysis/.cache/` are
   git-ignored.
2. In the repository's **Settings → Pages**, choose **Deploy from a branch**, then the branch and the
   **/docs** folder.
3. The site appears at `https://<owner>.github.io/<repository>/` within a minute or two.

A Pages site is always public, even when the repository is private. A private repository needs a paid
GitHub plan (Pro, Team or Enterprise) to use Pages at all.
