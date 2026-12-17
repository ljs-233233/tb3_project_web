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
| `parts/*.html` | larger pieces that sections include: `results-deep.html` (sim-to-real gap, jitter, Lab 8 vs pure pursuit), `materials-more.html` |
| `partials/tables/*.html` | the generated results tables (do not edit; see below) |
| `diagrams/*.svg` | inline diagrams (hardware, ROS graph, control loop, pipeline, task, design, delay loop) |
| `pages/*.html` | extra pages: `data.html` → `docs/data/`, `runs.html` → `docs/runs/` (both generated) |
| `templates/page.html` | the page shell: header, navigation, footer |
| `css/site.css`, `css/parts/*.css` | styles; the parts are appended in file-name order |
| `js/site.js`, `js/viewer.js` | small page script (phone table labels, current-section highlight, figure zoom, one video at a time); the three.js 3D viewer |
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
  (the path is relative to `website/`). Comments are removed from the published pages.
- Math: `\( inline \)` and `\[ display \]` are rendered with KaTeX at build time, so the browser needs
  no script.
- Numbers: quote them from `data/numbers.md` or the CSVs in `docs/data/`. Use cm with 2 decimals (1 decimal from 10 cm up).
  Give jitter in rad/s per 50 ms step.
- Honesty labels: the real-robot "videos" are animated plots of the robot's logged wheel odometry,
  not camera footage. Real-robot errors are measured by odometry, not ground truth. Terrain control,
  the tip guard, the v5 policies and the AR tags were tested in simulation only. Keep these labels
  when you edit.
- The course-provided Lab 8 planner (`sim/tb3sim/lab8_ref/`) is deliberately not published.
- `SITE_URL` in `build.py` must point at the published site, because the social-preview image needs an
  absolute URL.

## Placeholders for the team

The repository has no photos, camera footage or bios, so the site shows dashed "Team: …" boxes where
they go. To list them all:

```bash
grep -rn 'class="placeholder' website/sections website/parts
```

The boxes are:
- other team members (hero byline and Team section)
- a role and a 2–3 sentence bio for each member
- a photo of the robot (Implementation)
- demo footage and photos (Results)
- what the demo showed (Conclusion)
- the public repository link (Materials)

Replace each box with the real content, or delete it.

## Publishing on GitHub Pages

1. Commit `docs/` and `website/`. `website/node_modules/` and `website/analysis/.cache/` are
   git-ignored.
2. In the repository's **Settings → Pages**, choose **Deploy from a branch**, then the branch and the
   **/docs** folder.
3. The site appears at `https://<owner>.github.io/<repository>/` within a minute or two.

A Pages site is always public, even when the repository is private. A private repository needs a paid
GitHub plan (Pro, Team or Enterprise) to use Pages at all.
