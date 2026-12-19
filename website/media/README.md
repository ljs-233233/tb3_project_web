# website/media: how the site's videos, figures and 3D files are made

Everything here reads the team's repository (runs, policies, simulator, presentation figures, course
design) without changing it, and writes into `docs/assets/` and `website/data/`. Run from the repo root
with the simulation venv (`.venv-sim/bin/python -B ...`); MuJoCo renders need `MUJOCO_GL=egl`.

| script | makes | notes |
|---|---|---|
| `real_videos.py curated` | `docs/assets/video/real_*.mp4/.jpg` (V1–V6, `real_one_run`) | from the run GIFs (live_plot animations of wheel odometry, not camera video); label strip per panel with the logged RMS from the run JSON; ~1.5 min |
| `real_videos.py replays` | `docs/assets/runs/<folder>/<gif stem>.mp4/.jpg` (110) + `website/data/run_videos.json` | CRF 28, poster = last frame at 480 px; the misnamed `eight_lab8.gif` gives `eight_rl_20261123-172949.mp4/.jpg`, after the run it shows; `--json-only` refreshes the JSON; ~3 min |
| `render_sim.py` | `docs/assets/video/hero_eight_lab8`, `sim_*` | MuJoCo (CPU, EGL) with the ROS node's NumPy controllers; prints RMS in the repo's benchmark convention; metrics in `renders/<name>.json`; commands below |
| `deck_figures.py` | `docs/assets/deck/*.webp` (56), `docs/assets/deck/thumb/*.webp` (56) | `presentation/out/*.png` scaled to ≤ 2000 px, WebP q92 (transparent ones lossless when smaller); 700 px copies at q82 for the gallery (`--thumbs-only` writes just those) |
| `course_assets.py` | `docs/assets/model/course2.glb`, `docs/assets/cad/` | course2 at real scale (decimated, baked height texture), the peak tile STL via the team's `terrain.tile_mesh`, the design file, the layout PNG (and the WebP copy the page shows) |
| `export_burger_glb.py` | `docs/assets/model/burger.glb` | ROBOTIS meshes as placed in `sim/tb3sim/burger.xml` |
| `social_image.py` | `docs/assets/img/social.png` | og:image, 1200 × 630 |
| `camera_media.py` | `docs/assets/video/camera_spiral_{lab8,lab8_tuned,rl_pp_smo}_uneven.mp4/.jpg`, `docs/assets/img/uneven-terrain.webp` | the Implementation demo, from the phone originals (`--src`, default `website/media/originals/`, git-ignored: about 150 MB, with the phone's GPS position): HDR tone-mapped to SDR, 960 × 540, no audio or metadata, each clip trimmed to start with its run (matched to `runs/slow_uneven/` by time stamp; the trims are measured and documented in the script); the photo cropped, sRGB, WebP, no EXIF. Needs ffmpeg (or `imageio-ffmpeg`), Pillow and `pillow-heif` |
| `make_media_json.py` | `website/data/media.json` | run last: probes every file, reads the run logs, renders and deck manifests, checks each render against `results/*.md` |

`gif_runs.csv` maps every run GIF to the run log it shows (verified by matching each GIF's last frame and
text box against re-drawn candidates). `runs/real/eight_lab8.gif` shows a pure-RL run, and
`runs/slower_real/spiral_rl_lab8_v4.gif` shows the first of its two runs; every other GIF shows the last
run of its configuration. `mediastyle.py` holds the shared colours, names and label strips.

MuJoCo renders used on the site:

    MUJOCO_GL=egl python -B website/media/render_sim.py single --path eight --controller lab8 --speed 2 --out hero_eight_lab8
    MUJOCO_GL=egl python -B website/media/render_sim.py compare --path star_slow --controllers lab8 pp rl_lab8_op rl_pp_smo \
        --cols 2 --speed 3 --fps 20 --width 640 --height 360 --elevation -60 --note "slow star" --out sim_star_slow_4up
    MUJOCO_GL=egl python -B website/media/render_sim.py compare --path star --controllers lab8 pp --window 23 30 --speed 0.5 \
        --fps 25 --width 640 --height 480 --elevation -72 --top-margin 0.16 --trail 6 --error-line --live-error --hold 1.5 \
        --poster-t 28.55 --note "half-size star at full speed, close-up of one tip" --out sim_star_corner_lab8_vs_pp
    MUJOCO_GL=egl python -B website/media/render_sim.py compare --path spiral --controllers lab8 rl --speed 1 --fps 20 \
        --width 576 --height 576 --elevation -62 --note "spiral at full speed" --out sim_spiral_lab8_vs_pure_rl

(The hero video was rendered at 1280 × 720, 40 fps, before the script switched to the benchmark error
convention; its RMS is recomputed in `renders/hero_eight_lab8.json`.)
