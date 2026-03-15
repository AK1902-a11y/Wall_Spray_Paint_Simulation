# Simulated Paint Spraying on a Wall Mesh

**Assignment:** Simulate a spray nozzle painting a vertical wall surface using
NVIDIA Warp for GPU-accelerated spray physics and OpenUSD for 3D scene
representation.
---

## Approach

The assignment was broken into four sequential tasks, each implemented as an
independent module that can be run and verified in isolation before being wired
together in the simulation loop.

### Task 1 — Wall surface model

The wall is a 4 m × 3 m × 0.2 m cuboid defined directly in OpenUSD using the
`UsdGeom.Mesh` API. Eight vertices and twelve triangles (two per face) form the
box. The front face (Y = 0) — the surface that receives paint — is assigned
proper `[0, 1] × [0, 1]` UV coordinates via a `faceVarying` primvar named `st`,
which is the standard UV channel name expected by `UsdPreviewSurface` and
recognised by both Blender and usdview.

### Task 2 — Spray simulation

Spray physics run entirely on the GPU via a single `@wp.kernel` (NVIDIA Warp).
Each kernel thread represents one ray. Within the kernel, each thread:

1. Samples a random horizontal angle within the fan width using Warp's
   per-thread RNG.
2. Adds a smaller random vertical tilt for a realistic 3D fan shape.
3. Solves the ray–plane intersection with the wall plane (Y = 0) in closed
   form: `t = -nozzle.y / ray_dir.y`.
4. Converts the 3D hit position to a UV coordinate and writes it to a GPU
   output array.

Running 4 096 rays per step simultaneously on the RTX 4060 keeps each emission
step under 1 ms after the first-run kernel compilation.

### Task 3 — Paint accumulation

A 512 × 512 NumPy float32 array (`coverage`) acts as the paint buffer. For
each UV hit returned by the spray kernel, a pre-built 2D Gaussian blob is
added to the buffer around that pixel. The Gaussian splat makes coverage edges
soft and natural rather than pixelated. The buffer is clamped to `[0, 1]` after
each step and exported as a PNG texture (white = unpainted, blue = painted).

### Task 4 — USD texture binding

After each simulation step, the PNG texture is bound to the wall mesh using a
`UsdPreviewSurface` shader chain:

```
UsdUVTexture → UsdPrimvarReader_float2 (st) → UsdPreviewSurface → Material → Wall
```

The texture path is stored as a relative path (`./texture_NNN.png`) so USD
files remain portable. `MaterialBindingAPI.Apply()` is called on the wall prim
before binding so the stage is spec-compliant and usdview produces no warnings.
A versioned USD file is exported at every step.

### Task 5 (optional) — Nozzle animation

The nozzle sweeps the full wall in a boustrophedon (lawn-mower) grid: 6 rows
from bottom to top, 10 columns per row, alternating left→right and right→left.
This guarantees full wall coverage in 60 steps (~2 seconds on GPU).

### Visualisation

Three render pipelines were built:

| Pipeline | Tool | Output | Purpose |
|---|---|---|---|
| 2D texture animation | Matplotlib + Pillow | `simulation.gif` | Watch paint spread in UV space |
| 3D animation frames | Blender Workbench (headless) | `anim_frames/*.png` + `animation_3d.mp4` | Moving nozzle + wall in 3D perspective |
| USD inspection | Pixar usdview / usdrecord | `usd_output/*.png` | Direct USD file verification + submission screenshots |

Blender Workbench was chosen over Cycles and EEVEE for the per-frame animation
because it re-reads textures from CPU memory on every render call and works
correctly in headless mode. EEVEE requires a live OpenGL context (unavailable
headless) and Cycles caches GPU textures across renders within a session.

---

## Tech Stack

| Tool | Version | Role |
|---|---|---|
| **NVIDIA Warp** | 1.12.0 | GPU spray kernel — 4 096 rays in parallel on CUDA |
| **OpenUSD** (`usd-core`) | 26.3 | Wall mesh, UV coords, material, per-step USD export |
| **Pixar usdview** | 25.08 (NVIDIA prebuilt) | Direct USD file inspection and screenshots |
| **Blender** | 5.0.1 (snap) | 3D rendering and USD visualisation |
| **Matplotlib** | 3.10.8 | Standalone module verification + live 2D playback |
| **Pillow** | 12.1.1 | PNG texture export + animated GIF stitching |
| **NumPy** | 2.2.6 | Coverage buffer arithmetic and Gaussian splat |
| **Python venv** | 3.10 | Isolated environment (avoids ROS 2 package conflicts) |

---

## Project Structure

```
origin/
├── main.py              # Simulation entry point — runs the full loop
├── wall.py              # Task 1: OpenUSD wall mesh + UV coordinates
├── spray.py             # Task 2: Warp GPU spray kernel
├── paint.py             # Task 3: Coverage buffer + Gaussian splat + PNG export
├── visualizer.py        # Task 4: USD texture binding + per-step file export
├── animate.py           # 2D live playback + animated GIF export
├── blender_animate.py   # Headless Blender — per-frame Workbench animation
├── requirements.txt
└── output/
    ├── stage_000.usd            # Initial USD scene (unpainted wall)
    ├── stage_NNN.usd            # Per-step USD scenes with paint texture bound
    ├── stage_final.usd          # Final fully-painted USD scene
    ├── texture_000.png          # Per-step paint textures
    ├── texture_final.png
    ├── simulation.gif           # Animated GIF — paint spreading in 2D
    ├── wall_verify.png          # Wall mesh wireframe verification plot
    ├── spray_verify.png         # Spray fan pattern verification plot
    ├── paint_verify.png         # Paint accumulation progression plot
    ├── usd_output/
    │   ├── usdview_initial.png      # usdrecord screenshot — unpainted wall
    │   ├── usdview_intermediate.png # usdrecord screenshot — ~50% painted
    │   └── usdview_final.png        # usdrecord screenshot — fully painted
    └── renders/
        ├── anim_frames/             # Per-frame Workbench renders
        └── animation_3d.mp4         # Stitched 3D animation video
```

---

## Prerequisites

### System

- Ubuntu 22.04 / 24.04
- Python 3.10
- NVIDIA GPU with CUDA (tested: RTX 4060 Laptop, CUDA 12.9)
- Blender 5.0+ with USD import support

### Install Blender

```bash
sudo snap install blender --classic
```

### Install Pixar usdview (NVIDIA prebuilt binaries)

> **usdview must be downloaded from the NVIDIA Developer Centre — it is not
> available via pip or apt.**
> Go to [developer.nvidia.com/usd](https://developer.nvidia.com/usd), sign in
> with a free NVIDIA account, and download the **Python 3.12 Linux** build
> (filename `usd.py312.linux-x86_64.release.zip` or similar).

1. Download the prebuilt Linux binaries from
   [developer.nvidia.com/usd](https://developer.nvidia.com/usd) — free
   NVIDIA account required. Choose the **Python 3.12 Linux** build.
2. Extract and install to `~/usd_root/`:
   ```bash
   mkdir -p ~/usd_root
   unzip ~/Downloads/usd.py312.*.zip -d ~/usd_root --strip-components=1
   chmod -R +x ~/usd_root/bin/ ~/usd_root/scripts/ ~/usd_root/python/bin/
   ```
3. Install required X11 / Qt dependencies:
   ```bash
   sudo apt-get install -y \
     libxkbcommon-x11-0 libxcb-xinerama0 libxcb-image0 libxcb-shape0 \
     libxcb-render-util0 libxcb-icccm4 libxcb-keysyms1 libxcb-cursor0
   ```
4. Verify the install:
   ```bash
   source ~/usd_root/scripts/set_usd_env.sh
   source ~/usd_root/scripts/set_usd_python_env.sh
   usdview --help
   ```

### Python environment

```bash
cd origin/
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Simulation

### 1. Activate the environment

```bash
cd /home/pete/origin
source venv/bin/activate
```

### 2. Run the full simulation (60 steps, ~2 seconds)

```bash
python3 main.py
```

Expected output:

```
============================================================
 Paint Spray Simulation
 6 rows × 10 cols = 60 total steps  (2D grid sweep)
 Nozzle Y=2.0m  rows=6  cols=10  fan=35.0°  rays=4096
============================================================
[main] step  0 / 60  — initial state saved (wall unpainted)
[main] step   1 / 60  nozzle_x=-1.70m  coverage=6.3%
...
[main] step  60 / 60  nozzle_x=-1.70m  coverage=100.0%
============================================================
[main] Simulation complete in 2.2s
[main] Final wall coverage: 100.0%
============================================================
```

This produces all USD files and texture PNGs.

### 3. Watch the simulation as animation

**Animated GIF** (open in any browser):

```bash
python3 animate.py --gif
xdg-open output/simulation.gif
```

**Live Matplotlib window** (frame by frame):

```bash
python3 animate.py --live
```

**Both at once:**

```bash
python3 animate.py
```

### 4. Generate the 3D Blender animation

```bash
/snap/bin/blender --background --python blender_animate.py
```

Stitch the rendered frames into a video:

```bash
cd output/renders
ffmpeg -y -framerate 8 -i anim_frames/frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p -crf 18 animation_3d.mp4
```

### 5. View USD files in usdview (interactive GUI)

#### One-time environment setup

Run these two lines once per terminal session before using any USD tool:

```bash
source ~/usd_root/scripts/set_usd_env.sh
source ~/usd_root/scripts/set_usd_python_env.sh
```

#### Launch usdview

```bash
# Force X11 mode (required on systems with Wayland active)
PATH="$USD_PYTHON_DIR/bin:$PATH" QT_QPA_PLATFORM=xcb \
    usdview /home/pete/origin/output/stage_final.usd
```

#### Loading different USD files

Open any of the 62 stage files to inspect paint at that step:

```bash
# Initial state — wall unpainted, no texture
PATH="$USD_PYTHON_DIR/bin:$PATH" QT_QPA_PLATFORM=xcb \
    usdview /home/pete/origin/output/stage_000.usd

# Intermediate — ~50% painted
PATH="$USD_PYTHON_DIR/bin:$PATH" QT_QPA_PLATFORM=xcb \
    usdview /home/pete/origin/output/stage_030.usd

# Final — fully painted
PATH="$USD_PYTHON_DIR/bin:$PATH" QT_QPA_PLATFORM=xcb \
    usdview /home/pete/origin/output/stage_final.usd
```

Inside the usdview window:
- **Rotate** — left-click drag
- **Pan** — middle-click drag (or Alt + left-click drag)
- **Zoom** — scroll wheel
- **Frame selected prim** — press **F**
- **Toggle display colour / texture** — View menu → Shading Mode → *Default Lighting*
- **Save a screenshot** — **File → Export Viewer to Image…** → choose PNG

#### Headless screenshots (no display required)

`usdrecord` renders any USD file to a PNG without opening a GUI window.
Screenshots are saved to `output/usd_output/`:

```bash
# Set up environment first (see above)
mkdir -p /home/pete/origin/output/usd_output

# Initial state
usdrecord --imageWidth 1280 --renderer Storm \
    /home/pete/origin/output/stage_000.usd \
    /home/pete/origin/output/usd_output/usdview_initial.png

# Intermediate (~50% painted)
usdrecord --imageWidth 1280 --renderer Storm \
    /home/pete/origin/output/stage_030.usd \
    /home/pete/origin/output/usd_output/usdview_intermediate.png

# Final (fully painted)
usdrecord --imageWidth 1280 --renderer Storm \
    /home/pete/origin/output/stage_final.usd \
    /home/pete/origin/output/usd_output/usdview_final.png
```

Pre-generated screenshots are already saved in `output/usd_output/`.

### 6. Verify individual modules

Each module can be run standalone to confirm it works in isolation:

```bash
python3 wall.py       # → output/wall_verify.png    (3D wireframe)
python3 spray.py      # → output/spray_verify.png   (UV scatter + ray fan)
python3 paint.py      # → output/paint_verify.png   (accumulation over 10 steps)
python3 visualizer.py # → output/stage_000..004.usd (USD reload check)
```

---

## Configurable Parameters

All key parameters are at the top of each module:

| Parameter | File | Default | Effect |
|---|---|---|---|
| `NUM_COLS` | `main.py` | 10 | Horizontal nozzle positions per row |
| `NUM_ROWS` | `main.py` | 6 | Vertical rows (controls full-height coverage) |
| `NOZZLE_Y` | `main.py` | 2.0 m | Distance of nozzle from wall |
| `FAN_WIDTH_DEG` | `main.py` | 35° | Spray fan angular spread |
| `NUM_RAYS` | `main.py` | 4096 | Rays per step — more = smoother coverage |
| `SPLAT_STRENGTH` | `main.py` | 0.20 | Paint deposited per hit |
| `SPLAT_SIGMA` | `paint.py` | 8 px | Gaussian softness of each paint splat |
| `TEXTURE_W/H` | `paint.py` | 512 × 512 | Paint texture resolution |
| `WALL_WIDTH` | `wall.py` | 4.0 m | Wall physical width |
| `WALL_HEIGHT` | `wall.py` | 3.0 m | Wall physical height |
| `PAINT_COLOR` | `paint.py` | Blue | RGB colour of the paint |

---

## Assignment Deliverables

| Deliverable | Status | Location |
|---|---|---|
| Task 1 — Wall cuboid mesh in OpenUSD | Done | `wall.py`, `output/stage_000.usd` |
| Task 2 — Triangular fan spray with Warp kernel | Done | `spray.py` |
| Task 3 — Incremental paint accumulation | Done | `paint.py` |
| Task 4 — Texture applied to USD, saved per step | Done | `visualizer.py`, `output/stage_NNN.usd` |
| Task 5 — Nozzle animated across full wall | Done | `main.py` (boustrophedon grid) |
| Complete simulation code | Done | All `.py` files |
| USD files showing stages | Done | `output/stage_000.usd` → `output/stage_060.usd` |
| Texture images showing stages | Done | `output/texture_000.png` → `output/texture_060.png` |
| Screenshots from usdview | Done | `output/usd_output/usdview_initial.png`, `usdview_intermediate.png`, `usdview_final.png` |
| Video/animation | Done | `output/simulation.gif`, `output/renders/animation_3d.mp4` |

---

## Notes

- **Warp kernel compile time:** First run ~400 ms (compiles to CUDA PTX and
  caches at `~/.cache/warp/1.12.0/`). Subsequent runs ~0.5 ms.
- **Blender version:** 5.0.1 via snap (`/snap/bin/blender`) has native USD
  import. The system apt Blender 3.0.1 does not — always use the snap binary.
- **UV layer name:** Blender imports the USD `st` primvar as a UV layer named
  `st`. The material scripts explicitly set `wall.data.uv_layers.active` to
  `st` before rendering.
- **usdview launch:** Use `QT_QPA_PLATFORM=xcb` to force X11 mode on systems
  with both X11 and Wayland active. The bundled Python 3.12 in `~/usd_root/`
  is used because usdview requires exactly Python 3.12.
- **USD texture paths:** All stage files use relative texture paths
  (`./texture_NNN.png`) so the output folder is self-contained and portable.
