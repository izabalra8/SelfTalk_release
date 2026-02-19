# SelfTalk — Headless Environment Fixes

Changes made to get `demo_voca.py` running in a headless (no-display) server environment.

---

## 1. `demo_voca.py` — Move `PYOPENGL_PLATFORM` before pyrender import

**Problem:** `os.environ['PYOPENGL_PLATFORM'] = 'egl'` was set on line 15, *after* `import pyrender` on line 11. By the time the variable was assigned, pyrender had already tried to load pyglet with X11 and crashed.

**Fix:** Moved `import os` and the env var assignment to the very top of the file, before any other imports.

```python
# Before (broken)
import pyrender          # line 11 — crashes without a display
...
os.environ['PYOPENGL_PLATFORM'] = 'egl'  # line 15 — too late

# After (fixed)
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'  # must come first
...
import pyrender
```

---

## 2. `requirements.txt` — NumPy version constraint

**Problem:** `numpy==1.21.6` was pinned, but `numba` (a dependency of `librosa`) requires NumPy ≥ 1.22. This caused an `ImportError` at runtime when librosa tried to load audio.

**Fix:** Relaxed the pin to `numpy>=1.22,<1.24` (upper bound keeps compatibility with torch 1.12.1).

```diff
- numpy==1.21.6
+ numpy>=1.22,<1.24
```

---

## 3. `setup.sh` — New setup script for headless environments

A new `setup.sh` script was created to automate all environment setup steps that cannot be captured in `requirements.txt` alone. Run it once from the repo root inside the `selftalk` conda environment:

```bash
conda activate selftalk
bash setup.sh
```

### What the script does

#### Step 1 — System packages (`apt-get`)

| Package | Reason |
|---|---|
| `libegl1` | Provides `libEGL.so`; required by pyrender's EGL offscreen renderer |
| `libxrender1` | pyglet imports `libXrender` even in headless mode |
| `libboost-dev` | Needed to compile `psbody-mesh` from source |
| `freeglut3` / `freeglut3-dev` | Satisfies the GLUT import inside `psbody/mesh/meshviewer.py` |
| `ffmpeg` | Muxes rendered video frames with the input audio into the final MP4 |

#### Step 2 — Python packages

Runs `pip install -r requirements.txt`, then installs `psbody-mesh` (MPI-IS/mesh) directly from GitHub because it is not published on PyPI:

```bash
pip install git+https://github.com/MPI-IS/mesh.git
```

#### Step 3 — Headless patch for `psbody/mesh`

`psbody/mesh/__init__.py` unconditionally imports `MeshViewer`, which pulls in `OpenGL.GLUT`. Under the EGL platform this raises `NotImplementedError: Platform does not define a GLUT font retrieval function`.

The script wraps that import in a `try/except` so that geometry-only usage (`Mesh` loading) still works:

```python
# Before
from .meshviewer import MeshViewer, MeshViewers

# After
try:
    from .meshviewer import MeshViewer, MeshViewers
except Exception:
    MeshViewer = None
    MeshViewers = None
```

#### Step 4 — FLAME template mesh location

`demo_voca.py` looks for the FLAME template at `vocaset/templates/FLAME_sample.ply`, but the file ships one level up at `vocaset/FLAME_sample.ply`. The script copies it to the expected location:

```bash
cp vocaset/FLAME_sample.ply vocaset/templates/FLAME_sample.ply
```

## Summary of Changes

### `requirements.txt`

- `numpy==1.21.6` → `numpy>=1.22,<1.24` — numba (used by librosa) requires NumPy ≥ 1.22; capped below 1.24 to stay compatible with torch 1.12.1.

### `setup.sh` — four steps

1. **System packages via apt:** `libegl1` (EGL for pyrender), `libxrender1` (pyglet headless dep), `libboost-dev` (psbody-mesh build dep), `freeglut3` (GLUT for psbody), `ffmpeg` (video muxing).
2. **Python packages:** `pip install -r requirements.txt`, then psbody-mesh from GitHub (not on PyPI).
3. **Headless patch:** wraps the `MeshViewer` import in `psbody/mesh/__init__.py` with `try/except` so the GLUT error doesn't crash geometry-only usage.
4. **Template file:** copies `vocaset/FLAME_sample.ply` into `vocaset/templates/` where `demo_voca.py` expects it.