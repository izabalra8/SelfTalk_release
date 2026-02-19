#!/usr/bin/env bash
# Setup script for SelfTalk in headless (no-display) environments.
# Run from the repo root inside the selftalk conda environment:
#   conda activate selftalk && bash setup.sh

set -e

# ── 1. System libraries ───────────────────────────────────────────────────────
# libegl1        – EGL shared library required by pyrender offscreen renderer
# libxrender1    – needed by pyglet even in headless mode
# libboost-dev   – required to compile psbody-mesh (MPI-IS/mesh)
# freeglut3      – satisfies the GLUT import inside psbody/mesh/meshviewer.py
# ffmpeg         – muxes rendered video frames with audio
apt-get update -qq
apt-get install -y \
    libegl1 \
    libxrender1 \
    libboost-dev \
    freeglut3 freeglut3-dev \
    ffmpeg

# ── 2. Python packages ────────────────────────────────────────────────────────
pip install -r requirements.txt

# psbody-mesh (MPI-IS/mesh) is not on PyPI; install from source
pip install git+https://github.com/MPI-IS/mesh.git

# ── 3. Patch psbody/mesh to skip the viewer in headless mode ─────────────────
# psbody/mesh/__init__.py unconditionally imports MeshViewer, which pulls in
# OpenGL GLUT. In a headless environment this raises NotImplementedError.
# We wrap that import in a try/except so geometry-only usage still works.
python - <<'EOF'
import pathlib, sys

try:
    import psbody.mesh as _m
    path = pathlib.Path(_m.__file__)          # …/psbody/mesh/__init__.py
except Exception as e:
    sys.exit(f"Could not import psbody.mesh: {e}")

src = path.read_text()
old = "from .meshviewer import MeshViewer, MeshViewers"
new = (
    "try:\n"
    "    from .meshviewer import MeshViewer, MeshViewers\n"
    "except Exception:\n"
    "    MeshViewer = None\n"
    "    MeshViewers = None"
)

if old in src:
    path.write_text(src.replace(old, new))
    print(f"Patched {path}")
else:
    print(f"{path} already patched — skipping")
EOF

# ── 4. FLAME template mesh ────────────────────────────────────────────────────
# demo_voca.py looks for the template at vocaset/templates/FLAME_sample.ply
# but the file ships one level up at vocaset/FLAME_sample.ply.
SRC="vocaset/FLAME_sample.ply"
DST="vocaset/templates/FLAME_sample.ply"
if [ -f "$SRC" ] && [ ! -f "$DST" ]; then
    cp "$SRC" "$DST"
    echo "Copied $SRC → $DST"
else
    echo "$DST already exists — skipping"
fi

echo ""
echo "Setup complete. Run the demo with:"
echo "  python demo_voca.py --wav_path demo/wav/test.wav --subject FaceTalk_170908_03277_TA"
