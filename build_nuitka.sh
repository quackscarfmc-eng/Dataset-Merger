#!/usr/bin/env bash
# ============================================================================
# Build a single-file native executable of Dataset Merger for Unsloth
# using Nuitka. Tested with Nuitka 4.x on Arch Linux / Cachy OS.
#
# One-time setup (Cachy OS / Arch):
#   sudo pacman -S --needed base-devel tk
#   pip install nuitka zstandard ordered-set ttkbootstrap pyarrow openpyxl
#
# Usage:
#   ./build_nuitka.sh
#   -> build/dataset-merger   (self-contained executable, ~100-200 MB)
#
# Notes:
#   - base-devel provides gcc, which Nuitka needs to compile.
#   - 'tk' provides the Tcl/Tk runtime that the tk-inter plugin bundles.
#   - The first build takes several minutes (pyarrow/numpy are large);
#     later builds are much faster thanks to the Nuitka cache.
#   - If your system restricts executing from /tmp, add:
#       --onefile-tempdir-spec=$HOME/.dataset-merger-cache
#     to the nuitka call below (or use --standalone instead of --onefile).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# Tcl 9 (and Tcl 8) keep their standard packages (msgcat, platform, http...)
# in a sibling "tcl9" / "tcl8" directory next to the main Tcl library.
# Nuitka's tk-inter plugin bundles the main tcl/tk data dirs but not this
# module directory on Linux, which later breaks Tk startup with
#     "invalid command name ::msgcat::mcmset"
# so it is bundled explicitly here. (tkinter.Tcl() needs no display.)
TCL_LIB_DIR="$(python3 -c 'import tkinter; print(tkinter.Tcl().eval("info library"))')"
EXTRA_ARGS=()
for MODULE_DIR in tcl9 tcl8; do
    D="$(dirname -- "$TCL_LIB_DIR")/$MODULE_DIR"
    if [ -d "$D" ]; then
        EXTRA_ARGS+=("--include-data-dir=$D=$MODULE_DIR")
        echo "Bundling Tcl module directory: $D"
    fi
done

python -m nuitka \
    --onefile \
    --enable-plugin=tk-inter \
    --include-package=ttkbootstrap \
    --include-package-data=ttkbootstrap \
    --include-package-data=pyarrow \
    --nofollow-import-to=pyarrow.tests \
    --nofollow-import-to=numpy.f2py \
    --remove-output \
    --output-dir=build \
    --output-filename=dataset-merger \
    --product-name="Dataset Merger for Unsloth" \
    --file-version=1.0.0 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    dataset_merger.py

echo
echo "Build finished: $(pwd)/build/dataset-merger"
echo "Quick test:      ./build/dataset-merger --version"
echo "GUI test:        ./build/dataset-merger"
