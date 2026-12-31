#!/bin/bash
# SPDX-License-Identifier: MIT
# Trial Sphinx build of the draft manual set (LICENCE-EVIDENCE.md, section 6). Not part of the
# course build. Needs git, uv and Python 3.12. Usage: run.sh WORKDIR
# It clones the pinned tags sparsely, makes one venv per project from requirements-*.txt,
# stages only the pages of the set with the conf files here, and builds HTML into WORKDIR/build.
# NVIDIA's documentation is never fetched by this script. overlap.py compares a built page
# with reference HTML files given on its command line.
set -euo pipefail
W=$(realpath -m "$1"); HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$W/src" "$W/build"
clone() { [ -d "$W/src/$1" ] || git clone -q --depth 1 --branch "$2" --filter=blob:none --sparse "$3" "$W/src/$1"; git -C "$W/src/$1" sparse-checkout set $4; }
clone numba 0.68.1 https://github.com/numba/numba "docs numba/cuda"
clone numpy v2.0.2 https://github.com/numpy/numpy "doc numpy/_core"
clone cpython v3.12.7 https://github.com/python/cpython "Doc"
for p in numba numpy cpython; do
  [ -x "$W/venv-$p/bin/python" ] || uv venv -q -p python3.12 "$W/venv-$p"
  uv pip install -q -p "$W/venv-$p/bin/python" -r "$HERE/requirements-$p.txt"
done
# Numba: memory, host (and kernel, only for the comparison in section 5)
S=$W/build/numba/src; rm -rf "$W/build/numba"; mkdir -p "$S/cuda-reference"
cp "$W"/src/numba/docs/source/cuda-reference/{kernel,memory,host}.rst "$S/cuda-reference/"; cp "$HERE/numba_conf.py" "$S/conf.py"
printf 'Numba CUDA reference (trial)\n============================\n\n.. toctree::\n\n   cuda-reference/kernel\n   cuda-reference/memory\n   cuda-reference/host\n' > "$S/index.rst"
NUMBA_UPSTREAM_CONF=$W/src/numba/docs/source/conf.py AUTODOC_LOG=$W/build/numba-autodoc.tsv "$W/venv-numba/bin/python" -m sphinx -E -q -b html "$S" "$W/build/numba/html"
# NumPy: 11 autosummary pages and Scalars
S=$W/build/numpy/src; rm -rf "$W/build/numpy"; mkdir -p "$S/reference"
cp -r "$W/src/numpy/doc/source/_templates" "$S/"; cp "$HERE/numpy_conf.py" "$S/conf.py"
cp "$W/src/numpy/doc/source/reference/arrays.scalars.rst" "$S/reference/"; cp -r "$W/src/numpy/doc/source/reference/figures" "$S/reference/"
printf 'Pages (trial)\n=============\n\n.. currentmodule:: numpy\n\n.. autosummary::\n   :toctree: generated/\n\n' > "$S/reference/pages.rst"
for n in ones array zeros full isclose arange concatenate ndarray.size ndarray.sum ndarray.reshape ndarray.round; do echo "   $n" >> "$S/reference/pages.rst"; done
printf 'NumPy (trial)\n=============\n\n.. toctree::\n\n   reference/pages\n   reference/arrays.scalars\n' > "$S/index.rst"
NUMPY_UPSTREAM_CONF=$W/src/numpy/doc/source/conf.py "$W/venv-numpy/bin/python" -m sphinx -E -q -b html "$S" "$W/build/numpy/html"
# Python: math
S=$W/build/cpython/src; rm -rf "$W/build/cpython"; mkdir -p "$S/library"
cp "$W/src/cpython/Doc/library/math.rst" "$S/library/"; cp "$HERE/cpython_conf.py" "$S/conf.py"
printf 'Python (trial)\n==============\n\n.. toctree::\n\n   library/math\n' > "$S/index.rst"
CPYTHON_DOC=$W/src/cpython/Doc "$W/venv-cpython/bin/python" -m sphinx -E -q -b html "$S" "$W/build/cpython/html"
echo "built: $W/build/{numba,numpy,cpython}/html"
