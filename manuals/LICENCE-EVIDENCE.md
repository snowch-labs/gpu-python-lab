# Manual pages: licence evidence (draft)

This prepares the course to ship pages from the Numba, NumPy and Python documentation inline
and offline, with their licence notices, as Network Lab does. It is preparation only. The
site and the lessons do not change, and no built HTML is committed.

The owner approved pages from the Numba, NumPy and Python documentation on 2026-12-28.
NVIDIA's CUDA documentation stays link-only. Nothing from it is copied into this repository.
NVIDIA pages were downloaded into a scratch folder only to compare wording (section 5).

These are technical findings for an independent licensing review. They are not legal advice.

The rules are in course-and-lab-shared, `docs/licensing-checklist.md`, section "Reference
material shipped with a course". The format is `platform/manuals/README.md` on the
`claude/shared-manual-sets` branch (commit b5dd709). That format has no Sphinx converter
yet, so the Sphinx fields in `pages.json` are a draft (see section 7).

## 1. Pages the Manuals panel links to

These links are in `content/manuals.mjs`. The lessons link to no other page of these manuals.
The panel has no NVIDIA link today.

| Upstream page | Anchors linked | Calls |
| --- | --- | --- |
| Numba 0.68.1 `cuda-reference/kernel.html` | `numba.cuda.jit`, `dispatcher-objects`, `numba.cuda.grid`, `numba.cuda.laneid`, `numba.cuda.threadIdx` (twice), `numba.cuda.blockIdx`, `numba.cuda.atomic.add`, `numba.cuda.atomic.max`, `numba.cuda.syncthreads`, `numba.cuda.shared.array` | 11 |
| Numba 0.68.1 `cuda-reference/memory.html` | `numba.cuda.to_device`, `numba.cuda.device_array_like`, `numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_host`, `…DeviceNDArray.copy_to_device` | 4 |
| Numba 0.68.1 `cuda-reference/host.html` | `numba.cuda.select_device`, `numba.cuda.current_context`, `device-management` | 3 |
| Numba 0.68.1 `cuda-reference/intrinsics.html` | `warp-intrinsics` | 1 (`shfl_down_sync`). **This page does not exist (HTTP 404).** The anchor `warp-intrinsics` is in `kernel.html` |
| Numba 0.68.1 `cuda/index.html` | none (the "Numba" line of the manuals list) | – |
| NumPy 2.0 `reference/generated/numpy.{ones,array,zeros,full,isclose,arange,concatenate}.html` | page only | 7 |
| NumPy 2.0 `reference/generated/numpy.ndarray.{size,sum,reshape,round}.html` | page only | 4 |
| NumPy 2.0 `reference/arrays.scalars.html` | `numpy.int8`, `numpy.int32`, `numpy.int64`, `numpy.float32`, `numpy.float64` | 5 |
| NumPy 2.0 `index.html` | none (the "NumPy" line of the manuals list) | – |
| Python 3.12 `library/math.html` | `math.exp` | 1 |
| Python 3.12 `index.html` | none (the "Python" line of the manuals list) | – |

On 2026-12-28 every other anchor was checked against the online pages, and each one exists.

## 2. The proposed set and the verdict for each page

A page is the unit: each page is shipped whole or not at all.

| Page id | Upstream page | Verdict | Calls served |
| --- | --- | --- | --- |
| `numba-cuda-memory` | Numba `cuda-reference/memory.html` | **Ship** (BSD-2-Clause) | 4 |
| `numba-cuda-host` | Numba `cuda-reference/host.html` | **Ship** (BSD-2-Clause) | 3 |
| `numpy.ones`, `numpy.array`, `numpy.zeros`, `numpy.full`, `numpy.arange`, `numpy.isclose`, `numpy.concatenate` | NumPy `reference/generated/…` | **Ship** (BSD-3-Clause) | 7 |
| `numpy.ndarray.size`, `numpy.ndarray.sum`, `numpy.ndarray.reshape`, `numpy.ndarray.round` | NumPy `reference/generated/…` | **Ship** (BSD-3-Clause) | 4 |
| `numpy-arrays.scalars` | NumPy `reference/arrays.scalars.html` | **Ship** (BSD-3-Clause), with the figure | 5 |
| `python-math` | Python `library/math.html` | **Ship** (PSF-2.0; code examples PSF-2.0 OR 0BSD) | 1 |
| – | Numba `cuda-reference/kernel.html` | **Leave out**: it holds text that matches NVIDIA's CUDA documentation almost word for word (section 5). Open question 1 | 12 (stay online links) |
| – | Numba `cuda-reference/intrinsics.html` | **Leave out**: the page does not exist | – |
| – | the three front pages | **Leave out**: not needed. They hold no reference text and stay online links | – |

With kernel.html left out, 24 of the panel's 36 calls can open inline: 16 NumPy, 7 Numba
and 1 Python. The 12 calls whose page is kernel.html stay online links: the 11 that link to
it, and `shfl_down_sync`, whose link should point to it.

## 3. Pinned sources

Each version is the one the course's runtime ships (runtime-gpu `runtime/sources.json`:
`numba-0.68.1`, `numpy-2.0.2.tar.gz`, `cpython-3.12.7.tar.gz` inside Pyodide 0.27.7). So
the pages describe the programs that learners actually run.

| Project | Tag | Tag object | Commit |
| --- | --- | --- | --- |
| Numba | `0.68.1` | `b1b26435ac07600a869ad665ffe5164e931db8ad` | `e304b091474599f89ed9f252700319985fa0c0ab` |
| NumPy | `v2.0.2` | `0c14d291837c9c83dd3b219edcf94d283c317daa` | `854252ded83e6b9c21c4ee80558d354d8a72484c` |
| CPython | `v3.12.7` | `c30085b0b5da62db9f0eba78e794772ff61b03cc` | `0b05ead877f909b7efe712db758012d9dbece7ce` |

Repositories: `https://github.com/numba/numba`, `https://github.com/numpy/numpy`,
`https://github.com/python/cpython`. `packages.lock` holds a `git` line for each repository
and a `file` line with the SHA-256 of every file used. `source/<name>-<commit 12>/` holds
those files, unmodified, taken from the git objects at the commit. `sha256sum -c` against
the lock passes. The sources of left-out pages are not committed. Their hashes are recorded
here: Numba `docs/source/cuda-reference/kernel.rst`
`788d197b393e35030185f5360c6944950d986b2023f62bdbe690f5a0c898ff38`, `numba/cuda/decorators.py`
`de237d7b…54e86`, `numba/cuda/dispatcher.py` `986cccf7…9c6e`.

**How the pins compare with the online pages that the panel links to today:**

- **Numba.** `numba.readthedocs.io/en/0.68.1/` names itself `0.68.1+0.ge304b09.dirty`, so it
  was built from the same commit. The installed wheel `numba==0.68.1` has the same SHA-256
  as the tag for every Python file that autodoc reads.
- **NumPy.** `numpy.org/doc/2.0/` was built from **v2.0.0**, not v2.0.2. Its
  `documentation_options.js` says `VERSION: '2.0.0'`, and its source links point to
  `blob/v2.0.0`. Between v2.0.0 and v2.0.2, none of the files these pages use changed text.
  The only differences are code in `array_equal` and `array_equiv` (`numeric.py`) and the
  scalar-docstring step in `doc/source/conf.py`. Pinning v2.0.2 matches the runtime and the
  panel's own "NumPy 2.0.2". The installed wheel `numpy==2.0.2` has the same SHA-256 as the
  tag for the four docstring files.
- **Python.** `docs.python.org/3.12/` follows the newest 3.12 release (3.12.16 at the time
  of writing). The proxy here blocks that site, so the pages were compared through git. From
  3.12.7 to 3.12.16, `math.rst` changed wording in `fmod` and `isclose`, not in `exp`.
  Pinning 3.12.7 matches the runtime.

**What each project's own docs build pins:**

| Project | Where | Sphinx and extensions |
| --- | --- | --- |
| Numba 0.68.1 | `docs/environment.yml`, `.readthedocs.yml` (built on Read the Docs, conda) | Only `docutils==0.16`. `sphinx_rtd_theme>=0.5.1`. Sphinx and `numpydoc` are not pinned. Python 3.10 in the environment file. Extensions: `sphinx.ext.intersphinx`, `sphinx.ext.todo`, `sphinx.ext.autodoc`, `numpydoc`, local `ghfiles`, and the `cuda-deprecated` directive in `conf.py` |
| NumPy 2.0.2 | `requirements/doc_requirements.txt` | `sphinx==7.2.6`, `numpydoc==1.4`, `pydata-sphinx-theme>=0.15.2`, and `sphinx-design`, `scipy`, `matplotlib`, `pandas`, `breathe>4.33.0`, `ipython!=8.1.0` unpinned. The online 2.0 pages were built with Sphinx 7.2.6 and theme 0.15.3 |
| CPython 3.12.7 | `Doc/requirements.txt`, `Doc/constraints.txt` | `sphinx~=8.0.0`, `blurb`, `sphinxext-opengraph~=0.9.0`, `sphinx-notfound-page~=1.0.0`, `python-docs-theme>=2023.3.1,!=2023.7`, and upper bounds on Sphinx's dependencies. Local extensions in `Doc/tools/extensions/` |

## 4. Licence evidence

Each place was read in the pinned source. For every page, `pages.json` holds the evidence
strings. A check confirmed that each string is in its committed file.

### Numba: `BSD-2-Clause` (pages `numba-cuda-memory`, `numba-cuda-host`)

- `LICENSE` line 1: `Copyright (c) 2012, Anaconda, Inc.`, then the two BSD conditions (line 8
  `Redistributions of source code must retain the above copyright notice,`, line 11
  `Redistributions in binary form must reproduce the above copyright`) and the disclaimer.
  There is no endorsement clause, so this is the BSD 2-Clause licence.
- `docs/source/conf.py` line 71: `copyright = u'2012-2020, Anaconda, Inc. and others'`. This
  file also holds the text of the `cuda-deprecated` warning that each page shows.
- The page sources (`memory.rst`, `host.rst`) and the docstring files (`numba/cuda/api.py`,
  `device_init.py`, `compiler.py`, `cudadrv/devicearray.py`, `cudadrv/devices.py`,
  `cudadrv/driver.py`, `cudadrv/runtime.py`) have no licence or copyright header, so the
  repository's LICENSE covers them. `LICENSES.third-party` (SHA-256 `fdc60ca2…82f2`) lists
  the vendored code. None of it is in these files.
- The pages have no images, no included files and no literalinclude.
- **Notice required:** the copyright line and the whole licence text, with every copy
  (`"inline_licence": true`). The conditions name source and binary redistribution. Shipping
  the notice in every page covers both readings.

### NumPy: `BSD-3-Clause` (13 pages)

- `LICENSE.txt` line 1: `Copyright (c) 2005-2024, NumPy Developers.` Three conditions follow,
  the third being line 16 `Neither the name of the NumPy Developers nor the names of any`.
- `doc/source/license.rst` is that same file, included literally. `doc/source/conf.py`
  line 110: `copyright = '2008-2024, NumPy Developers'`.
- Docstring files: `numpy/_core/numeric.py` (`ones`, `full`, `isclose`),
  `numpy/_core/_add_newdocs.py` (`array`, `zeros`, `arange`, `ndarray.size`, `.sum`,
  `.reshape`, `.round`, and the `generic`, `number`, `integer` … classes),
  `numpy/_core/multiarray.py` (`concatenate`) and `numpy/_core/_add_newdocs_scalars.py` (the
  scalar types). None has a licence header. `LICENSES_bundled.txt` (SHA-256 `5cbf69d9…bda`)
  lists the bundled exceptions (lapack-lite, dragon4, libdivide, Meson, spin and others).
  None of them is among these files.
- The generated pages also use `doc/source/_templates/autosummary/{base,attribute,method}.rst`
  (NumPy's own files, no header).
- `arrays.scalars.rst` shows `figures/dtype-hierarchy.png` (524 × 454 PNG, no text metadata).
  It is NumPy's own drawing: its Dia source `dtype-hierarchy.dia` is in the same folder, it
  carries no other notice, and `LICENSES_bundled.txt` does not list it. The figure is under
  LICENSE.txt like the rest of the repository. The reviewer should confirm this.
- **Notice required:** the copyright line, the three conditions and the disclaimer with every
  copy (`"inline_licence": true`). Condition 3 forbids using NumPy's name to endorse the
  course: the notice states facts and claims no endorsement.

### Python: `PSF-2.0`, code examples `PSF-2.0 OR 0BSD` (page `python-math`)

- `LICENSE` lines 62–63: `Python software and documentation are licensed under the` /
  `Python Software Foundation License Version 2.` Lines 65–67: since 3.8.6, `examples,
  recipes, and other code in the documentation are dual licensed under the PSF License
  Version 2 and the Zero-Clause BSD license.` Line 267 starts the Zero-Clause BSD text.
- `Doc/license.rst` lines 75–80 say the same thing in the documentation itself.
- `Doc/copyright.rst` lines 5–14: `Python and this documentation is:` copyright of the PSF
  (2001-2023), BeOpen.com (2000), CNRI (1995-2000) and Stichting Mathematisch Centrum
  (1991-1995). The page text may include material from the CNRI and CWI years, so the whole
  `LICENSE` (PSF, BeOpen, CNRI and CWI agreements, and 0BSD) is shipped and shown, and the
  notice lists all four copyright lines.
- PSF agreement clause 2 asks that "PSF's License Agreement and PSF's notice of copyright"
  be retained in any derivative version. In 3.12.7's LICENSE that notice is
  `Copyright (c) 2001, 2002, … 2023 Python Software Foundation; All Rights Reserved`.
  Clause 3 asks for "a brief summary of the changes made". The dated note of changes in
  every notice block provides it.
- `math.rst` has no header, no images, no included files and no third-party material.
  `Doc/license.rst` lists incorporated software, and none of it is this page.
- The converter needs CPython's `Doc/tools/extensions/pyspecific.py` (header: `:copyright:
  2008-2014 by Georg Brandl.` / `:license: Python license.`). It adds the label text
  "CPython implementation detail:" to the page. It is committed with the sources.
- **Notice required:** PSF's notice of copyright and the agreement with the page
  (`"inline_licence": true` is proposed, with the whole LICENSE), the other copyright lines
  of `Doc/copyright.rst`, and the summary of changes. Clause 7 grants no trademark rights:
  the course uses "Python" only as a name.

## 5. Check for NVIDIA text in the Numba pages

The owner's rule is that NVIDIA's CUDA documentation stays link-only. Numba's CUDA pages
describe CUDA functions, so every Numba candidate page was checked for NVIDIA wording.

**Method.** Each trial-built page (section 6) was compared with NVIDIA's documentation. The
comparison found runs of words that appear in the same order in both texts (lower case,
punctuation and leading underscores removed). Two runs that overlap by six words count as
one run. The NVIDIA texts were the CUDA C++ Programming Guide 10.2 and 12.4, the Driver API
(context, stream, event, memory, peer access, device, profiler), the Runtime API (device,
memory, peer, stream, event), the Math API (integer intrinsics, single, double, half
arithmetic, half functions, half comparison), the PTX ISA, and the Best Practices Guide, all
from docs.nvidia.com/cuda/archive. They stayed in a scratch folder and are not committed.
`math.html` from Python, which has no link to NVIDIA, was the control. Its longest run was
11 words ("the natural logarithm of the absolute value of the gamma function").

| Page | Longest runs shared with NVIDIA's text | Reading |
| --- | --- | --- |
| kernel.html | **50 words**: `numba.cuda.activemask()` (kernel.rst lines 418–425) matches the description of `__activemask()` in the Programming Guide (Warp Vote Functions, 10.2 and 12.4). Only "program" became "kernel". **21 words**: `numba.cuda.ffs(x)` (lines 454–457), the whole sentence of `__ffs` in the Math API. **12 words**: `numba.cuda.nanosleep(ns)` (lines 709–712), the sentence of `nanosleep` in the PTX ISA with "t" changed to "ns" | Copied text, near verbatim. **Leave the page out** |
| memory.html | 10 words in the `attach_global` parameter of `managed_array` (`api.py` line 161), 7 words about compute capability 6.0 | Common technical phrasing. These runs are no longer than the control's |
| host.html | 9 words and 7 words in `Stream.add_callback` (`driver.py` lines 2254–2273): the docstring is a rewording of `cuStreamAddCallback` in the Driver API, and its first sentence is the same as NVIDIA's one-line summary. 8 words: "the elapsed time between two events in milliseconds" (`event_elapsed_time`). 7 words: "information see the CUDA C programming guide" (a reference to NVIDIA) | Short phrases and a rewording. No passage is copied. Ship, but **the reviewer should confirm** this reading of `add_callback` |
| NumPy pages | none of 10 words or more | – |

Limits of this check: it compares with NVIDIA's text only, in the versions listed, and finds
copied words, not close paraphrase. It does not compare with other projects (for example
PyCUDA). The Numba docs repository is a shallow clone, so the history of each passage was
not read.

## 6. Trial build (feasibility)

The Docker daemon was not used. Each build ran in a Python 3.12 virtual environment in the
scratch folder, with a small `conf.py` per project and a staging folder that holds only the
pages of the set. The builds were successful. `trial-build/run.sh WORKDIR` repeats them in
about 20 seconds. It uses the conf files and the exact package lists
(`requirements-*.txt`) in `trial-build/`. `overlap.py` and `compare_text.py` are the
comparisons of section 5 and of this section. The conf files run each project's own pieces
from its pinned `conf.py`, so no upstream code is copied into them.

| Project | Environment | Needs | Result |
| --- | --- | --- | --- |
| Numba | `numba==0.68.1`, `numpy==2.0.2`, `sphinx==5.3.0`, `docutils==0.16`, `numpydoc==1.5.0` (wheels, x86-64 Linux) | **autodoc imports `numba.cuda`**, so Numba must be importable. The wheel is enough, and no GPU or CUDA toolkit is needed (`cuda.is_available()` is False). **`numba-cuda` must not be installed**: if it is, `numba.cuda` is NVIDIA's package and the docstrings come from it. Numba's own `conf.py` cannot be used as it is: at start it runs `_autogenerate()`, which needs a git checkout and writes listing files. The trial conf takes the `cuda-deprecated` text from that file rather than retyping it | `memory.html`, `host.html` (and `kernel.html`, for the check only). The body text is the same as online, with two exceptions: `:ref:` links to pages outside the set show the label (`cuda-deprecation-status`), not the section title, and Sphinx gives 8 "undefined label" warnings |
| NumPy | `numpy==2.0.2`, `sphinx==7.2.6`, `numpydoc==1.4.0` | **autodoc imports `numpy`**: the 2.0.2 wheel is enough, and building NumPy from source is not needed. autosummary makes the 11 function and method pages from NumPy's templates. The trial runs NumPy's `replace_scalar_type_names` from its `conf.py` (ctypes, CPython only). Plots and the theme are not needed for these pages | 11 generated pages and `arrays.scalars.html`. The text is the same as online except for unresolved `:ref:` labels (for example "partition" for the title "create arrays with regularly spaced values") and the scalar alias lines (below). The `arrays.scalars` autosummary also makes 22 small `numpy.generic.*` pages. They are not in the set, so their links become online links or plain text |
| CPython | `sphinx==8.0.2` (with `Doc/constraints.txt`), `docutils==0.21.2` | Nothing to import. Only `pyspecific.py` from `Doc/tools/extensions` (for `impl-detail`) and `sphinx.ext.doctest` (for `testsetup`) | `math.html`, no warnings |

**What the shared Sphinx converter will need:**

1. A Python environment per project with the pinned packages, and for Numba and NumPy the
   project itself importable at the pinned version (wheel). A check should compare the
   installed files with the pinned `file` lines. That comparison was done by hand here.
2. The project's local pieces taken from its own files: Numba's `cuda-deprecated` text,
   NumPy's scalar-name step and autosummary templates, CPython's `pyspecific.py`.
3. **A title for every `:ref:` whose target is outside the set.** Today the label shows in
   place of the title, which changes the visible text. The titles could come from the
   project's `objects.inv`, or from the target files, pinned too. Otherwise the converter
   must list the change in the page's note of changes.
4. **Platform text in NumPy's scalar docstrings.** `_add_newdocs_scalars.py` line 68 writes
   `Alias on this platform (<system> <machine>)` from the machine that builds the docs. The
   trial says "Linux x86_64", the online 2.0 pages say "Darwin arm64", and the course's
   runtime is wasm32, where some aliases differ (C `long` is 32-bit there). The text is
   kept, so the page states where it was built. See open question 3.

Built HTML is not committed.

## 7. Draft files in this folder

- `pages.json`: the set in the shared format, with three draft additions. It has
  `"format": "sphinx"` and a `sphinx` object on each page (environment, files that autodoc
  reads, templates, local pieces), a top-level `sphinx_builds` with the environments above,
  and `images_base` on the Scalars page. The field `draft` says this. The rest follows
  `platform/manuals/README.md` at b5dd709: `licences` and `licence_files` for BSD-2-Clause,
  BSD-3-Clause and PSF-2.0, the evidence pairs, `attribution`, `taken`, `inline_licence`
  and `left_out`.
- `packages.lock`: `git` and `file` lines for every input, as the shared format has them.
- `source/`: the unmodified files that the lock names, under `<name>-<commit 12>/`, the
  layout the shared tool writes. `.gitattributes` stops Git from changing their bytes or
  flagging their whitespace. The licence texts are `source/*/LICENSE` and
  `source/numpy-*/LICENSE.txt`. The build tool copies them into `licences/` when the set is
  built.
- `trial-build/`: the scripts of the trial build (section 6). They are not part of the
  course build.

## 8. Changes the course will need when it adopts the set (not made here)

- The `shfl_down_sync` entry links to `cuda-reference/intrinsics.html#warp-intrinsics`,
  which is a 404 page. The right link is `cuda-reference/kernel.html#warp-intrinsics`.
- The panel's "Python 3.12" should say "3.12.7" if the page is shipped from 3.12.7.

## 9. Open questions for the owner

1. **Numba's kernel.html.** It holds three passages that match NVIDIA's CUDA documentation
   almost word for word (section 5). It is the page for 12 of the panel's 36 calls (`jit`,
   launch, `grid`, `laneid`, `threadIdx.x`, `threadIdx.y`, `blockIdx`, `atomic.add`,
   `atomic.max`, `syncthreads`, `shared.array`, `shfl_down_sync`). The proposal is to leave it as an online
   link. The other choices are to ask for a qualified opinion, or to ask the Numba project
   about where the text came from. Cutting the three entries out of the page is not
   allowed, because the rules keep the text whole.
2. **host.html `Stream.add_callback`.** The docstring is a rewording of NVIDIA's
   `cuStreamAddCallback` text, and one sentence is the same. The proposal is to ship the
   page if the independent reviewer agrees. Otherwise host.html stays an online link too.
3. **NumPy's platform lines.** The Scalars page says "Alias on this platform (Linux
   x86_64)". Learners run wasm32. Ship the text as built, which keeps the text, or build in
   Pyodide (much more work)? The lesson's own text about `np.int32` and `np.int64` does not
   depend on it.
4. **The Python notice.** The proposal shows the whole CPython LICENSE in the page (inline),
   as for the BSD pages. A link to the shipped text, as Network Lab does for the GPL, may be
   enough under PSF clause 2. That is for the reviewer.
