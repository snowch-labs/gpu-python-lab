# SPDX-License-Identifier: MIT
# The course's Sphinx configuration for Numba 0.68.1's CUDA reference pages. Numba's own
# docs/source/conf.py cannot run as it is: at start it calls _autogenerate(), which needs a
# Git checkout and writes listing files that no page of the set uses. This file runs
# Numba's conf.py without that one call, so every other setting, the text of the
# cuda-deprecated directive included, is Numba's own.
import os

_path = os.environ["MANUALS_UPSTREAM_CONF"]
_text = open(_path, encoding="utf-8").read()
_call = "\n_autogenerate()\n"
if _text.count(_call) != 1:
    raise SystemExit("Numba's conf.py has changed: look again at what this file leaves out")
exec(compile(_text.replace(_call, "\n"), _path, "exec"))

# ghfiles (a :ghfile: role) and todo are not used by the pages of the set; the build turns
# intersphinx off in any case.
extensions = [name for name in extensions if name not in ("ghfiles", "sphinx.ext.todo", "sphinx.ext.intersphinx")]
