# SPDX-License-Identifier: MIT
# The course's Sphinx configuration for NumPy 2.0.2's reference pages. It runs NumPy's own
# doc/source/conf.py, so its settings, its scalar-name step and its autosummary templates
# are NumPy's, and then keeps only the extensions that the pages of the set use. The others
# (plots, IPython, sphinx-design, graphviz, MathJax, breathe and the theme) would need
# packages that these pages do not use.
import contextlib
import os
import sys

_path = os.environ["MANUALS_UPSTREAM_CONF"]
# NumPy's conf.py prints its version and notes; the build reads its result from standard
# output, so they go to standard error.
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(open(_path, encoding="utf-8").read(), _path, "exec"))

extensions = ["sphinx.ext.autodoc", "numpydoc", "sphinx.ext.autosummary"]
