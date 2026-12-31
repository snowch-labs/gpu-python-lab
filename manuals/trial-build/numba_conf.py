# SPDX-License-Identifier: MIT
# Minimal conf for a trial build of Numba 0.68.1 CUDA reference pages. Numba's own
# cuda_deprecation_text and CudaDeprecated directive are executed from its docs/source/conf.py
# (path in NUMBA_UPSTREAM_CONF), not copied here: running the whole file needs a git checkout.
import os, re, inspect as _inspect
from docutils import nodes
from docutils.statemachine import StringList, string2lines
from sphinx.util.docutils import SphinxDirective

_up = open(os.environ['NUMBA_UPSTREAM_CONF']).read()
exec(_up[_up.index('cuda_deprecation_text = ('):_up.index('def setup(app):')])

extensions = ['sphinx.ext.autodoc', 'numpydoc', 'sphinx.ext.intersphinx']
project = 'Numba'
copyright = '2012-2020, Anaconda, Inc. and others'
import numba
version = '.'.join(numba.__version__.split('.')[:2]); release = numba.__version__
master_doc = 'index'; html_theme = 'basic'
numpydoc_show_class_members = False
intersphinx_mapping = {}

# Trial only: record which Python files autodoc took docstrings from (AUTODOC_LOG).
_used = set()
def _record(app, what, name, obj, options, lines):
    try:
        f = _inspect.getsourcefile(_inspect.unwrap(obj) if callable(obj) else type(obj))
    except TypeError:
        f = None
    if f is None and isinstance(obj, property):
        f = _inspect.getsourcefile(obj.fget)
    _used.add((name, f))
def _write(app, exc):
    if os.environ.get('AUTODOC_LOG'):
        with open(os.environ['AUTODOC_LOG'], 'w') as out:
            for n, f in sorted(_used, key=lambda x: (str(x[1]), x[0])):
                out.write(f'{f}\t{n}\n')
def setup(app):
    app.add_directive('cuda-deprecated', CudaDeprecated)
    app.connect('autodoc-process-docstring', _record)
    app.connect('build-finished', _write)
