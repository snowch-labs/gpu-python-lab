# SPDX-License-Identifier: MIT
# Minimal conf for a trial build of NumPy 2.0.2 reference pages. The scalar-name hack is
# NumPy's own (doc/source/conf.py), executed from that file rather than retyped.
import os, re, inspect as _inspect
_up = open(os.environ['NUMPY_UPSTREAM_CONF']).read()
exec(_up[:_up.index('# As of NumPy 1.25')])
import warnings
warnings.filterwarnings("ignore", "In the future.*NumPy scalar", FutureWarning)
extensions = ['sphinx.ext.autodoc', 'numpydoc', 'sphinx.ext.autosummary', 'sphinx.ext.intersphinx']
templates_path = ['_templates']
project = 'NumPy'; copyright = '2008-2024, NumPy Developers'
import numpy
version = re.sub(r'(\d+\.\d+)\.\d+(.*)', r'\1\2', numpy.__version__); release = numpy.__version__
master_doc = 'index'; html_theme = 'basic'; autosummary_generate = True
numpydoc_use_plots = False
default_role = 'autolink'
intersphinx_mapping = {}
_used = set()
def _record(app, what, name, obj, options, lines):
    try: f = _inspect.getsourcefile(obj)
    except TypeError: f = None
    _used.add((name, f, what))
def _write(app, exc):
    if os.environ.get('AUTODOC_LOG'):
        with open(os.environ['AUTODOC_LOG'], 'w') as out:
            for n, f, w in sorted(_used, key=lambda x: (str(x[1]), x[0])): out.write(f'{f}\t{w}\t{n}\n')
def setup(app):
    app.connect('autodoc-process-docstring', _record)
    app.connect('build-finished', _write)
