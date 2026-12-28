# SPDX-License-Identifier: MIT
# Minimal conf for a trial build of CPython 3.12.7 Doc/library/math.rst, with CPython's own
# Sphinx extension (Doc/tools/extensions/pyspecific.py) for impl-detail and friends.
import os, sys
sys.path.append(os.path.join(os.environ['CPYTHON_DOC'], 'tools', 'extensions'))
extensions = ['pyspecific', 'sphinx.ext.doctest']
project = 'Python'; copyright = '2001-2024, Python Software Foundation'
version = '3.12'; release = '3.12.7'
master_doc = 'index'; html_theme = 'basic'
# As in Doc/conf.py
manpages_url = 'https://manpages.debian.org/{path}'
