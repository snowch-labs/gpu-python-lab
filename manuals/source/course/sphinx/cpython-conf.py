# SPDX-License-Identifier: MIT
# The course's Sphinx configuration for Python 3.12.7's Doc/library/math.rst. CPython's
# Doc/conf.py reads Include/patchlevel.h and loads several of CPython's own extensions that
# this page does not use (audit events, C API annotations, glossary search, lexers). This
# file loads only the one the page uses, pyspecific (the impl-detail directive), with the
# settings of Doc/conf.py that change how the page reads.
import os
import sys

sys.path.append(os.path.abspath("tools/extensions"))
extensions = ["pyspecific", "sphinx.ext.doctest"]

project = "Python"
version = "3.12"
release = "3.12.7"
root_doc = "contents"
highlight_language = "python3"
toc_object_entries = False
manpages_url = "https://manpages.debian.org/{path}"
smartquotes_excludes = {"languages": ["ja", "fr", "zh_TW", "zh_CN"], "builders": ["man", "text"]}
