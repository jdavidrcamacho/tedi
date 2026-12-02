"""Sphinx configuration for tedi."""

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "tedi"
copyright = "2026, João Camacho"
author = "João Camacho"
release = "3.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
]

exclude_patterns = ["_build", ".DS_Store", "pages"]

html_theme = "sphinx_rtd_theme"
html_logo = "images/logo_tedi.png"
html_theme_options = {"logo_only": True}

napoleon_google_docstring = True
napoleon_numpy_docstring = True
autosummary_generate = True
