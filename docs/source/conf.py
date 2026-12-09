# Sphinx configuration of the LatSpectral documentation, adapted from
# labc's. Build it with
#   pip install -e ".[docs]"
#   sphinx-build -W docs/source docs/build/html
# The package is imported as installed, so there is no sys.path line.
# Options: https://www.sphinx-doc.org/en/master/usage/configuration.html

import shutil
from importlib import metadata
from pathlib import Path

project = 'LatSpectral'
author = 'Alessandro Barone'
copyright = '2021-2026, Alessandro Barone'
release = metadata.version('latspectral')

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'numpydoc',
    'myst_nb',
]

# Links to the documentation of other packages.
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'scipy': ('https://docs.scipy.org/doc/scipy', None),
    'labc': ('https://labc.readthedocs.io/en/latest', None),
}

# numpydoc: a table of the methods at the top of each class, linking
# to them on the same page; the types in Parameters link to their
# documentation.
numpydoc_show_class_members = True
numpydoc_class_members_toctree = False
numpydoc_attributes_as_param_list = True
numpydoc_xref_param_type = True
# Map, the class of the private maps, is not in the documentation.
numpydoc_xref_ignore = {'optional', 'Map'}
numpydoc_xref_aliases = {
    'ChebyshevPolynomials': 'latspectral.polynomials.chebyshev.ChebyshevPolynomials',
    'ChebyshevPower': 'latspectral.polynomials.chebyshev.ChebyshevPower',
    'ChebyshevApprox': 'latspectral.polynomials.chebyshev.ChebyshevApprox',
}

# Every cross-reference must resolve: with -W a broken one fails the
# build.
nitpicky = True

# Members in the order of the source. No type hints in the
# signatures: the Parameters sections give the types.
autodoc_member_order = 'bysource'
autodoc_typehints = 'none'

# Example notebooks. examples/ is at the root of the repository,
# outside the source directory, so each build copies it here (the
# copy is not tracked). myst-nb runs the notebooks again: the pages
# show fresh outputs, and an error in a cell fails the build.
EXAMPLES = Path(__file__).resolve().parents[2] / 'examples'
EXAMPLES_COPY = Path(__file__).resolve().parent / 'examples'
shutil.rmtree(EXAMPLES_COPY, ignore_errors=True)
shutil.copytree(EXAMPLES, EXAMPLES_COPY, ignore=shutil.ignore_patterns('.ipynb_checkpoints'))
nb_execution_mode = 'force'
nb_execution_raise_on_error = True
nb_execution_timeout = 300
# $...$ and $$...$$ in the Markdown cells.
myst_enable_extensions = ['dollarmath']

html_theme = 'sphinx_rtd_theme'

# Justified text, as in labc's documentation.
html_static_path = ['_static']
html_css_files = ['custom.css']
