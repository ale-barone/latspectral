# Sphinx configuration of the LatSpectral documentation, adapted from
# labc's. Build it with
#   pip install -e ".[docs]"
#   sphinx-build -W docs/source docs/build/html
# The package is imported as installed, so there is no sys.path line.
# Options: https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib import metadata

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

html_theme = 'sphinx_rtd_theme'

# Justified text, as in labc's documentation.
html_static_path = ['_static']
html_css_files = ['custom.css']
