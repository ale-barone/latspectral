# LatSpectral

[![Documentation](https://readthedocs.org/projects/latspectral/badge/?version=latest)](https://latspectral.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

LatSpectral is a Python package for spectral function reconstruction in
lattice QCD. It addresses the evaluation of observables of the form

$$
O = \int_a^b d\omega\, \rho(\omega)\, K(\omega),
$$

where $K(\omega)$ is a function we refer to as the kernel, and
$\rho(\omega)$ is the spectral function of a Euclidean correlator,

$$
C(t) = \int_a^b d\omega\, \rho(\omega)\, e^{-\omega t},
$$

typically with $a = 0$ and $b = \infty$. The correlator is known only at
a finite number of times and with statistical errors, which do not
determine $\rho(\omega)$ itself: the inverse problem is ill posed.
Observables with a smooth kernel, however, can still be estimated. For
example, the spectral function smeared around an energy $E$ is the
observable with a smoothed Dirac delta $K(\omega) = \delta_\sigma(\omega - E)$
of finite width $\sigma$, such as a Gaussian.

The current version focuses on the *Chebyshev-polynomial method*. The
package is built to expand with other reconstruction methods in the future: the
kernels and the polynomial bases are shared, and each method lives in
its own subpackage of `latspectral.reconstruction`.

## Features

Errors are propagated by resampling (bootstrap or jackknife), sample by sample.

- **Plain NumPy arrays**: the central value in row 0, the resamples in
  rows 1, ..., n.
- **Chebyshev polynomials**: shifted polynomials on any interval, and the
  approximation of a function by them.
- **Kernels**: smeared Heaviside steps, Dirac deltas and windows.
- **Chebyshev-polynomial method**: the Chebyshev matrix elements of a
  correlator, by a linear solve or by a fit with the bound
  $|\langle \tilde{T}_k \rangle| \le 1$, and the observables built from them.

## Installation

```bash
pip install git+https://github.com/ale-barone/latspectral
```

LatSpectral needs Python 3.11 or later, NumPy and SciPy.

### Development mode

Development mode is encouraged: clone the repository, install it in
editable mode with the tools for the tests and checks, and run them:

```bash
git clone https://github.com/ale-barone/latspectral.git
cd latspectral
pip install -e ".[dev]"
pytest
ruff check
mypy
```

A few tests compare with [labc](https://github.com/ale-barone/labc) and are
skipped when it is not installed. To build the documentation, which
runs the notebooks:

```bash
pip install -e ".[docs]"
sphinx-build -W docs/source docs/build/html
```

## Documentation

[latspectral.readthedocs.io](https://latspectral.readthedocs.io): the
API reference, the theory of the Chebyshev method, and the notebooks.

## Notebooks

| Notebook | Content | |
|---|---|---|
| Chebyshev polynomials | The shifted Chebyshev polynomials, their power representation and the approximation of a function | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ale-barone/latspectral/blob/master/examples/polynomials.ipynb) |
| Reconstruction from a correlator | The Chebyshev matrix elements of synthetic data, an observable with a smeared Heaviside kernel, and the smeared spectral function | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ale-barone/latspectral/blob/master/examples/reconstruction.ipynb) |

The notebooks are in [`examples/`](examples/), and the documentation
shows them with their outputs.

## Citation

If you use `latspectral`, and specifically the *Chebyshev reconstruction* method, please cite:

```bibtex
@article{Barata:1990rn,
    author = "Barata, J. C. A. and Fredenhagen, K.",
    title = "{Particle scattering in Euclidean lattice field theories}",
    doi = "10.1007/BF02102039",
    journal = "Commun. Math. Phys.",
    volume = "138",
    pages = "507--520",
    year = "1991"
}
```
```bibtex
@article{Bailas:2020qmv,
    author = "Bailas, Gabriela and Hashimoto, Shoji and Ishikawa, Tsutomu",
    title = "{Reconstruction of smeared spectral function from Euclidean correlation functions}",
    eprint = "2001.11779",
    archivePrefix = "arXiv",
    primaryClass = "hep-lat",
    reportNumber = "KEK-CP-374",
    doi = "10.1093/ptep/ptaa044",
    journal = "PTEP",
    volume = "2020",
    number = "4",
    pages = "043B07",
    year = "2020"
}
```
```bibtex
@article{Barone:2023tbl,
    author = {Barone, Alessandro and Hashimoto, Shoji and J{\"u}ttner, Andreas and Kaneko, Takashi and Kellermann, Ryan},
    title = "{Approaches to inclusive semileptonic B$_{(s)}$-meson decays from Lattice QCD}",
    eprint = "2305.14092",
    archivePrefix = "arXiv",
    primaryClass = "hep-lat",
    reportNumber = "KEK-CP-0394, CERN-TH-2023-087",
    doi = "10.1007/JHEP07(2023)145",
    journal = "JHEP",
    volume = "07",
    pages = "145",
    year = "2023"
}
```

## License

MIT, see [LICENSE](LICENSE).
