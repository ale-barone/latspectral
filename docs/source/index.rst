LatSpectral
===========

LatSpectral is a Python package for spectral function reconstruction
in lattice QCD. It addresses the evaluation of observables of the
form

.. math::

   O = \int_a^b d\omega\, \rho(\omega)\, K(\omega),

where :math:`K(\omega)` is a function we refer to as the kernel, and
:math:`\rho(\omega)` is the spectral function of a Euclidean
correlator,

.. math::

   C(t) = \int_a^b d\omega\, \rho(\omega)\, e^{-\omega t},

typically with :math:`a = 0` and :math:`b = \infty`. The correlator is
known only at a finite number of times and with statistical errors,
which do not determine :math:`\rho(\omega)` itself: the inverse
problem is ill posed. Observables with a smooth kernel, however, can
still be estimated. For example, the spectral function smeared around
an energy :math:`E` is the observable with a smoothed Dirac delta
:math:`K(\omega) = \delta_\sigma(\omega - E)` of finite width
:math:`\sigma`, such as a Gaussian.

The current implementation is the Chebyshev polynomial method. The
package is built to take other reconstruction methods in the future:
the kernels and the polynomial bases are shared, and each method lives
in its own subpackage of ``latspectral.reconstruction``.
The API reference documents each function; :doc:`the theory reference
<theory/chebyshev/index>` explains the method.



* :doc:`api/kernels`: smeared Heaviside steps, Dirac deltas and
  windows, the kernels :math:`K(\omega)`.
* :doc:`api/polynomials`: the Chebyshev polynomials on an interval and
  the approximation of a function by them.
* :doc:`api/reconstruction`: the methods, from the correlator to the
  observable; today the Chebyshev method.

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/polynomials
   api/kernels
   api/reconstruction

.. toctree::
   :maxdepth: 2
   :caption: THEORY reference

   theory/chebyshev/index

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/polynomials
   examples/reconstruction

Indices
=======

* :ref:`genindex`
* :ref:`modindex`
