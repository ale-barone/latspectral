Reconstruction
==============

The Chebyshev-polynomial approach addresses the evaluation of
observables of the form

.. math::

   O = \int_{\omega_0}^\infty d\omega\, \rho(\omega)\, K(\omega),

where :math:`K(\omega)` is the kernel, and :math:`\rho(\omega)` is the
spectral function of a Euclidean correlator,

.. math::

   C(t) = \int_{\omega_0}^\infty d\omega\, \rho(\omega)\, e^{-\omega t}.

As there are no states below the lowest energy
:math:`\omega_\mathrm{min}`, :math:`\omega_0` can be chosen freely in
:math:`0 \leq \omega_0 \leq \omega_\mathrm{min}`. The correlator is
known only at a finite number of times and with statistical errors:
the approach is a regulator that balances the systematic error from
the truncation of the kernel approximation and the statistical noise.

Chebyshev polynomials :math:`T_k(x)`, defined on
:math:`-1 \leq x \leq 1`, provide a near-optimal approximation of
functions under the :math:`L_\infty`-norm. For the case at hand we use
the shifted Chebyshev polynomials :math:`\tilde{T}_k(\omega)` of
:doc:`polynomials`, which represent a family of polynomials in
:math:`e^{-\omega}` defined on an arbitrary interval, with
:math:`\omega` in lattice units. The kernel is expanded up to order
:math:`N` as

.. math::

   K(\omega) = \frac{1}{2} \tilde{c}_0 \tilde{T}_0(\omega)
   + \sum_{k=1}^N \tilde{c}_k \tilde{T}_k(\omega),

where

.. math::

   \tilde{T}_k(\omega) = T_k(h(\omega))
   = \sum_{j=0}^k \tilde{t}_j^{(k)} e^{-j\omega},

and :math:`h(\omega) = A e^{-\omega} + B` is a map
:math:`h: [\omega_0, \infty] \to [-1, 1]`, with :math:`A` and
:math:`B` given in :eq:`eq:A_B_cheb_expMap` and the coefficients
:math:`\tilde{t}_j^{(k)}` in :eq:`eq:Ttilde_ttilde`. Thanks to the
orthogonality of the polynomials, the coefficients of the
approximation are computed by projecting the kernel on the
Chebyshev-polynomial basis,

.. math::

   \tilde{c}_k = \frac{2}{\pi} \int_{\omega_0}^\infty d\omega\,
   K(\omega)\, \tilde{T}_k(\omega)\, \Omega_h(\omega),

with the weight function :math:`\Omega_h` of :eq:`eq:Omega_h_cheb`.

Chebyshev matrix elements
-------------------------

For a correlator between the states :math:`|\phi_\mu\rangle` and
:math:`|\phi_\nu\rangle`,
:math:`C_{\mu\nu}(t) = \langle \phi_\mu | e^{-\hat{H} t} | \phi_\nu
\rangle`, the spectral function is
:math:`\rho_{\mu\nu}(\omega) = \langle \phi_\mu | \delta(\hat{H} -
\omega) | \phi_\nu \rangle`. With the states shifted in time,
:math:`|\psi_\nu\rangle = e^{-\hat{H} t_0} |\phi_\nu\rangle`, the
correlator is shifted in total by :math:`t_s \equiv 2t_0`. The
observable is the expectation value of the kernel operator
:math:`K(\hat{H}; t_s)`, where
:math:`K(\omega; t_s) = e^{\omega t_s} K(\omega)` compensates the
shift and is expanded as above:

.. math::

   \langle \psi_\mu | K(\hat{H}; t_s) | \psi_\nu \rangle
   = \frac{1}{2} \tilde{c}_0
   \langle \psi_\mu | \tilde{T}_0(\hat{H}) | \psi_\nu \rangle
   + \sum_{k=1}^N \tilde{c}_k
   \langle \psi_\mu | \tilde{T}_k(\hat{H}) | \psi_\nu \rangle.

In order to exploit the bound :math:`|\tilde{T}_k(\omega)| \leq 1`,
the terms are divided by the normalising factor
:math:`\langle \psi_\mu | \psi_\nu \rangle = C_{\mu\nu}(t_s)`. We
define

.. math::

   \langle K \rangle_{\mu\nu} \equiv
   \frac{\langle \psi_\mu | K(\hat{H}; t_s) | \psi_\nu \rangle}
   {\langle \psi_\mu | \psi_\nu \rangle}, \qquad
   \langle \tilde{T}_k \rangle_{\mu\nu} \equiv
   \frac{\langle \psi_\mu | \tilde{T}_k(\hat{H}) | \psi_\nu \rangle}
   {\langle \psi_\mu | \psi_\nu \rangle},

with :math:`\langle \tilde{T}_k \rangle_{\mu\nu}` the Chebyshev
matrix elements, for which
:math:`|\langle \tilde{T}_k \rangle_{\mu\nu}| \leq 1` when
:math:`\rho_{\mu\nu}` is non-negative, such that

.. math::

   \langle K \rangle_{\mu\nu} = \frac{1}{2} \tilde{c}_0
   \langle \tilde{T}_0 \rangle_{\mu\nu}
   + \sum_{k=1}^N \tilde{c}_k \langle \tilde{T}_k \rangle_{\mu\nu}.

The Chebyshev matrix elements are constructed from the lattice data
using the correlator shifted by :math:`t_s` and normalised in the
same way,

.. math::

   \bar{C}_{\mu\nu}(t) \equiv
   \frac{\langle \psi_\mu | e^{-\hat{H} t} | \psi_\nu \rangle}
   {\langle \psi_\mu | \psi_\nu \rangle}
   = \frac{C_{\mu\nu}(t + t_s)}{C_{\mu\nu}(t_s)}.

Recalling that a function of an operator can be written in terms of
its eigenvalues,
:math:`f(\hat{H}) = \sum_X f(E_X) |X\rangle\langle X|`, we get

.. math::

   \langle \tilde{T}_k \rangle_{\mu\nu}
   = \sum_X \tilde{T}_k(E_X)
   \frac{\langle \psi_\mu | X \rangle \langle X | \psi_\nu \rangle}
   {\langle \psi_\mu | \psi_\nu \rangle}
   = \sum_{j=0}^k \tilde{t}_j^{(k)} \bar{C}_{\mu\nu}(j).

Overall, since :math:`\langle \tilde{T}_0 \rangle_{\mu\nu} = 1`, the
full Chebyshev expansion of the kernel reads

.. math::

   \langle K \rangle_{\mu\nu} = \sum_{k=0}^N \bar{c}_k\,
   \bar{C}_{\mu\nu}(k), \qquad
   \bar{c}_k \equiv \sum_{j=k}^N \tilde{c}_j\, \tilde{t}_k^{(j)}
   \left(1 - \frac{1}{2}\delta_{0j}\right),

which relates the approximation of the kernel operator directly to the
lattice data :math:`\bar{C}_{\mu\nu}`.

Bound and fit
-------------

While :math:`\tilde{c}_k` and :math:`\bar{c}_k` are known
analytically, :math:`\bar{C}_{\mu\nu}(k)` is computed on the lattice
with Monte Carlo methods. The resulting statistical error can lead to
violations of the bound :math:`|\langle \tilde{T}_k \rangle_{\mu\nu}|
\leq 1` when solving the linear system, as in
:eq:`eq:linear_system_Tn`,

.. math::

   \bar{C}_{\mu\nu}(t) = \sum_{j=0}^t \tilde{a}_j^{(t)}
   \langle \tilde{T}_j \rangle_{\mu\nu}.

This can be avoided in a Bayesian analysis of the correlator data,
imposing the bound in terms of priors. Internal parameters with a
Gaussian prior, :math:`\langle \tilde{\tau}_k \rangle_{\mu\nu} \sim
\mathcal{N}(0, 1)`, are converted to a flat prior on :math:`[-1, 1]`
by the map :math:`f(x) = \mathrm{erf}(x/\sqrt{2})`, such that
:math:`\langle \tilde{T}_k \rangle_{\mu\nu} = f(\langle \tilde{\tau}_k
\rangle_{\mu\nu})`. Each bootstrap sample is fitted with its own prior
centres, sampled from :math:`\mathcal{N}(0, 1)`: where the data
contain little information, the fit gives back the prior.

The parameters :math:`\omega_0` and :math:`N`
---------------------------------------------

* Starting the approximation as close as possible to
  :math:`\omega_\mathrm{min}` gives the best approximation of the
  kernel, as the nodes of the interpolation are denser where the
  spectral function has support. A value slightly below, e.g.
  :math:`\omega_0 = 0.9\, \omega_\mathrm{min}`, safeguards against
  statistical fluctuations in :math:`\omega_\mathrm{min}`.
* The order :math:`N` is limited by the number of times at which the
  correlator is known. Higher-order matrix elements are less
  determined by the data, and follow the flat prior on
  :math:`[-1, 1]`.
