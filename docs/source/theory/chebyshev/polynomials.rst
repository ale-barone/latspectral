.. _app:cheb:

Chebyshev Polynomials
=====================

In this appendix we review some properties of the standard Chebyshev polynomials and generalise them for generic shifted polynomials.
We refer to other sources for more details.

Standard Polynomials
--------------------

The standard Chebyshev polynomials of the first kind are defined as

.. math::

   T_{k}: [-1,1] \rightarrow[-1,1] \, , \quad
   T_{k}(x)=\cos\left(k\cos^{-1}(x)\right) \, ,  \quad k \in \mathbb{N} \, ,

from which it follows that

.. math::

   T_{k}(\cos(\theta)) = \cos (k\theta) \,, \quad \theta \in [0, \pi] \, .

They are orthogonal with respect to the scalar product

.. math::
   :label: eq:standard_cheb_orth

   \int_{-1}^{1} T_{r}(x)T_{s}(x)\Omega(x) \, \mathrm{d}x = \frac{\pi}{2}\delta_{rs} \, \left(1+ \delta_{r0}\right) \, ,

where :math:`\Omega(x)= 1/\sqrt{1-x^2}` is a weight function.

We list here some of the most useful properties that have been used explicitly in this thesis.

-  *Recurrence relation*. The polynomials satisfy the relation

   .. math::

      T_{k+1}(x) = 2x T_{k}(x)-T_{k-1}(x) \, ,

   with :math:`T_0(x)=1` and :math:`T_1(x)=x`.

-  *Zeros*. :math:`T_k(x)` has :math:`k` zeros in :math:`(-1,1)` given by

   .. math::

      x^{0}_{j} = \cos \left( \frac{2j+1}{2k}\pi \right) \, , \quad j=0,1,\dots, k-1 \, .

-  *Extrema*. :math:`T_k(x)` has :math:`k+1` extrema in :math:`[-1,1]` given by

   .. math::

      x'_{j} = \cos \left( \frac{j}{k}\pi \right) \, , \quad j=0,1,\dots, k \, .

   The values of the polynomials in the extrema are given by :math:`T_{k}(x'_{j})=(-1)^{j}`.

Polynomial representation
~~~~~~~~~~~~~~~~~~~~~~~~~

The expansion of the Chebyshev polynomials in :math:`x^{k}` is given by

.. math::

   T_n(x) = \sum_{k=0}^{\left[ n/2 \right]} d_k^{(n)} x^{n-2k} \, ,

with

.. math::

   \begin{cases}
   d_k^{(n)} &= (-1)^k 2^{n-2k-1} \frac{n}{n-k}  \binom{n-k}{k} \quad \text{if} \quad k\neq \frac{n}{2} \\
   d_k^{(n)} &= (-1)^k \quad  \text{if} \quad k = \frac{n}{2}
   \end{cases} \, .

Note that if :math:`n` is even the powers of :math:`x` are all even, and vice versa if :math:`n` is odd.
We can rewrite this expression setting :math:`k=(n-j)/2` and :math:`t^{(n)}_j = d^{(n)}_{(n-j)/2}` as

.. math::

   T_n(x) = \sum_{j=0}^{n} t^{(n)}_{j} x^{j} \, ,

with

.. math::
   :label: eq:tn_standard

   \begin{cases}
   t^{(n)}_0 = (-1)^{n/2} & \text{if } n \text{ even} \\
   t^{(n)}_k =  0 & \text{if } n-k \text{ odd}  \\
   t^{(n)}_k = (-1)^{(n-k)/2} \, 2^{k-1} \frac{n}{\frac{n+k}{2}} \binom{\frac{n+k}{2}}{\frac{n-k}{2}}  & \text{if } k \neq 0 \text{ and } n-k \text{ even}
   \end{cases} \, .

Power representation
~~~~~~~~~~~~~~~~~~~~

A useful property involves the power representation of the standard Chebyshev polynomial

.. math::

   p_n (x) \equiv x^{n} = 2^{1-n} \mathop{{\sum}'}_{\substack{k=0 \\n-k\, \text{even}}}^{n} \binom{n}{\frac{n-k}{2}} T_{k}(x)\, , \quad x\in[-1,1] \, ,

where the prime indicates that the first term is halved.

Chebyshev interpolation
~~~~~~~~~~~~~~~~~~~~~~~

The strength of the Chebyshev polynomials relies on the fact
that they provide a near-best approximation of the function :math:`f: [-1,1] \rightarrow\mathbb{R}`
to any given order :math:`N` in terms of the :math:`L_{\infty}`-norm. In other words, the :math:`minmax` error, i.e.
the maximum difference between the target function and the reconstructed one, is close to its minimum, within a factor that grows only like :math:`\log N`.
In particular, for the functions considered in this work,
it is guaranteed that the Chebyshev approximation converges when :math:`N\rightarrow\infty`.
The polynomial approximation reads

.. math::

   f(x) \simeq \frac{1}{2}c_{0} T_{0}(x) + \sum_{k=1}^{N} \, c_{k} T_{k}(x) \, , \quad c_{k} = \frac{2}{\pi}\int_{-1}^{1} \mathrm{d}x \, f(x) T_k(x)\Omega(x) \, ,

where we recall that :math:`T_0(x)=1` by definition. The coefficients are given by the projection of the target function :math:`f` on the basis
of Chebyshev polynomials.

Shifted Polynomials
-------------------

Let us now address the generalisation of the standard Chebyshev polynomials.
In the most general case, we want to consider a generic function :math:`f(x)` defined in an interval :math:`[a,b]`
and we want to approximate it with Chebyshev polynomials.
In order to achieve that we can define some shifted polynomials
:math:`\tilde{T}_{n}(x)` with :math:`x \in [a,b]` and look for an approximation of the function at order :math:`N`

.. math::

   f(x) = \frac{1}{2}\tilde{c_0} \tilde{T}_{0}(x) + \sum_{k=1}^{N} \, \tilde{c_k} \tilde{T}_{k}(x) \, .

The shifted Chebyshev polynomials are related to the standard ones by

.. math::

   \tilde{T}_{n}(x) = T_n (h(x)) \, ,

where :math:`h: [a,b] \rightarrow [-1,1]`, :math:`y=h(x)` is an invertible function that maps the new domain into the domain of the standard Chebyshev polynomials, with

.. math::

   h(a) = - 1 \, , \quad h(b) = + 1 \, .

We can then redefine the properties of the polynomials in a more general way. In particular, the orthogonality relation now reads

.. math::

   \int_{a}^{b} \mathrm{d}x \,  \tilde{T}_{r}(x) \tilde{T}_{s}(x) \Omega_h(x) =
   \int_{a}^{b} \mathrm{d}x \, T_{r}(h(x)) T_{s}(h(x)) \Omega_h(x) \, ,

where :math:`\Omega_h(x)` is the new weight for the shifted :math:`\tilde{T}_n(x)` which depends on the map :math:`h`. To show this
and determine the form of :math:`\Omega_h(x)`,
we can set :math:`x = h^{-1}(y)`, :math:`\mathrm{d}x = \frac{1}{h'(h^{-1}(y))} \mathrm{d}y` such that

.. math::

   \int_{h(a)}^{h(b)} \mathrm{d}y \,  T_{r}(y) T_{s}(y)   \frac{\Omega_h(h^{-1}(y))}{h'(h^{-1}(y))} \, .

From this equation, it is immediate to see that choosing

.. math::
   :label: eq:Omega_h_cheb

   \Omega_h(x) = \Omega(h(x)) |h'(x)|

we obtain

.. math::

   \int_{a}^{b} \mathrm{d}x \,  \tilde{T}_{r}(x) \tilde{T}_{s}(x) \Omega_h(x) = \int_{-1}^{1} \mathrm{d}y \,  T_{r}(y) T_{s}(y) \Omega(y) \, ,

which indeed recovers the original orthogonality relation in :eq:`eq:standard_cheb_orth`.
The coefficients are then given by

.. math::

   \tilde{c}_k &= \frac{2}{\pi}\int_{a}^{b} \mathrm{d}x \, f(x) \tilde{T}_{k}(x) \Omega_{h}(x)
   = \frac{2}{\pi} \int_{a}^{b} \mathrm{d}x \,f(x) T_{k}(h(x)) \Omega(h(x)) |h'(x)| \\
   &\stackrel{h(x)=y}{=} \frac{2}{\pi}\int_{-1}^{1} \mathrm{d}y \,f(h^{-1}(y)) T_{k}(y) \Omega(y) \stackrel{y=\cos \theta}{=}
   \frac{2}{\pi}\int_{0}^{\pi} \mathrm{d}\theta \, f(h^{-1}(\cos\theta)) (\cos k\theta)  \, .

The recursion relation
:math:`T_{n+1}(x) = 2xT_{n}(x)-T_{n-1}(x)` becomes

.. math::

   \tilde{T}_{n+1}(x) = T_{n+1}(h(x)) = 2h(x)T_{n}(h(x))-T_{n-1}(h(x)) = 2h(x) \tilde{T}_{n}(x)-\tilde{T}_{n-1}(x) \, .

Let us consider some of the possible maps in the following sections. We focus on maps of the form

.. math::

   h(x) = A(x)+B = Aa(x) + B \, ,

where :math:`A` and :math:`B` are constants that depend on the values :math:`a` and :math:`b` of the domain of the function :math:`f`.

Linear map
~~~~~~~~~~

The simplest map is given by the linear shift with

.. math::

   h: [a,b] \rightarrow [-1,1] \, , \qquad h(x) =Ax+B  \, , \qquad a(x)=x \, ,

where

.. math::

   A  = \frac{2}{b-a} \,, \qquad
   B  = -\frac{b+a}{b-a} \, .

If we set :math:`y=h(x)` we get

.. math::

   x = h^{-1}(y) = \frac{1}{A}y - \frac{B}{A} = \frac{b-a}{2}y + \frac{b+a}{2} \, ,

such that a generic function :math:`f` in :math:`[a,b]` can be approximated by

.. math::

   f(x) =\frac{1}{2}\tilde{c_0} \tilde{T}_{0}(x) + \sum_{k=1}^{N} \tilde{c_k} \tilde{T}_{k}(x) \, , \quad
   \tilde{c_k} = \frac{2}{\pi} \int_{0}^{\pi} \mathrm{d}\theta\, f\left(\frac{b-a}{2}\cos\theta + \frac{b+a}{2}\right) \cos (k\theta) \, .

Exponential map
~~~~~~~~~~~~~~~

Another way of shifting the polynomials can be achieved through

.. math::

   h: [a,b] \rightarrow [-1,1] \, , \qquad h(x) = A e^{-x} + B \, , \qquad a(x)=e^{-x} \, ,

where in this case the resulting polynomial is in terms of exponentials :math:`(e^{-x})^{k}`.
Setting again :math:`y = h(x)` and inverting we find

.. math::

   x=h^{-1}(y) = - \log \left( \frac{y-B}{A} \right) \, .

Requiring :math:`h(a)=- 1` and :math:`h(b)=+ 1` we can determine the coefficients as

.. math::
   :label: eq:A_B_cheb_expMap

   A = - \frac{2}{e^{-a}-e^{-b}} \, , \qquad
   B =  \frac{e^{-a}+e^{-b}}{e^{-a}-e^{-b}}\, .

A generic function :math:`f` in :math:`[a,b]` is then approximated by

.. math::

   f(x) = \frac{1}{2}\tilde{c_0} \tilde{T}_{0}(x) + \sum_{k=1}^{N} \tilde{c_k} \tilde{T}_{k}(x) \, , \quad \tilde{c_k} = \frac{2}{\pi} \int_{0}^{\pi} \mathrm{d}\theta\, f\left(-\ln\left( \frac{\cos\theta-B}{A} \right)\right) \cos (k\theta) \, .

Note that this case is interesting because it allows us to easily consider a function defined in an unbounded interval :math:`[a,\infty]` simply
by considering the limit :math:`b\rightarrow \infty`.

.. _app:cheb_sh_polynomial_representation:

Polynomial representation
~~~~~~~~~~~~~~~~~~~~~~~~~

For a generic shifted polynomial with map :math:`h(x)=A(x)+B` and :math:`A(x)=Aa(x)`, where :math:`a(x)=x` for a linear map and :math:`a(x)=e^{-x}` for an exponential map,
the polynomial representation reads

.. math::

   \tilde{T}_n(x) = \sum_{j=0}^{n} t^{(n)}_{j} h(x)^{j} = \sum_{j=0}^{n} t^{(n)}_{j} (A(x)+B)^{j} =
   \sum_{j=0}^{n} t^{(n)}_{j} \sum_{k=0}^{j} \binom{j}{k} A(x)^{k}B^{j-k}   \, .

We can expand this sum explicitly and re-sum it in order to isolate the coefficients of :math:`A(x)^j`

.. math::

   \tilde{T}_n(x) &= \sum_{j=0}^{n} t^{(n)}_{j} \sum_{k=0}^{j} \binom{j}{k} A(x)^{k}B^{j-k} \\
   &= A(x)^{n} \left[ \binom{n}{n} t^{(n)}_n \right] + A(x)^{n-1} \left[ \binom{n-1}{n-1} t^{(n)}_{n-1} + \binom{n}{n-1} t^{(n)}_n B^{1}  \right] \\
   &+ A(x)^{n-2} \left[ \binom{n-2}{n-2} t^{(n)}_{n-2} + \binom{n-1}{n-2} t^{(n)}_{n-1} B^{1} + \binom{n}{n-2} t^{(n)}_{n} B^{2}  \right] +\cdots \\
   &+ A(x) \left[ \binom{1}{1} t^{(n)}_{1} + \binom{2}{1} t^{(n)}_{2} B + \cdots + \binom{n}{1} t^{(n)}_{n} B^{n-1}  \right] \\
   &+      \left[ \binom{0}{0} t^{(n)}_{0} + \binom{1}{0} t^{(n)}_{1} B + \cdots + \binom{n}{0} t^{(n)}_{n} B^{n}  \right] \, ,

and we get

.. math::

   \tilde{T}_n(x) = \sum_{k=0}^{n}A(x)^{k} \sum_{j=k}^{n} \binom{j}{k} t^{(n)}_{j} B^{j-k} \, .

Recalling that :math:`A(x)=Aa(x)` with :math:`A=const` and redefining the coefficients we finally get

.. math::
   :label: eq:Ttilde_ttilde

   \tilde{T}_n(x) = \sum_{k=0}^{n} \tilde{t}^{(n)}_k a(x)^{k} \, , \qquad
   \tilde{t}^{(n)}_k = A^{k}\sum_{j=k}^{n} \binom{j}{k} t^{(n)}_{j} B^{j-k} \, .

We can also write this expression through the help of a matrix as

.. math::
   :label: eq:matrix_tn

   \begin{pmatrix}
   \tilde{T}_0(x) \\ \tilde{T}_1(x) \\ \vdots \\ \vdots \\ \tilde{T}_n(x)
   \end{pmatrix} =
   \begin{pmatrix}
   \tilde{t}_0^{(0)} & 0 & \cdots & \cdots & 0 \\
   \tilde{t}_0^{(1)} & \tilde{t}_1^{(1)} & 0 & \cdots &0 & \\
   \vdots & \vdots & \ddots & \ddots & \vdots  \\
   \vdots & \vdots &  & \ddots & 0 \\
   \tilde{t}_0^{(n)} & \tilde{t}_1^{(n)} & \cdots & \cdots & \tilde{t}_n^{(n)}
   \end{pmatrix}
   \begin{pmatrix}
   1 \\ a(x)^{1} \\ \vdots \\ \vdots \\ a(x)^{n}
   \end{pmatrix} \, ,

where the matrix can be written in a compact notation as :math:`\tilde{\boldsymbol{t}}` with :math:`(\tilde{\boldsymbol{t}})_{ij} = \tilde{t}^{(i)}_j`.

.. _app:cheb_sh_power_representation:

Power representation
~~~~~~~~~~~~~~~~~~~~

We also generalise the power representation as

.. math::

   \tilde{p}_n(x) \equiv h(x)^{n} = 2^{1-n}\mathop{{\sum}'}_{\substack{j=0 \\n-j\, \text{even}}}^{n} \binom{n}{\frac{n-j}{2}} \tilde{T}_{j}(x)  \,  , \quad x\in[a,b] \, ,

which implies that :math:`(A(x)+B)^n= \tilde{p}_n(x)`. Using

.. math::

   \tilde{p}_n(x) = (A(x)+B)^n = \sum_{k=0}^n \binom{n}{k} A(x)^{k}B^{n-k}

we can work out iteratively the general expression for :math:`A(x)` as

.. math::

   A(x)^{n} = \tilde{p}_n(x) - \sum_{k=0}^{n-1} \binom{n}{k}A(x)^{k}B^{n-k} \, , \quad a(x)^n = \frac{A(x)^n}{A^n} \, .

We can now rewrite :math:`a(x)^n` in a more compact form as

.. math::

   a(x)^n = \sum_{j=0}^{n} \tilde{a}_j^{(n)} \tilde{T}_{j}(x) \, .

The set of coefficients :math:`\tilde{a}^{(n)}_j` can be easily found numerically.
In a more compact way, the above equation can be expressed in matrix form as

.. math::
   :label: eq:linear_system_Tn

   \begin{pmatrix}
   1 \\ a(x)^{1} \\ \vdots \\ \vdots \\ a(x)^{n}
   \end{pmatrix} =
   \begin{pmatrix}
   \tilde{a}_0^{(0)} & 0 & \cdots & \cdots & 0 \\
   \tilde{a}_0^{(1)} & \tilde{a}_1^{(1)} & 0 & \cdots &0 & \\
   \vdots & \vdots & \ddots & \ddots & \vdots  \\
   \vdots & \vdots &  & \ddots & 0 \\
   \tilde{a}_0^{(n)} & \tilde{a}_1^{(n)} & \cdots & \cdots & \tilde{a}_n^{(n)}
   \end{pmatrix}
   \begin{pmatrix}
   \tilde{T}_0(x) \\ \tilde{T}_1(x) \\ \vdots \\ \vdots \\ \tilde{T}_n(x)
   \end{pmatrix} \, ,

where the above matrix can again be written in a compact notation as :math:`\tilde{\boldsymbol{a}}` with :math:`(\tilde{\boldsymbol{a}})_{ij} = \tilde{a}^{(i)}_j`.
It is immediate to see that the matrix :math:`\tilde{\boldsymbol{a}}` and :math:`\tilde{\boldsymbol{t}}` in :eq:`eq:matrix_tn` are related by

.. math::
   :label: eq:tn_an_cheb_app

   \tilde{\boldsymbol{a}} = \tilde{\boldsymbol{t}}^{-1} \, , \quad \tilde{\boldsymbol{a}}^{-1}=\tilde{\boldsymbol{t}} \, .
