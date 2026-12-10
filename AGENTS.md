# Instructions for coding agents

LatSpectral reconstructs smeared spectral densities from Euclidean correlators.

## Where code goes

- `kernels/`: target functions K. `polynomials/`: bases and function approximation. Neither touches data.
- `reconstruction/<method>/`: everything specific to one method.
- New method: new folder in `reconstruction/`. New polynomial family: new module in `polynomials/`.
- A reconstruction method never imports from another method. Shared code moves up to `polynomials/` or `kernels/`.
- Public names of a method are exported by `reconstruction/<method>/__init__.py`, listed in `__all__`. `kernels/` and `polynomials/` export nothing: their names are imported from the modules.
- Documentation: API pages in `docs/source/api/`, theory in `docs/source/theory/<method>/`, notebooks in `examples/`.

## Data conventions (do not change silently)

- Arrays are `(T,)` or `(1+n, T)`: row 0 is the central value, rows 1.. are resamples.
- Energies and times are in lattice units.
- Correlators need not be normalised. With the shift t_s, `tshift` in the code (default 0), each row is divided by its own C(t_s): Cbar(t) = C(t + t_s)/C(t_s), so that <T_0> = 1.
- A given `cov` is that of Cbar, of shape `(T - tshift, T - tshift)`. Without it, the fit computes it from the resamples as labc does: deviations from row 0, times 1/n for bootstrap and (n - 1)/n for jackknife.
- The kernel is approximated as K(omega; t_s) = e^(omega t_s) K(omega), and the observable is C(t_s) <K>. `ChebyshevReconstruction.approx` and `ChebyshevReconstruction.observable` apply the two factors.
- t_0 = t_s/2 appears only in the theory page, which connects with the paper. Code, docstrings, tests and notebooks use t_s (`tshift`).
- `ChebyshevApprox.coeff` returns c_0 before the factor 1/2; `observable` applies it.
- Functions take NumPy arrays only. Resampled objects such as labc's `DataStats` are converted outside the package (see `_compat.py`).

## Code style

- Follow PEP 8 unless explicitly overridden below. `ruff check` must pass. Do not run `ruff format` or Black.
- Use 4 spaces per indentation level. Never use literal tab characters.
- Aim for 79 characters per line, allowing up to 99 when it improves readability.
- Use at most 72 characters per line in comments and docstrings.
- Keep short function definitions, calls, lists, and dictionaries on a single line.
- For longer calls, definitions, lists, dictionaries, and comprehensions, use Black/Ruff-style multiline formatting:
  - One argument or element per line.
  - In comprehensions, the expression and each `for` and `if` on their own line.
  - Closing brackets aligned with the beginning of the statement.
  - Trailing commas, except in comprehensions.
- Lay out formulas so that they read like the mathematics; the multiline rule does not apply to them.
- Use `snake_case` for variables, functions, and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Mathematical symbols keep their notation (`Tn`, `N`, `A`, `B`).
- Classes use the full family name (`Chebyshev`, not `Cheb`). Functions and files are named after what they do.
- Use type hints for all function and method parameters and return values. Annotate variables where their types are not obvious. Prefer modern typing syntax compatible with the project's Python version.

## Development best practices

- Match the surrounding code. Keep changes small and on topic; no unrelated reformatting or refactoring.
- Reuse existing functions and utilities rather than duplicating code.
- Build on existing functions in case there are dependencies.
- Add an abstraction only when two concrete cases exist.
- Runtime dependencies: numpy and scipy only. Ask before adding one.
- Avoid hardcoded paths, unexplained numerical constants, and unnecessary global variables.
- Preserve existing functionality and public interfaces unless changes are explicitly requested.
- Write comments that explain why, rather than what.
- Validate public inputs using appropriate exceptions (ValueError, TypeError, etc.). Reserve assert for internal invariants and tests. Never rely on assertions for checks required for numerical correctness. Avoid redundant runtime validation.
- Do not silently suppress exceptions, warnings, or numerical errors.

## Scientific computing

- Prioritize numerical correctness, stability, and reproducibility.
- Prefer NumPy vectorization where it improves performance without compromising readability.
- Use mathematical notation consistent with the theory and documentation.
- Make mathematical assumptions, normalization conventions, and array shapes explicit.
- Provide references for non-trivial algorithms and mathematical formulations.
- Draw random numbers from `np.random.default_rng(seed)` with an explicit seed. Never use the global NumPy random state.
- Validate numerical results against analytical expectations or reference calculations where possible.

## Tests

- `pip install -e ".[dev]"`, then `pytest`, `ruff check` and `mypy`.
- Add or update tests when introducing or modifying functionality.
- `tests/data/reference_v0.npz` holds reference results. Never regenerate it or loosen a tolerance to make a test pass.
- A new method needs a test against an exactly known spectral density.

## Documentation

- Use numpydoc-style docstrings on everything public, including the mathematical formula implemented. Add it only after all the changes have been validated and tested.
- Include `Parameters`, `Returns`, and other sections where applicable. Document array shapes, assumptions, and mathematical conventions.
- Never delete documentation unless the code it describes is removed.
- Formulas and conventions live in the docstrings; the theory page explains them.
- A change to the public interface updates its docstring and any notebook in `examples/` that uses it.
- Notebooks are committed with their outputs, from one run top to bottom in a fresh kernel. Their install cell runs only if `latspectral` is missing.
- `pip install -e ".[docs]"`, then `sphinx-build -W docs/source docs/build/html` must pass. It runs the notebooks again, and an error fails it.

## Commits and pull requests

- One purpose per commit, if possible. Do not mix file moves with content changes.
  If the change is small and not particularly significant (e.g. typos, comments, small improvements that do not change the code's behaviour), it can be included silently in a more substantial commit.
- Propose commit message and wait for confirmation before proceeding.
- State any change in numerical results explicitly.
