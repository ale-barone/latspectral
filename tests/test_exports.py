import importlib
import inspect

import latspectral.reconstruction.chebyshev as package

# latspectral.reconstruction.chebyshev exports the public functions and
# classes of its modules, so that a new one cannot be forgotten in its
# __init__.py.
MODULES = ["_method", "fit", "linsys", "observables"]
# Helpers of the fit, not needed to use it: they stay in their module.
NOT_EXPORTED = {"seed_from_string", "erf_wrapper", "erf_wrapper_derivative"}


def public_names(module):
    """Functions and classes defined in module, not starting with _."""
    return {
        name
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__ == module.__name__
    }


def test_all():
    expected = set()
    for module_name in MODULES:
        module = importlib.import_module(f"{package.__name__}.{module_name}")
        for name in public_names(module) - NOT_EXPORTED:
            # The same object under both paths.
            assert getattr(package, name) is getattr(module, name)
            expected.add(name)
    assert sorted(package.__all__) == sorted(expected)
