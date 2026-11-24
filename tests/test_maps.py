import pytest

from latspectral.polynomials import _maps


def test_unknown_map():
    with pytest.raises(ValueError, match="Map 'log' not available"):
        _maps.get_map("log")
