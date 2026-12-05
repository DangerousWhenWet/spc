'''Factor getters serve the packaged lookup table, and on-the-fly computation agrees with it.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import math

import pytest

from spc_core import factors


GETTERS = {
    'A': factors.get_A, 'A2': factors.get_A2, 'A3': factors.get_A3,
    'B3': factors.get_B3, 'B4': factors.get_B4, 'B5': factors.get_B5, 'B6': factors.get_B6,
    'D1': factors.get_D1, 'D2': factors.get_D2, 'D3': factors.get_D3, 'D4': factors.get_D4,
    'E2': factors.get_E2, 'E3': factors.get_E3,
    'd2': factors.get_d2, 'd3': factors.get_d3, 'c4': factors.get_c4,
}


def test_lookup_table_is_packaged():
    assert factors.LOOKUP_TABLE is not None
    symbols = set(factors.LOOKUP_TABLE.index.get_level_values('symbol'))
    assert symbols == set(GETTERS)
    ns = factors.LOOKUP_TABLE.index.get_level_values('n')
    assert (ns.min(), ns.max()) == (2, 200)


def test_getters_return_table_values():
    for (symbol, n), value in factors.LOOKUP_TABLE['value'].items():
        assert GETTERS[symbol](n) == value, f'{symbol}(n={n})'


@pytest.mark.parametrize('n', [2, 5, 10, 25])
@pytest.mark.parametrize('symbol', ['d2', 'd3', 'c4', 'A2', 'D4', 'E2'])
def test_on_the_fly_computation_matches_table(monkeypatch, symbol, n):
    expected = factors.LOOKUP_TABLE.loc[(symbol, n), 'value']
    monkeypatch.setattr(factors, 'LOOKUP_TABLE', None)
    assert math.isclose(GETTERS[symbol](n), expected, rel_tol=1e-9)


@pytest.mark.parametrize('symbol', sorted(GETTERS))
def test_subgroup_size_below_two_is_nan(symbol):
    assert math.isnan(GETTERS[symbol](1))
