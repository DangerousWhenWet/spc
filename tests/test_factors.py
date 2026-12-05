'''Factor getters serve the packaged lookup table, and on-the-fly computation agrees with it.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import math
import sys
import warnings

import pandas as pd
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


@pytest.mark.filterwarnings('ignore::spc_core.factors.ComputationWarning')  # computing on the fly is intended here
@pytest.mark.parametrize('n', [2, 5, 10, 25])
@pytest.mark.parametrize('symbol', ['d2', 'd3', 'c4', 'A2', 'D4', 'E2'])
def test_on_the_fly_computation_matches_table(monkeypatch, symbol, n):
    pytest.importorskip('scipy')
    expected = factors.LOOKUP_TABLE.loc[(symbol, n), 'value']
    monkeypatch.setattr(factors, 'LOOKUP_TABLE', None)
    assert math.isclose(GETTERS[symbol](n), expected, rel_tol=1e-9)


@pytest.mark.parametrize('symbol', sorted(GETTERS))
def test_subgroup_size_below_two_is_nan(symbol):
    assert math.isnan(GETTERS[symbol](1))


def test_cached_zero_is_served_from_table(monkeypatch):
    def fail(n):
        raise AssertionError(f'c4({n}) recomputed although B3(2) = 0.0 is in the lookup table')
    monkeypatch.setattr(factors, 'get_c4', fail)
    assert factors.get_B3(2) == 0.0


def test_value_missing_from_table_warns():
    with pytest.warns(factors.ComputationWarning, match=r'c4\(n=250\)'):
        assert factors.get_c4(250) == pytest.approx(0.99899, abs=1e-5)


@pytest.mark.filterwarnings('ignore::spc_core.factors.ComputationWarning')  # computing on the fly is intended here
def test_lookup_does_not_alter_global_warning_filters():
    before = list(warnings.filters)
    factors.get_d2(5)
    factors.get_c4(250)
    assert warnings.filters == before


def test_generate_lookup_table_recomputes_instead_of_copying(monkeypatch, tmp_path):
    pytest.importorskip('scipy')
    reference = factors.LOOKUP_TABLE
    # workers forked from this process inherit the corrupted table unless generation really bypasses it
    monkeypatch.setattr(factors, 'LOOKUP_TABLE', reference.assign(value=-1.0))
    output = tmp_path / 'table.csv'
    factors.generate_lookup_table(n_lower=2, n_upper=3, path=output)

    generated = pd.read_csv(output).set_index(['symbol', 'n'])['value']
    assert len(generated) == 2 * len(GETTERS)
    for (symbol, n), value in generated.items():
        assert value == pytest.approx(reference.loc[(symbol, n), 'value'], rel=1e-9, abs=1e-12), f'{symbol}(n={n})'


def test_without_scipy_table_values_work_and_beyond_table_fails_helpfully(monkeypatch):
    for name in ['scipy'] + [name for name in sys.modules if name.startswith('scipy.')]:
        monkeypatch.setitem(sys.modules, name, None)  # a None entry makes `import <name>` raise ImportError
    assert factors.get_d3(200) == factors.LOOKUP_TABLE.loc[('d3', 200), 'value']
    with pytest.warns(factors.ComputationWarning):
        assert factors.get_c4(1000) == pytest.approx(0.99975, abs=1e-5)  # closed form, no scipy needed
    with pytest.raises(ImportError, match=r"spc-core\[scipy\]"), pytest.warns(factors.ComputationWarning):
        factors.get_D4(201)
