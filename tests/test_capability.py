'''
Capability indices: Cp and Cpk against R's qcc `process.capability` (fixtures/qcc_reference.json), Pp and Ppk against
the standard deviation of the observations, one-sided specs, the baseline-signal count and input checks.
'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json
import pathlib as pl

import numpy as np
import pytest

from spc_core import factors
from spc_core.capability import capability, capability_indices, overall_from_summaries
from spc_core.charts import p_chart, xbar_r, xbar_r_from_values, xbar_s, xmr

QCC = json.loads((pl.Path(__file__).parent / 'fixtures' / 'qcc_reference.json').read_text())
RINGS = np.array(QCC['xbar_fixed_uwave']['values'], dtype=float)  # 25 subgroups of 5
INDIVIDUALS = np.array(QCC['individuals'], dtype=float)


@pytest.fixture
def qcc_constants(monkeypatch):
    '''qcc's own d2 (tabled to 3 decimals), so that sigma-hat agrees with qcc to floating-point precision.'''
    monkeypatch.setattr(factors, 'get_d2', lambda n: QCC['d2'][n - 1])
    monkeypatch.setattr(factors, 'get_d3', lambda n: QCC['d3'][n - 1])


def _rings_xbar_r():
    return xbar_r(RINGS.mean(axis=1), np.ptp(RINGS, axis=1), [5] * 25, sigma_method='uwave')


def _rings_xbar_s():
    return xbar_s(RINGS.mean(axis=1), RINGS.std(axis=1, ddof=1), [5] * 25, sigma_method='uwave')


def _assert_within(result, reference):
    assert result.center == pytest.approx(reference['center'], rel=1e-12)
    assert result.sigma_within == pytest.approx(reference['std_dev'], rel=1e-12)
    for name in ('cp', 'cpl', 'cpu'):
        expected = reference[name]
        actual = getattr(result, name)
        assert (actual is None) if expected is None else actual == pytest.approx(expected, rel=1e-12), name


@pytest.mark.usefixtures('qcc_constants')
@pytest.mark.parametrize('case, chart', [
    ('capability_xbar_r', _rings_xbar_r), ('capability_xbar_r_usl', _rings_xbar_r),
    ('capability_xbar_s', _rings_xbar_s),
    ('capability_xmr', lambda: xmr(INDIVIDUALS)), ('capability_xmr_lsl', lambda: xmr(INDIVIDUALS)),
])
def test_within_indices_match_qcc(case, chart):
    reference = QCC[case]
    result = capability(chart(), reference['lsl'], reference['usl'])
    _assert_within(result, reference)
    # qcc gives no Cp_k for a one-sided spec; here Cpk is the one-sided index
    sides = [side for side in (reference['cpl'], reference['cpu']) if side is not None]
    assert result.cpk == pytest.approx(min(sides), rel=1e-12)


def test_one_sided_spec_gives_only_the_one_sided_indices():
    result = capability(xmr(INDIVIDUALS), usl=74.04)
    assert result.cp is None and result.cpl is None and result.pp is None and result.ppl is None
    assert result.cpk == result.cpu and result.ppk == result.ppu
    assert result.lsl is None and result.usl == 74.04


def test_overall_indices_of_xmr_use_the_standard_deviation_of_the_values():
    result = capability(xmr(INDIVIDUALS), 73.97, 74.04)
    mean, std = INDIVIDUALS.mean(), INDIVIDUALS.std(ddof=1)
    assert result.mean_overall == pytest.approx(mean) and result.sigma_overall == pytest.approx(std)
    assert result.pp == pytest.approx((74.04 - 73.97) / (6 * std))
    assert result.ppk == pytest.approx(min(mean - 73.97, 74.04 - mean) / (3 * std))


def test_overall_of_xbar_s_from_the_summaries_equals_the_raw_observations():
    result = capability(_rings_xbar_s(), 73.95, 74.05)
    assert result.mean_overall == pytest.approx(RINGS.mean(), rel=1e-12)
    assert result.sigma_overall == pytest.approx(RINGS.std(ddof=1), rel=1e-12)


def test_overall_of_xbar_s_with_unequal_sizes_and_single_observations():
    groups = [[1.0, 2.0, 4.0], [3.0], [2.5, 3.5], [5.0, 1.0, 2.0, 2.0]]
    flat = np.concatenate(groups)
    chart = xbar_s([np.mean(g) for g in groups], [np.std(g, ddof=1) if len(g) > 1 else np.nan for g in groups],
                   [len(g) for g in groups])
    result = capability(chart, 0.0, 6.0)
    assert result.mean_overall == pytest.approx(flat.mean()) and result.sigma_overall == pytest.approx(flat.std(ddof=1))


def test_xbar_r_needs_the_observations_for_the_overall_indices():
    assert capability(_rings_xbar_r(), 73.95, 74.05).ppk is None
    labels = np.repeat(np.arange(25), 5)
    result = capability(xbar_r_from_values(RINGS.ravel(), labels), 73.95, 74.05, values=RINGS.ravel())
    assert result.sigma_overall == pytest.approx(RINGS.std(ddof=1))


def test_capability_uses_the_known_values_of_the_chart():
    result = capability(xmr(INDIVIDUALS, center=74.0, sigma=0.01), 73.97, 74.04)
    assert result.center == 74.0 and result.sigma_within == pytest.approx(0.01)
    assert result.cpk == pytest.approx(1.0)


def test_baseline_signals_counts_the_baseline_points_with_a_signal():
    values = np.r_[np.tile([10.0, 10.2, 9.8, 10.1, 9.9], 4), 20.0, np.full(5, 10.0)]
    assert capability(xmr(values), 5, 15).baseline_signals > 0
    # the outlier is outside a baseline of the first 20 points
    assert capability(xmr(values, slice(0, 20)), 5, 15).baseline_signals == 0
    assert capability(xmr(INDIVIDUALS), 73.9, 74.1).baseline_signals == 0


def test_missing_spec_limits_may_be_nan():
    assert capability(xmr(INDIVIDUALS), float('nan'), 74.04).lsl is None


@pytest.mark.parametrize('lsl, usl', [(None, None), (float('nan'), None), (74.0, 74.0), (74.1, 74.0),
                                      (float('inf'), None), ('74', None), (True, None)])
def test_invalid_spec_limits_raise(lsl, usl):
    with pytest.raises(ValueError):
        capability(xmr(INDIVIDUALS), lsl, usl)


def test_attribute_charts_are_not_supported():
    with pytest.raises(TypeError):
        capability(p_chart([3, 4, 5], [50, 50, 50]), 0.0, 0.1)


def test_capability_indices_formulas():
    assert capability_indices(10.0, 1.0, 7.0, 16.0) == (1.5, 1.0, 2.0, 1.0)
    assert capability_indices(10.0, 1.0, lsl=4.0) == (None, 2.0, None, 2.0)
    with pytest.raises(ValueError):
        capability_indices(10.0, 0.0, 7.0, 13.0)


def test_overall_from_summaries_equals_the_raw_observations():
    mean, std = overall_from_summaries(RINGS.mean(axis=1), RINGS.std(axis=1, ddof=1), [5] * 25)
    assert mean == pytest.approx(RINGS.mean(), rel=1e-12) and std == pytest.approx(RINGS.std(ddof=1), rel=1e-12)
    assert overall_from_summaries([1.0, 2.0], [float('nan'), 0.5], [3, 2]) == (None, None)
    assert overall_from_summaries([1.0], [float('nan')], [1]) == (None, None)
