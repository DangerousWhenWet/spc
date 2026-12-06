'''
X-bar/S chart: R's qcc package (reference results in fixtures/qcc_reference.json, made by qcc_reference.R), textbook
formulas, equivalence with the legacy XSTraces (equal subgroup sizes), and the raw-data helper.
'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json
import math
import pathlib as pl
import warnings

import numpy as np
import pandas as pd
import pytest

import _snapshot as snap
from spc_core import factors
from spc_core.charts import subgroup_summary, xbar_s, xbar_s_from_values

QCC = json.loads((pl.Path(__file__).parent / 'fixtures' / 'qcc_reference.json').read_text())
LEGACY = json.loads(snap.FIXTURE_PATH.read_text())
# qcc computes c4 from the gamma function; the shipped factor table agrees to about 1e-15
REL = 1e-12


def _per_subgroup(limits, count):
    '''qcc returns a single limit when every subgroup has the same size; repeat it for each subgroup.'''
    return limits * count if len(limits) == 1 else limits


def _subgroups(case):
    '''Per-subgroup (means, standard deviations, sizes) from the raw qcc case data (missing observations are null).'''
    groups = [[v for v in row if v is not None] for row in QCC[case]['values']]
    return [np.mean(g) for g in groups], [np.std(g, ddof=1) for g in groups], [len(g) for g in groups]


# ---------------------------------------------------------------------------------------------------------------------
# Against qcc
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('case, method', [
    ('xbar_fixed_uwave_sd', 'uwave'), ('xbar_fixed_mvlue_sd', 'mvlue'), ('xbar_fixed_rmsdf', 'rmsdf'),
    ('xbar_variable_uwave_sd', 'uwave'), ('xbar_variable_mvlue_sd', 'mvlue'), ('xbar_variable_rmsdf', 'rmsdf'),
])
def test_xbar_panel_matches_qcc(case, method):
    reference = QCC[case]
    result = xbar_s(*_subgroups(case), sigma_method=method)
    assert result.sizes.tolist() == reference['sizes']
    assert result.xbar.values.tolist() == pytest.approx(reference['statistics'], rel=REL)
    assert result.xbar.center_line == pytest.approx(reference['center'], rel=REL)
    sigma_hat = (result.xbar.sigma * np.sqrt(result.sizes)).iloc[0]
    assert sigma_hat == pytest.approx(reference['std_dev'], rel=REL)
    count = len(reference['sizes'])
    assert result.xbar.ucl.tolist() == pytest.approx(_per_subgroup(reference['ucl'], count), rel=REL)
    assert result.xbar.lcl.tolist() == pytest.approx(_per_subgroup(reference['lcl'], count), rel=REL)


def test_s_panel_matches_qcc_for_equal_sizes():
    reference = QCC['s_fixed_uwave_sd']
    result = xbar_s(*_subgroups('xbar_fixed_uwave_sd'), sigma_method='uwave')
    count = len(result.sizes)
    assert result.s.values.tolist() == pytest.approx(reference['statistics'], rel=REL)
    assert result.s.center_line.tolist() == pytest.approx([reference['center']] * count, rel=REL)  # = s-bar
    assert result.s.ucl.tolist() == pytest.approx(_per_subgroup(reference['ucl'], count), rel=REL)
    assert result.s.lcl.tolist() == pytest.approx(_per_subgroup(reference['lcl'], count), abs=1e-15)  # 0 for n = 5


@pytest.mark.parametrize('case, method', [('s_fixed_rmsdf', 'rmsdf'), ('s_variable_uwave_sd', 'uwave')])
def test_s_panel_has_qccs_limit_widths_around_its_own_center(case, method):
    # qcc centers the S chart on the size-weighted average s (one line for all sizes, and whatever the sigma method);
    # here each subgroup's center is c4(n_i) sigma-hat, the expected s at its size, with qcc's 3 sigma-hat
    # sqrt(1 - c4(n_i)^2) either side
    reference = QCC[case]
    raw = _subgroups('xbar_fixed_rmsdf' if 'fixed' in case else 'xbar_variable_uwave_sd')
    result = xbar_s(*raw, sigma_method=method)
    count = len(result.sizes)
    assert result.s.values.tolist() == pytest.approx(reference['statistics'], rel=REL)
    width = np.array(_per_subgroup(reference['ucl'], count)) - reference['center']
    assert (result.s.ucl - result.s.center_line).tolist() == pytest.approx(width.tolist(), rel=1e-10)
    c4 = result.sizes.map(lambda n: factors.get_c4(int(n)))
    assert result.s.center_line.tolist() == pytest.approx((c4 * reference['std_dev']).tolist(), rel=REL)


# ---------------------------------------------------------------------------------------------------------------------
# Estimates and textbook formulas
# ---------------------------------------------------------------------------------------------------------------------

def test_default_sigma_method_is_precision_weighted():
    raw = _subgroups('xbar_variable_mvlue_sd')
    assert xbar_s(*raw).xbar.sigma.tolist() == xbar_s(*raw, sigma_method='mvlue').xbar.sigma.tolist()


def test_mvlue_and_uwave_agree_for_equal_sizes_and_rmsdf_pools():
    raw = _subgroups('xbar_fixed_uwave_sd')
    uwave, mvlue, rmsdf = (xbar_s(*raw, sigma_method=m).xbar.sigma.iloc[0] for m in ('uwave', 'mvlue', 'rmsdf'))
    assert mvlue == pytest.approx(uwave, rel=1e-14)
    assert rmsdf != pytest.approx(uwave, rel=1e-6)
    variable = _subgroups('xbar_variable_uwave_sd')
    assert xbar_s(*variable, sigma_method='mvlue').xbar.sigma.iloc[0] != pytest.approx(
        xbar_s(*variable, sigma_method='uwave').xbar.sigma.iloc[0], rel=1e-6)


def test_textbook_constants_for_equal_sizes():
    means, stds, sizes = _subgroups('xbar_fixed_uwave_sd')
    result = xbar_s(means, stds, sizes, sigma_method='uwave')
    s_bar, grand_mean = np.mean(stds), np.mean(means)
    assert result.xbar.ucl.iloc[0] == pytest.approx(grand_mean + factors.get_A3(5) * s_bar, rel=1e-12)
    assert result.xbar.lcl.iloc[0] == pytest.approx(grand_mean - factors.get_A3(5) * s_bar, rel=1e-12)
    assert result.s.center_line.iloc[0] == pytest.approx(s_bar, rel=1e-12)
    assert result.s.ucl.iloc[0] == pytest.approx(factors.get_B4(5) * s_bar, rel=1e-12)
    assert result.s.lcl.iloc[0] == pytest.approx(factors.get_B3(5) * s_bar, abs=1e-15)


def test_s_limits_follow_each_subgroups_size():
    result = xbar_s([10.0, 10.2, 9.9], [0.4, 0.5, 0.3], [3, 8, 12], sigma=0.4)
    for size, center, ucl, lcl in zip([3, 8, 12], result.s.center_line, result.s.ucl, result.s.lcl):
        assert center == pytest.approx(factors.get_c4(size) * 0.4)
        assert ucl == pytest.approx(factors.get_B6(size) * 0.4)
        assert lcl == pytest.approx(max(factors.get_B5(size), 0.0) * 0.4, abs=1e-15)


def test_pooled_sigma_beyond_the_factor_table_needs_no_slow_path():
    rng = np.random.default_rng(7)
    groups = rng.normal(10, 2, size=(300, 5))  # 1200 pooled degrees of freedom: c4(1201) is past the table
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = xbar_s(groups.mean(axis=1), groups.std(axis=1, ddof=1), [5] * 300, sigma_method='rmsdf')
    dof = 300 * 4
    pooled = np.sqrt((groups.var(axis=1, ddof=1) * 4).sum() / dof)
    c4 = math.sqrt(2 / dof) * math.exp(math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2))
    assert result.xbar.sigma.iloc[0] * np.sqrt(5) == pytest.approx(pooled / c4, rel=1e-12)
    assert result.xbar.sigma.iloc[0] * np.sqrt(5) == pytest.approx(2, rel=0.05)


# ---------------------------------------------------------------------------------------------------------------------
# The legacy implementation (equal subgroup sizes)
# ---------------------------------------------------------------------------------------------------------------------

def test_matches_legacy_xstraces_for_equal_sizes():
    legacy_x, legacy_s = LEGACY['charts']['xs_fixed']
    rows = pd.DataFrame(LEGACY['inputs']['subgroups_fixed']['rows'])
    result = xbar_s_from_values(rows['value'], rows['group'], sigma_method='uwave', s_rules=(1, 2, 3, 4))
    assert result.xbar.center_line == pytest.approx(legacy_x['centerline'], rel=1e-12)
    assert result.xbar.sigma.iloc[0] == pytest.approx(legacy_x['sigma'], rel=1e-12)
    assert result.s.center_line.iloc[0] == pytest.approx(legacy_s['centerline'], rel=1e-12)
    assert result.s.sigma.iloc[0] == pytest.approx(legacy_s['sigma'], rel=1e-12)
    for rule in (1, 2, 3, 4):
        assert result.xbar.signals[f'rule_{rule}'].tolist() == legacy_x['events'][str(rule)]['raw']['values']
        assert result.s.signals[f'rule_{rule}'].tolist() == legacy_s['events'][str(rule)]['raw']['values']


# ---------------------------------------------------------------------------------------------------------------------
# Inputs, raw data and options
# ---------------------------------------------------------------------------------------------------------------------

def test_raw_data_helper_equals_the_summary_api():
    rows = pd.DataFrame(LEGACY['inputs']['subgroups_variable']['rows'])
    summary = subgroup_summary(rows['value'], rows['group'])
    expected = xbar_s(summary['mean'], summary['std'], summary['n']).to_frame()
    pd.testing.assert_frame_equal(xbar_s_from_values(rows['value'], rows['group']).to_frame(), expected)
    assert list(expected.columns[:5]) == ['xbar', 'xbar_cl', 'xbar_ucl', 'xbar_lcl', 'xbar_rule_1']
    assert {'s', 's_cl', 's_ucl', 's_lcl', 's_rule_1', 'n', 'baseline', 'any_signal'} <= set(expected.columns)


def test_baseline_and_known_values():
    means, stds, sizes = _subgroups('xbar_fixed_uwave_sd')
    first_ten = xbar_s(means, stds, sizes, baseline=slice(0, 10))
    assert first_ten.baseline.tolist() == [True] * 10 + [False] * 15
    assert first_ten.xbar.center_line == pytest.approx(np.mean(means[:10]))
    known = xbar_s(means, stds, sizes, center=74.0, sigma=0.01)
    assert known.xbar.ucl.iloc[0] == pytest.approx(74.0 + 3 * 0.01 / np.sqrt(5))
    assert not known.baseline.any()


def test_single_observation_subgroups_have_no_standard_deviation():
    result = xbar_s([10.0, 11.0, 10.5], [0.5, 0.2, 0.4], [4, 1, 4])
    assert np.isnan(result.s.values.iloc[1]) and np.isnan(result.s.center_line.iloc[1])
    assert result.xbar.center_line == pytest.approx((10 * 4 + 11 + 10.5 * 4) / 9)


@pytest.mark.parametrize('call, message', [
    (lambda: xbar_s([1.0, 2.0], [0.1, 0.2], [3, 3], sigma_method='median'), "'mvlue', 'uwave' or 'rmsdf'"),
    (lambda: xbar_s([1.0, 2.0], [0.1], [3, 3]), 'stds has 1 values'),
    (lambda: xbar_s([1.0, 2.0], [None, None], [1, 1]), 'two or more observations'),
    (lambda: xbar_s([1.0, 2.0], [0.1, 0.2], [3, 0]), 'at least 1'),
])
def test_invalid_input_is_rejected(call, message):
    with pytest.raises(ValueError, match=message):
        call()
