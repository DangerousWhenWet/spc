'''
X-bar/R and p charts: R's qcc package (reference results in fixtures/qcc_reference.json, made by qcc_reference.R),
textbook formulas, equivalence with the legacy XRTraces/PTrace where those were right, and the raw-data helpers.
'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json
import pathlib as pl

import numpy as np
import pandas as pd
import pytest

import _snapshot as snap
from spc_core import factors
from spc_core.charts import p_chart, p_chart_from_flags, subgroup_summary, xbar_r, xbar_r_from_values

QCC = json.loads((pl.Path(__file__).parent / 'fixtures' / 'qcc_reference.json').read_text())
LEGACY = json.loads(snap.FIXTURE_PATH.read_text())


@pytest.fixture
def qcc_constants(monkeypatch):
    '''Use qcc's own d2 (tabled to 3 decimals) and d3, so results must agree with qcc to floating-point precision.'''
    monkeypatch.setattr(factors, 'get_d2', lambda n: QCC['d2'][n - 1])
    monkeypatch.setattr(factors, 'get_d3', lambda n: QCC['d3'][n - 1])


def _per_subgroup(limits, count):
    '''qcc returns a single limit when every subgroup has the same size; repeat it for each subgroup.'''
    return limits * count if len(limits) == 1 else limits


def _subgroups(case):
    '''Per-subgroup (means, ranges, sizes) from the raw qcc case data (missing observations are null).'''
    groups = [[v for v in row if v is not None] for row in QCC[case]['values']]
    return [np.mean(g) for g in groups], [max(g) - min(g) for g in groups], [len(g) for g in groups]


# ---------------------------------------------------------------------------------------------------------------------
# X-bar/R against qcc
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.usefixtures('qcc_constants')
@pytest.mark.parametrize('case, method', [
    ('xbar_fixed_uwave', 'uwave'), ('xbar_fixed_mvlue', 'mvlue'),
    ('xbar_variable_uwave', 'uwave'), ('xbar_variable_mvlue', 'mvlue'),
])
def test_xbar_panel_matches_qcc_exactly_with_its_constants(case, method):
    reference = QCC[case]
    result = xbar_r(*_subgroups(case), sigma_method=method)
    assert result.sizes.tolist() == reference['sizes']
    assert result.xbar.values.tolist() == pytest.approx(reference['statistics'], rel=1e-12)
    assert result.xbar.center_line == pytest.approx(reference['center'], rel=1e-12)
    sigma_hat = (result.xbar.sigma * np.sqrt(result.sizes)).iloc[0]
    assert sigma_hat == pytest.approx(reference['std_dev'], rel=1e-12)
    count = len(reference['sizes'])
    assert result.xbar.ucl.tolist() == pytest.approx(_per_subgroup(reference['ucl'], count), rel=1e-12)
    assert result.xbar.lcl.tolist() == pytest.approx(_per_subgroup(reference['lcl'], count), rel=1e-12)


@pytest.mark.usefixtures('qcc_constants')
def test_r_panel_matches_qcc_exactly_with_its_constants_for_equal_sizes():
    reference = QCC['r_fixed']
    result = xbar_r(*_subgroups('xbar_fixed_uwave'))
    assert result.r.values.tolist() == pytest.approx(reference['statistics'], rel=1e-12)
    assert result.r.center_line.tolist() == pytest.approx([reference['center']] * 25, rel=1e-12)
    assert result.r.ucl.tolist() == pytest.approx(_per_subgroup(reference['ucl'], 25), rel=1e-12)
    assert result.r.lcl.tolist() == pytest.approx(_per_subgroup(reference['lcl'], 25), abs=1e-15)


@pytest.mark.parametrize('case, method', [('xbar_fixed_uwave', 'uwave'), ('xbar_variable_mvlue', 'mvlue')])
def test_exact_constants_stay_within_qcc_rounding(case, method):
    # qcc tables d2 to 3 decimals (1.128 for n=2); our d2 is exact, so sigma-hat differs by at most ~0.05 %
    result = xbar_r(*_subgroups(case), sigma_method=method)
    sigma_hat = (result.xbar.sigma * np.sqrt(result.sizes)).iloc[0]
    assert sigma_hat == pytest.approx(QCC[case]['std_dev'], rel=5e-4)
    assert result.xbar.center_line == pytest.approx(QCC[case]['center'], rel=1e-12)


def test_r_panel_for_unequal_sizes_follows_each_subgroups_size():
    means, ranges, sizes = _subgroups('xbar_variable_uwave')
    result = xbar_r(means, ranges, sizes)
    sigma_hat = (result.xbar.sigma * np.sqrt(result.sizes)).iloc[0]
    for i, n in enumerate(sizes):
        d2, d3 = factors.get_d2(n), factors.get_d3(n)
        assert result.r.center_line.iloc[i] == pytest.approx(d2 * sigma_hat)
        assert result.r.ucl.iloc[i] == pytest.approx((d2 + 3 * d3) * sigma_hat)  # ASTM D2 * sigma
        assert result.r.lcl.iloc[i] == pytest.approx(max(0.0, d2 - 3 * d3) * sigma_hat)  # ASTM D1 * sigma
    # qcc instead draws one center line (the size-weighted average range) for every subgroup size
    assert result.r.center_line.nunique() == len(set(sizes)) > 1


def test_default_sigma_method_is_precision_weighted():
    means, ranges, sizes = _subgroups('xbar_variable_uwave')
    default = xbar_r(means, ranges, sizes).xbar.sigma
    pd.testing.assert_series_equal(default, xbar_r(means, ranges, sizes, sigma_method='mvlue').xbar.sigma)


def test_uwave_and_mvlue_agree_for_equal_sizes_and_differ_otherwise():
    fixed = _subgroups('xbar_fixed_uwave')
    assert xbar_r(*fixed, sigma_method='uwave').xbar.sigma.tolist() == pytest.approx(
        xbar_r(*fixed, sigma_method='mvlue').xbar.sigma.tolist())
    variable = _subgroups('xbar_variable_uwave')
    assert xbar_r(*variable, sigma_method='uwave').xbar.sigma.iloc[0] != pytest.approx(
        xbar_r(*variable, sigma_method='mvlue').xbar.sigma.iloc[0], rel=1e-3)


def test_textbook_constants_for_equal_sizes():
    means, ranges, sizes = _subgroups('xbar_fixed_uwave')
    result = xbar_r(means, ranges, sizes)
    r_bar = np.mean(ranges)
    assert result.xbar.ucl.iloc[0] == pytest.approx(result.xbar.center_line + factors.get_A2(5) * r_bar)
    assert result.r.ucl.iloc[0] == pytest.approx(factors.get_D4(5) * r_bar)
    assert result.r.center_line.iloc[0] == pytest.approx(r_bar)
    assert result.r.lcl.iloc[0] == 0  # D3 = 0 for n <= 6


# ---------------------------------------------------------------------------------------------------------------------
# p chart against qcc and the weighting fix
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('case', ['p_fixed', 'p_variable'])
def test_p_chart_matches_qcc(case):
    reference = QCC[case]
    result = p_chart(reference['counts'], reference['sizes'])
    assert result.p.values.tolist() == pytest.approx(reference['statistics'], rel=1e-12)
    assert result.p.center_line == pytest.approx(reference['center'], rel=1e-12)
    count = len(reference['sizes'])
    assert result.p.ucl.tolist() == pytest.approx(_per_subgroup(reference['ucl'], count), rel=1e-12)
    assert result.p.lcl.tolist() == pytest.approx(_per_subgroup(reference['lcl'], count), abs=1e-15)


def test_p_center_is_weighted_by_subgroup_size():
    result = p_chart([1, 30], [10, 100])
    assert result.p.center_line == pytest.approx(31 / 110)  # not the average proportion (0.1 + 0.3) / 2
    assert result.p.center_line != pytest.approx(0.2)


def test_p_limits_are_clipped_to_valid_proportions():
    result = p_chart([0, 1, 9], [3, 4, 10])
    assert (result.p.lcl >= 0).all() and (result.p.ucl <= 1).all()


# ---------------------------------------------------------------------------------------------------------------------
# The legacy implementations, where they were right (equal subgroup sizes)
# ---------------------------------------------------------------------------------------------------------------------

def test_xbar_r_matches_legacy_xrtraces_for_equal_sizes():
    legacy_x, legacy_r = LEGACY['charts']['xr_fixed']
    rows = pd.DataFrame(LEGACY['inputs']['subgroups_fixed']['rows'])
    result = xbar_r_from_values(rows['value'], rows['group'], r_rules=(1, 2, 3, 4))
    assert result.xbar.center_line == pytest.approx(legacy_x['centerline'], rel=1e-12)
    assert result.xbar.sigma.iloc[0] == pytest.approx(legacy_x['sigma'], rel=1e-12)
    assert result.r.center_line.iloc[0] == pytest.approx(legacy_r['centerline'], rel=1e-12)
    assert result.r.sigma.iloc[0] == pytest.approx(legacy_r['sigma'], rel=1e-12)
    for rule in (1, 2, 3, 4):
        assert result.xbar.signals[f'rule_{rule}'].tolist() == legacy_x['events'][str(rule)]['raw']['values']
        assert result.r.signals[f'rule_{rule}'].tolist() == legacy_r['events'][str(rule)]['raw']['values']


def test_p_chart_matches_legacy_ptrace_for_equal_sizes_and_fixes_its_weighting_otherwise():
    fixed = pd.DataFrame(LEGACY['inputs']['proportions_fixed']['rows'])
    legacy = LEGACY['charts']['p_fixed'][0]
    result = p_chart_from_flags(fixed['passed'], fixed['group'])
    assert result.p.center_line == pytest.approx(legacy['centerline'], rel=1e-12)
    assert result.p.sigma.iloc[0] == pytest.approx(legacy['sigma'], rel=1e-12)
    for rule in (1, 2, 3, 4):
        assert result.p.signals[f'rule_{rule}'].tolist() == legacy['events'][str(rule)]['raw']['values']

    variable = pd.DataFrame(LEGACY['inputs']['proportions_variable']['rows'])
    legacy_center = LEGACY['charts']['p_variable'][0]['centerline']  # average of the subgroup proportions
    result = p_chart_from_flags(variable['passed'], variable['group'])
    assert result.p.center_line == pytest.approx(variable['passed'].mean())  # all items pooled
    assert result.p.center_line != pytest.approx(legacy_center, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# Raw-data helpers, baselines, known values, edge cases
# ---------------------------------------------------------------------------------------------------------------------

def test_subgroup_summary():
    summary = subgroup_summary([1.0, 3.0, 2.0, np.nan, 10.0], ['b', 'b', 'a', 'a', 'c'])
    assert summary.index.tolist() == ['a', 'b', 'c']
    assert summary['n'].tolist() == [1, 2, 1]
    assert summary['mean'].tolist() == [2.0, 2.0, 10.0]
    assert summary['range'].tolist() == [0.0, 2.0, 0.0]


def test_raw_data_helpers_equal_the_summary_api():
    rows = pd.DataFrame(LEGACY['inputs']['subgroups_variable']['rows'])
    summary = subgroup_summary(rows['value'], rows['group'])
    from_values = xbar_r_from_values(rows['value'], rows['group']).to_frame()
    from_summary = xbar_r(summary['mean'], summary['range'], summary['n']).to_frame()
    pd.testing.assert_frame_equal(from_values, from_summary)

    flags = pd.DataFrame(LEGACY['inputs']['proportions_variable']['rows'])
    counts = subgroup_summary(flags['passed'], flags['group'])
    pd.testing.assert_frame_equal(p_chart_from_flags(flags['passed'], flags['group']).to_frame(),
                                  p_chart(counts['nonconforming'], counts['n']).to_frame())


def test_subgroup_labels_index_the_result():
    days = pd.date_range('2026-01-01', periods=3, freq='D')
    result = xbar_r(pd.Series([10.0, 11.0, 10.5], index=days), [1.0, 2.0, 1.5], [4, 4, 4])
    assert result.to_frame().index.equals(days)
    assert list(result.to_frame().columns) == [
        'xbar', 'xbar_cl', 'xbar_ucl', 'xbar_lcl', 'xbar_rule_1', 'xbar_rule_2', 'xbar_rule_3', 'xbar_rule_4',
        'r', 'r_cl', 'r_ucl', 'r_lcl', 'r_rule_1', 'n', 'baseline', 'any_signal',
    ]


def test_baseline_and_known_values():
    means, ranges, sizes = _subgroups('xbar_fixed_uwave')
    first_ten = xbar_r(means, ranges, sizes, baseline=slice(0, 10))
    reference = xbar_r(means[:10], ranges[:10], sizes[:10])
    assert first_ten.xbar.center_line == pytest.approx(reference.xbar.center_line)
    assert first_ten.xbar.sigma.iloc[0] == pytest.approx(reference.xbar.sigma.iloc[0])
    assert first_ten.baseline.tolist() == [True] * 10 + [False] * 15

    known = xbar_r(means, ranges, sizes, center=74.0, sigma=0.01)
    assert known.xbar.ucl.iloc[0] == pytest.approx(74.0 + 3 * 0.01 / np.sqrt(5))
    assert not known.baseline.any()
    p_known = p_chart([5, 10], [50, 50], p=0.1)
    assert p_known.p.center_line == 0.1 and not p_known.baseline.any()


def test_single_observation_subgroups_have_no_range():
    result = xbar_r([10.0, 11.0, 9.0], [0.0, 1.5, 2.0], [1, 4, 4])
    assert np.isnan(result.r.values.iloc[0]) and np.isnan(result.r.center_line.iloc[0])
    assert result.xbar.ucl.iloc[0] == pytest.approx(result.xbar.center_line + 3 * result.xbar.sigma.iloc[0])


@pytest.mark.parametrize('call, message', [
    (lambda: xbar_r([1.0, 2.0], [1.0], [2, 2]), 'ranges has 1 values'),
    (lambda: xbar_r([1.0, 2.0], [1.0, 1.0], [2, 0]), 'size must be at least 1'),
    (lambda: xbar_r([1.0, 2.0], [0.0, 0.0], [1, 1]), 'at least one subgroup of two'),
    (lambda: xbar_r([1.0, 2.0], [1.0, 1.0], [2, 2], sigma_method='other'), "sigma_method must be 'uwave' or 'mvlue'"),
    (lambda: p_chart([3, 2], [2, 2]), 'between 0 and the subgroup size'),
    (lambda: p_chart([1, 2], [0, 2]), 'positive'),
    (lambda: p_chart([1, 2], [5, 5], p=1.0), 'strictly between 0 and 1'),
])
def test_invalid_input_is_rejected(call, message):
    with pytest.raises(ValueError, match=message):
        call()
