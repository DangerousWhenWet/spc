'''Stages: each stage of the process gets its own limits, as a separate chart.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import numpy as np
import pandas as pd
import pytest

from spc_core.capability import capability
from spc_core.charts import p_chart, xbar_r, xbar_s, xmr
from spc_core.stages import by_stage, stage_runs

RNG = np.random.default_rng(7)
VALUES = np.concatenate([RNG.normal(10, 1, 25), RNG.normal(14, 0.5, 30)])
LABELS = ['Rev A'] * 25 + ['Rev B'] * 30


def _assert_stage_equals_separate_chart(staged, separate, positions):
    expected = separate.to_frame()
    actual = staged.result.to_frame().iloc[positions]
    expected.index = actual.index
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_stage_runs_split_where_the_label_changes():
    assert stage_runs(['A', 'A', 'B', 'B', 'A']) == [('A', slice(0, 2)), ('B', slice(2, 4)), ('A', slice(4, 5))]


def test_missing_labels_continue_the_stage_before():
    assert stage_runs([None, 'A', np.nan, 'B', None]) == [('A', slice(0, 3)), ('B', slice(3, 5))]
    assert stage_runs([None, None]) == []


def test_xmr_with_stages_equals_the_separate_charts():
    staged = by_stage(xmr, LABELS, VALUES)
    assert [stage.label for stage in staged.stages] == ['Rev A', 'Rev B']
    _assert_stage_equals_separate_chart(staged, xmr(VALUES[:25]), slice(0, 25))
    _assert_stage_equals_separate_chart(staged, xmr(VALUES[25:]), slice(25, 55))
    frame = staged.to_frame()
    assert list(frame['stage']) == LABELS
    assert np.isnan(frame['mr'].iloc[25])  # no moving range across the stage boundary
    assert frame['x_cl'].iloc[0] != frame['x_cl'].iloc[-1]


def test_without_stages_a_shift_shows_as_signals_and_with_stages_it_does_not():
    assert xmr(VALUES).to_frame()['any_signal'].sum() > 10
    assert by_stage(xmr, LABELS, VALUES).to_frame()['any_signal'].sum() < 3


def test_rules_restart_at_a_stage_boundary():
    # 5 points above the center at the end of A, 5 above at the start of B: 10 in a row without stages
    a = [0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1]
    b = [1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0]
    values = [x + 0.01 * i for i, x in enumerate(a + b)]
    sigma = {'center': 0.0, 'sigma': 2.0}
    assert xmr(values, **sigma).x.signals['rule_4'].any()
    staged = by_stage(xmr, ['A'] * 15 + ['B'] * 15, values, **sigma)
    assert not staged.result.x.signals['rule_4'].any()


def test_a_baseline_slice_applies_within_each_stage():
    staged = by_stage(xmr, LABELS, VALUES, baseline=slice(0, 20))
    _assert_stage_equals_separate_chart(staged, xmr(VALUES[:25], slice(0, 20)), slice(0, 25))
    _assert_stage_equals_separate_chart(staged, xmr(VALUES[25:], slice(0, 20)), slice(25, 55))
    assert staged.result.baseline.sum() == 40


def test_a_baseline_mask_selects_the_points_of_each_stage():
    mask = np.ones(55, dtype=bool)
    mask[[3, 30]] = False
    staged = by_stage(xmr, LABELS, VALUES, baseline=mask)
    _assert_stage_equals_separate_chart(staged, xmr(VALUES[25:], mask[25:]), slice(25, 55))
    assert staged.result.baseline.sum() == 53


def test_known_values_apply_to_every_stage():
    staged = by_stage(xmr, LABELS, VALUES, center=12.0, sigma=1.0)
    assert (staged.result.x.center_line == 12.0).all()
    assert not staged.result.baseline.any()


def test_the_index_of_the_input_labels_the_points():
    index = pd.date_range('2026-01-01', periods=55, freq='h')
    staged = by_stage(xmr, pd.Series(LABELS, index=index), pd.Series(VALUES, index=index))
    assert staged.to_frame().index.equals(index)


def test_subgroup_charts_with_stages_equal_the_separate_charts():
    sizes = pd.Series([5] * 20 + [4] * 15)
    means = pd.Series(RNG.normal(10, 0.4, 35)) + np.r_[np.zeros(20), np.full(15, 2.0)]
    spreads = pd.Series(RNG.uniform(0.5, 2.0, 35))
    labels = ['old tool'] * 20 + ['new tool'] * 15
    for chart in (xbar_r, xbar_s):
        staged = by_stage(chart, labels, means, spreads, sizes)
        _assert_stage_equals_separate_chart(staged, chart(means[:20], spreads[:20], sizes[:20]), slice(0, 20))
        _assert_stage_equals_separate_chart(staged, chart(means[20:], spreads[20:], sizes[20:]), slice(20, 35))
    counts, inspected = [3, 5, 4, 6, 2, 12, 15, 11, 14], [100, 100, 120, 110, 90, 100, 100, 120, 110]
    staged = by_stage(p_chart, ['A'] * 5 + ['B'] * 4, counts, inspected)
    _assert_stage_equals_separate_chart(staged, p_chart(counts[5:], inspected[5:]), slice(5, 9))


def test_capability_of_a_staged_chart_is_that_of_the_last_stage():
    staged = by_stage(xmr, LABELS, VALUES)
    assert capability(staged, 12, 16) == capability(xmr(VALUES[25:]), 12, 16)


def test_errors_name_the_stage():
    with pytest.raises(ValueError, match="stage 'B'"):
        by_stage(xmr, ['A', 'A', 'B'], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match='stages has 2 values'):
        by_stage(xmr, ['A', 'A'], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match='at least one point'):
        by_stage(xmr, [], [])
