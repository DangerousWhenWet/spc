'''XmR chart: published example, hand calculations, legacy equivalence, baselines, missing values and output shape.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json
import math

import numpy as np
import pandas as pd
import pytest

import _snapshot as snap
from spc_core.charts import xmr


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())
NIST_FLOW_RATE = [49.6, 47.6, 49.9, 51.3, 47.8, 51.2, 52.6, 52.4, 53.6, 52.1]  # NIST e-Handbook 6.3.2.2
WHEELER_DEMO = [50, 60, 10, 50, 40, 30, 20, 50, 50, 60, 150, 125, 70, 80, 60, 70, 60, 80, 60, 50]


def test_nist_individuals_example():
    result = xmr(NIST_FLOW_RATE)
    assert round(result.x.center_line, 2) == 50.81
    assert round(result.mr.center_line, 4) == 1.8778
    exact_d2 = 2 / math.sqrt(math.pi)
    assert result.x.ucl == pytest.approx(50.81 + 3 * result.mr.center_line / exact_d2, rel=1e-12)
    assert result.x.ucl == pytest.approx(55.8041, abs=0.002)  # NIST rounds d2 to 1.128
    assert result.x.lcl == pytest.approx(45.8159, abs=0.002)
    assert not result.to_frame()['any_signal'].any()  # NIST: in control


def test_hand_calculation_with_tabled_constants():
    mean = sum(WHEELER_DEMO) / len(WHEELER_DEMO)
    moving_ranges = [abs(b - a) for a, b in zip(WHEELER_DEMO, WHEELER_DEMO[1:])]
    mr_bar = sum(moving_ranges) / len(moving_ranges)
    result = xmr(WHEELER_DEMO)
    assert result.x.center_line == pytest.approx(mean)
    assert result.mr.center_line == pytest.approx(mr_bar)
    # the constants implied by the limits agree with the published ones: E2 is tabled as 2.660 (= 3/1.128, from the
    # rounded d2; exactly 3/d2 = 2.6587); D4 = 3.267 (NIST 6.3.2.1)
    assert (result.x.ucl - mean) / mr_bar == pytest.approx(2.660, abs=0.0015)
    assert (mean - result.x.lcl) / mr_bar == pytest.approx(2.660, abs=0.0015)
    assert round(result.mr.ucl / mr_bar, 3) == 3.267
    assert result.mr.lcl == 0
    assert result.x.values.isna().sum() == 0 and math.isnan(result.mr.values.iloc[0])


@pytest.mark.parametrize('case', ['xmr_wheeler', 'xmr_shift', 'xmr_datetime'])
def test_matches_legacy_xmr_traces(case):
    legacy_x, legacy_mr = FIXTURE['charts'][case]
    result = xmr(snap.xmr_series(FIXTURE['inputs'][case]))

    assert result.x.center_line == pytest.approx(legacy_x['centerline'], rel=1e-12)
    assert result.x.sigma == pytest.approx(legacy_x['sigma'], rel=1e-12)
    assert [result.x.lcl, result.x.ucl] == pytest.approx(legacy_x['zones']['a'], rel=1e-12)
    assert result.mr.center_line == pytest.approx(legacy_mr['centerline'], rel=1e-12)
    assert result.mr.sigma == pytest.approx(legacy_mr['sigma'], rel=1e-12)
    assert result.mr.ucl == pytest.approx(legacy_mr['zones']['a'][1], rel=1e-12)
    assert legacy_mr['zones']['a'][0] < 0 and result.mr.lcl == 0  # legacy only clamped the mR LCL when plotting

    assert [str(i) if isinstance(i, pd.Timestamp) else i for i in result.x.values.index] == [
        str(pd.Timestamp(i)) if case == 'xmr_datetime' else i for i in legacy_x['data']['index']]
    for rule in (1, 2, 3, 4):
        assert result.x.signals[f'rule_{rule}'].tolist() == legacy_x['events'][str(rule)]['raw']['values']
    assert result.mr.signals['rule_1'].tolist() == legacy_mr['events']['1']['raw']['values']


def test_baseline_slice_freezes_limits_but_judges_every_point():
    values = list(np.random.default_rng(3).normal(10, 1, 20)) + [30.0]
    result = xmr(values, baseline=slice(0, 20))
    reference = xmr(values[:20])
    assert (result.x.center_line, result.x.ucl, result.mr.ucl) == (reference.x.center_line, reference.x.ucl,
                                                                   reference.mr.ucl)
    assert result.x.signals['rule_1'].iloc[-1]  # the late outlier is judged against the frozen limits
    assert result.baseline.tolist() == [True] * 20 + [False]


def test_baseline_mask_uses_only_moving_ranges_inside_it():
    values = [10.0, 12.0, 100.0, 11.0, 13.0, 12.0]
    result = xmr(values, baseline=[True, True, False, True, True, True])
    # moving ranges with both points in the baseline: |12-10|, |13-11|, |12-13|  (not the two touching 100)
    assert result.mr.center_line == pytest.approx((2 + 2 + 1) / 3)
    assert result.x.center_line == pytest.approx((10 + 12 + 11 + 13 + 12) / 5)


@pytest.mark.parametrize('baseline, message', [
    ([True, False, True], 'consecutive'),
    ([True, True], 'shape'),
    (slice(0, 1), 'consecutive'),
])
def test_invalid_baseline_raises(baseline, message):
    with pytest.raises(ValueError, match=message):
        xmr([1.0, 2.0, 4.0], baseline=baseline)


@pytest.mark.parametrize('values', [[], [5.0], [np.nan, np.nan, np.nan], [1.0, np.nan, 2.0]])
def test_too_little_data_raises(values):
    with pytest.raises(ValueError, match='consecutive'):
        xmr(values)


def test_missing_values_are_skipped():
    values = [10.0, 12.0, np.nan, 11.0, 15.0]
    result = xmr(values)
    assert result.x.center_line == pytest.approx((10 + 12 + 11 + 15) / 4)
    assert result.mr.values.isna().tolist() == [True, False, True, True, False]
    assert result.mr.center_line == pytest.approx((2 + 4) / 2)


def test_to_frame_columns_index_and_any_signal():
    index = pd.date_range('2026-01-01', periods=len(WHEELER_DEMO), freq='D')
    frame = xmr(pd.Series(WHEELER_DEMO, index=index)).to_frame()
    assert list(frame.columns) == [
        'x', 'x_cl', 'x_ucl', 'x_lcl', 'x_rule_1', 'x_rule_2', 'x_rule_3', 'x_rule_4',
        'mr', 'mr_cl', 'mr_ucl', 'mr_lcl', 'mr_rule_1', 'baseline', 'any_signal',
    ]
    assert frame.index.equals(index)
    rule_columns = [column for column in frame.columns if '_rule_' in column]
    assert frame['any_signal'].tolist() == frame[rule_columns].any(axis=1).tolist()
    assert frame['any_signal'].any()


def test_rule_selection_per_panel():
    result = xmr(WHEELER_DEMO, x_rules=(1,), mr_rules=())
    assert list(result.x.signals.columns) == ['rule_1']
    assert result.mr.signals.columns.empty
    assert list(result.to_frame().columns[-2:]) == ['baseline', 'any_signal']


def test_events_span_whole_patterns():
    result = xmr(WHEELER_DEMO)
    rule_4_ends = np.flatnonzero(result.x.signals['rule_4'])
    spans = result.x.events(4)
    assert spans and all(any(start <= end - 7 and end <= stop for start, stop in spans) for end in rule_4_ends)


def test_result_is_immutable():
    result = xmr(WHEELER_DEMO)
    with pytest.raises(AttributeError):
        result.x.ucl = 0.0  # type: ignore[misc]


# Montgomery (2005), Introduction to Statistical Quality Control, 5th ed., pp. 232-235: aircraft primer paint viscosity,
# as the `viscosity` dataset of the R package qcc. Batches 1-20 are the preliminary (trial) sample.
VISCOSITY = [34.05, 34.40, 33.59, 35.96, 34.70, 33.51, 33.79, 34.04, 34.52, 33.75, 33.27, 33.71, 34.03, 34.58, 34.02,
             33.97, 34.05, 34.04, 33.73, 34.05, 34.39, 33.75, 33.40, 33.27, 34.65, 34.80, 34.55, 35.40, 34.75, 34.50,
             34.70, 34.29, 34.61, 34.49, 35.03]


@pytest.mark.parametrize('example, drop_batch_4, qcc_printed', [
    # qcc vignette "A quick tour of qcc", continuous one-at-time data: (center, std. dev., LCL, UCL) as printed
    ('all 20 trial batches', False, (34.088, 0.5076521, 32.56504, 35.61096)),
    ('batch 4 removed, phase II applied', True, (33.98947, 0.4117415, 32.75425, 35.2247)),
])
def test_qcc_viscosity_examples(example, drop_batch_4, qcc_printed):
    batches = [b for b in range(1, 36) if not (drop_batch_4 and b == 4)]
    values = [VISCOSITY[b - 1] for b in batches]
    trial = [b <= 20 for b in batches]
    result = xmr(values, baseline=trial) if drop_batch_4 else xmr(values[:20])
    # qcc divides by the tabled d2 = 1.128; with that constant every printed digit matches
    sigma = result.mr.center_line / 1.128
    ours = (result.x.center_line, sigma, result.x.center_line - 3 * sigma, result.x.center_line + 3 * sigma)
    for value, printed in zip(ours, qcc_printed):
        assert round(value, len(str(printed).split('.')[1])) == printed, example
    assert result.x.sigma == pytest.approx(sigma * 1.128 / (2 / math.sqrt(math.pi)), rel=1e-12)  # ours: exact d2
    if drop_batch_4:
        # qcc's published chart flags groups 27-34 (beyond limits at 27, run rules after); groups are 1-based positions
        assert [i + 1 for i in np.flatnonzero(result.to_frame()['any_signal'])] == list(range(27, 35))
        assert [i + 1 for i in np.flatnonzero(result.x.signals['rule_1'])] == [27]


def test_known_center_and_sigma_set_the_limits():
    result = xmr(WHEELER_DEMO, center=60.0, sigma=10.0)
    assert (result.x.center_line, result.x.ucl, result.x.lcl, result.x.sigma) == pytest.approx((60, 90, 30, 10))
    d2, d3 = 2 / math.sqrt(math.pi), math.sqrt(2 - 4 / math.pi)  # exact factors for moving ranges of span 2
    assert result.mr.center_line == pytest.approx(d2 * 10)
    assert result.mr.ucl == pytest.approx((d2 + 3 * d3) * 10)  # ASTM D2 * sigma
    assert result.mr.lcl == 0  # D1 = max(0, d2 - 3 d3) = 0
    assert not result.baseline.any()  # nothing was estimated
    expected_rule_1 = [abs(v - 60) > 30 for v in WHEELER_DEMO]
    assert result.x.signals['rule_1'].tolist() == expected_rule_1


def test_known_values_reproduce_the_estimated_chart():
    estimated = xmr(WHEELER_DEMO)
    known = xmr(WHEELER_DEMO, center=estimated.x.center_line, sigma=estimated.x.sigma)
    for panel in ('x', 'mr'):
        ours, theirs = getattr(known, panel), getattr(estimated, panel)
        assert (ours.center_line, ours.ucl, ours.lcl, ours.sigma) == pytest.approx(
            (theirs.center_line, theirs.ucl, theirs.lcl, theirs.sigma), rel=1e-12)
        pd.testing.assert_frame_equal(ours.signals, theirs.signals)


def test_known_center_with_estimated_sigma_uses_the_baseline():
    result = xmr(WHEELER_DEMO, baseline=slice(0, 10), center=55.0)
    reference = xmr(WHEELER_DEMO[:10])
    assert result.x.center_line == 55.0
    assert result.x.sigma == pytest.approx(reference.x.sigma)
    assert result.mr.center_line == pytest.approx(reference.mr.center_line)
    assert result.baseline.tolist() == [True] * 10 + [False] * 10


def test_known_sigma_with_estimated_center():
    result = xmr(WHEELER_DEMO, sigma=5.0)
    assert result.x.center_line == pytest.approx(sum(WHEELER_DEMO) / len(WHEELER_DEMO))
    assert result.x.ucl == pytest.approx(result.x.center_line + 15)
    assert result.baseline.all()


def test_known_values_need_no_moving_range():
    result = xmr([5.0], center=4.0, sigma=1.0)  # a single point can be judged against standards
    assert result.x.signals['rule_1'].tolist() == [False]
    assert result.x.ucl == pytest.approx(7.0)


@pytest.mark.parametrize('kwargs, message', [
    ({'sigma': 0.0}, 'sigma must be a finite positive number'),
    ({'sigma': -1.0}, 'sigma must be a finite positive number'),
    ({'sigma': float('nan')}, 'sigma must be a finite positive number'),
    ({'center': float('inf')}, 'center must be a finite number'),
    ({'center': '50'}, 'center must be a finite number'),
    ({'center': True}, 'center must be a finite number'),
])
def test_invalid_known_values_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        xmr(WHEELER_DEMO, **kwargs)
