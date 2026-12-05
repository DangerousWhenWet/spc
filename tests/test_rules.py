'''WECO rule detection: agrees with the legacy implementation's flags and with a plain-Python reference.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json

import numpy as np
import pandas as pd
import pytest

import _snapshot as snap
from spc_core.rules import WECO_RULES, signal_spans, weco_signals


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())


def _series(spec):
    return pd.Series(spec['values'], index=spec['index'], dtype=float)


def _legacy_traces():
    '''(case id, trace snapshot) for every legacy trace whose rule detection ran without error.'''
    for case, traces in FIXTURE['charts'].items():
        if isinstance(traces, dict):  # the chart itself failed to build
            continue
        for number, trace in enumerate(traces):
            if all('error' not in trace['events'][rule]['raw'] for rule in '1234'):
                yield pytest.param(trace, id=f'{case}[{number}]')


@pytest.mark.parametrize('trace', list(_legacy_traces()))
def test_matches_legacy_flags(trace):
    data = _series(trace['data'])
    sigma = trace['sigma'] if not isinstance(trace['sigma'], dict) else _series(trace['sigma']).to_numpy()
    signals = weco_signals(data, trace['centerline'], sigma)
    for rule in (1, 2, 3, 4):
        expected = _series(trace['events'][str(rule)]['raw']).astype(bool)
        assert signals[f'rule_{rule}'].tolist() == expected.tolist(), f'rule {rule}'


def _reference(values, center, sigma):
    '''Straightforward loop implementation of the four rules (missing values void any window containing them).'''
    flags = {rule: [False] * len(values) for rule in WECO_RULES}
    for rule, (window, required, sigmas) in WECO_RULES.items():
        for end in range(window - 1, len(values)):
            idx = range(end - window + 1, end + 1)
            if any(np.isnan(values[i]) for i in idx):
                continue
            above = sum(values[i] > center[i] + sigmas * sigma[i] for i in idx)
            below = sum(values[i] < center[i] - sigmas * sigma[i] for i in idx)
            flags[rule][end] = above >= required or below >= required
    return flags


@pytest.mark.parametrize('seed', range(5))
def test_matches_reference_on_random_data_with_gaps_and_varying_limits(seed):
    rng = np.random.default_rng(seed)
    values = np.concatenate([rng.normal(0, 1, 150), rng.normal(1.0, 1, 150)])
    values[rng.choice(len(values), 10, replace=False)] = np.nan
    center = np.full(len(values), 0.1)
    sigma = rng.uniform(0.8, 1.2, len(values))
    signals = weco_signals(values, center, sigma)
    expected = _reference(values, center, sigma)
    for rule in WECO_RULES:
        assert signals[f'rule_{rule}'].tolist() == expected[rule], f'rule {rule}'
    assert signals.to_numpy().any()  # the shift makes sure the comparison is not vacuous


def test_index_and_requested_rules_are_kept():
    values = pd.Series([1.0, 2.0, 3.0], index=pd.date_range('2026-01-01', periods=3))
    signals = weco_signals(values, 2.0, 1.0, rules=(4, 1))
    assert list(signals.columns) == ['rule_4', 'rule_1']
    assert signals.index.equals(values.index)


def test_series_shorter_than_window_never_signals():
    signals = weco_signals([10.0] * 7, 0.0, 1.0)
    assert signals['rule_1'].all()
    assert not signals['rule_4'].any()  # only 7 points: no complete 8-point window


def test_missing_value_voids_windows_containing_it():
    values = [5.0] * 8 + [np.nan] + [5.0] * 8
    rule_4 = weco_signals(values, 0.0, 1.0, rules=(4,))['rule_4'].tolist()
    assert rule_4 == [False] * 7 + [True] + [False] * 8 + [True]


def test_point_on_centerline_breaks_rule_4_run():
    values = [1.0] * 4 + [0.0] + [1.0] * 4
    assert not weco_signals(values, 0.0, 1.0, rules=(4,))['rule_4'].any()


def test_rules_are_one_sided():
    # 2 of 3 beyond 2 sigma, but on opposite sides: not a rule 2 signal
    assert not weco_signals([2.5, -2.5, 0.0], 0.0, 1.0, rules=(2,))['rule_2'].any()
    assert weco_signals([2.5, 0.0, 2.5], 0.0, 1.0, rules=(2,))['rule_2'].tolist() == [False, False, True]


def test_signal_spans_cover_whole_windows_and_merge_overlaps():
    flags = [False] * 12
    for end in (9, 10, 11):  # three consecutive rule 4 signals: windows 2-9, 3-10, 4-11
        flags[end] = True
    assert signal_spans(flags, 4) == [(2, 11)]
    assert signal_spans([True, False, False, True], 1) == [(0, 0), (3, 3)]
    assert signal_spans([False, False, True, False, False, False, True], 2) == [(0, 2), (4, 6)]
    assert not signal_spans([False] * 5, 3)
