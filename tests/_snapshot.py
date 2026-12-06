'''
Snapshot ("characterization") harness for SPC computation and plotting results.

The fixture file `fixtures/legacy_snapshots.json` was captured by running this module against the pre-packaging code
(commit 790f24a, when the package was still importable as `spc`). The tests replay the stored inputs through the current
code and require identical results, so refactors can prove they did not change any numbers.

Regenerate (only if a behavior change is intentional) from a checkout of that commit, e.g.:
    git worktree add --detach /tmp/legacy/spc 790f24a
    python tests/_snapshot.py --legacy-parent /tmp/legacy
'''
import argparse
import json
import math
import pathlib as pl
import sys
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd


FIXTURE_PATH = pl.Path(__file__).parent / 'fixtures' / 'legacy_snapshots.json'
SEED = 20261205
REL_TOL = 1e-12


# ------------------------------------------------------------------------------------------------------------------
# Input datasets
# ------------------------------------------------------------------------------------------------------------------

def make_inputs() -> Dict[str, Any]:
    '''Build all input datasets as plain JSON-able structures (stored in the fixture, so tests never re-randomize).'''
    rng = np.random.default_rng(SEED)

    # demo series from the original xmr.py __main__
    wheeler = [50, 60, 10, 50, 40, 30, 20, 50, 50, 60, 150, 125, 70, 80, 60, 70, 60, 80, 60, 50]

    # individuals with a sustained upward shift halfway through, plus one spike, to trigger all four WECO rules
    shift = np.concatenate([rng.normal(100, 5, 30), rng.normal(108, 5, 30)])
    shift[10] += 30

    def subgroups(sizes, shift_after):
        rows = []
        for group, size in enumerate(sizes, start=1):
            mean = 100 + (6 if group > shift_after else 0)
            for value in rng.normal(mean, 5, size):
                rows.append({'group': group, 'value': float(value)})
        return rows

    fixed_sizes = [5] * 25
    variable_sizes = [int(s) for s in rng.integers(3, 11, 25)]

    def proportions(sizes):
        rows = []
        for group, size in enumerate(sizes, start=1):
            rate = 0.85 if group <= 15 else 0.70
            for passed in rng.random(size) < rate:
                rows.append({'group': group, 'passed': bool(passed)})
        return rows

    return {
        'xmr_wheeler': {'values': wheeler},
        'xmr_shift': {'values': [float(v) for v in shift]},
        'xmr_datetime': {
            'values': [float(v) for v in shift],
            'index': [d.isoformat() for d in pd.date_range('2026-01-01', periods=len(shift), freq='D')],
        },
        'subgroups_fixed': {'rows': subgroups(fixed_sizes, shift_after=15), 'subgroup_size': 5},
        'subgroups_variable': {'rows': subgroups(variable_sizes, shift_after=15)},
        'proportions_fixed': {'rows': proportions([50] * 25), 'subgroup_size': 50},
        'proportions_variable': {'rows': proportions([int(s) for s in rng.integers(30, 81, 25)])},
    }


def xmr_series(spec: Dict[str, Any]) -> pd.Series:
    '''Individuals series from an input spec (DatetimeIndex if the spec has one).'''
    index = pd.DatetimeIndex(spec['index']) if 'index' in spec else None
    return pd.Series(spec['values'], index=index, dtype=float)


def frame(spec: Dict[str, Any]) -> pd.DataFrame:
    '''Long-format DataFrame (one row per observation) from an input spec.'''
    return pd.DataFrame.from_records(spec['rows'])


# ------------------------------------------------------------------------------------------------------------------
# Serialization
# ------------------------------------------------------------------------------------------------------------------

def _scalar(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def to_jsonable(value: Any) -> Any:
    '''Recursively convert pandas/numpy results into plain JSON-able Python values.'''
    if isinstance(value, pd.Series):
        return {'index': [_scalar(i) for i in value.index], 'values': [_scalar(v) for v in value.tolist()]}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return _scalar(value)


def attempt(func: Callable[[], Any]) -> Any:
    '''Record either the result or the exception type, so known crashes are pinned too.'''
    try:
        return to_jsonable(func())
    except Exception as exc:  # pylint: disable=broad-exception-caught  # recording legacy behavior, whatever it is
        return {'error': type(exc).__name__}


def snapshot_trace(trace) -> Dict[str, Any]:
    '''Everything observable about one SPCTrace: inputs, limits, zones, WECO events and event slices.'''
    snap = {
        'name': trace.name,
        'n': to_jsonable(trace.n),
        'centerline': to_jsonable(trace.centerline),
        'sigma': to_jsonable(trace.sigma),
        'data': to_jsonable(trace.data),
        'zones': {zone: attempt(lambda zone=zone: trace.get_zone(zone)) for zone in ('a', 'b', 'c', 'center')},
        'events': {},
        'slices': {},
    }
    for rule in (1, 2, 3, 4):
        finder = getattr(trace, f'get_weco_rule{rule}_events')
        snap['events'][str(rule)] = {
            'raw': attempt(lambda finder=finder: finder()),
            'condensed': attempt(lambda finder=finder: finder(condense_recurring_events=True)),
        }
        snap['slices'][str(rule)] = attempt(lambda rule=rule: list(trace.get_weco_event_slices(rule)))
    return snap


def snapshot_chart(factory: Callable[[], Any]) -> Any:
    '''Snapshot every trace of a chart, or the exception type if building the chart fails.'''
    try:
        chart = factory()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return {'error': type(exc).__name__}
    return [snapshot_trace(trace) for trace in chart.traces]


def figure_dict(figure) -> Dict[str, Any]:
    '''Plotly figure as JSON-able dict, minus the (large, version-specific) theme template.'''
    fig = json.loads(figure.to_json())
    fig.get('layout', {}).pop('template', None)
    return fig


# ------------------------------------------------------------------------------------------------------------------
# Snapshot definitions (shared by capture and tests)
# ------------------------------------------------------------------------------------------------------------------

PLOT_KWARGS = {'show_weco_rules': [1, 2, 3, 4], 'line_color': 'black', 'mode': 'markers+lines', 'line_width': 2}


def chart_cases(inputs, xmr_cls, xr_cls, xs_cls, p_cls) -> Dict[str, Callable[[], Any]]:
    '''
    Named zero-arg factories building every chart configuration we pin. The legacy XmR cases are only included when
    `xmr_cls` is given (the legacy XMRTraces no longer exists; spc_core.charts.xmr is checked against them directly).
    '''
    fixed, variable = inputs['subgroups_fixed'], inputs['subgroups_variable']
    p_fixed, p_variable = inputs['proportions_fixed'], inputs['proportions_variable']
    cases = {
        'xmr_wheeler': lambda: xmr_cls(xmr_series(inputs['xmr_wheeler'])),
        'xmr_shift': lambda: xmr_cls(xmr_series(inputs['xmr_shift'])),
        'xmr_datetime': lambda: xmr_cls(xmr_series(inputs['xmr_datetime'])),
        'xr_fixed': lambda: xr_cls(frame(fixed), 'value', 'group', subgroup_size=fixed['subgroup_size']),
        'xr_variable': lambda: xr_cls(frame(variable), 'value', 'group'),
        'xr_fixed_limits_from_subset': lambda: xr_cls(
            frame(fixed), 'value', 'group', subgroup_size=fixed['subgroup_size'], groups_for_limits=list(range(1, 11))),
        'xr_fixed_reset_index': lambda: xr_cls(
            frame(fixed), 'value', 'group', subgroup_size=fixed['subgroup_size'], reset_grouped_index=True),
        'xr_variable_reset_index': lambda: xr_cls(frame(variable), 'value', 'group', reset_grouped_index=True),
        'xs_fixed': lambda: xs_cls(frame(fixed), 'value', 'group', subgroup_size=fixed['subgroup_size']),
        'xs_variable': lambda: xs_cls(frame(variable), 'value', 'group'),
        'p_fixed': lambda: p_cls(frame(p_fixed), 'passed', 'group', subgroup_size=p_fixed['subgroup_size']),
        'p_variable': lambda: p_cls(frame(p_variable), 'passed', 'group'),
    }
    # legacy classes that no longer exist are passed as None; their cases are checked against the new charts directly
    available = {'xmr': xmr_cls, 'xr': xr_cls, 'xs': xs_cls, 'p': p_cls}
    return {name: case for name, case in cases.items() if available[name.split('_', maxsplit=1)[0]] is not None}


# (chart case, extra kwargs) pairs whose plotly figure is pinned
FIGURE_CASES = {
    'xmr_shift': {'lsl': 80.0, 'usl': 130.0},
    'xr_variable': {},
    'xs_variable': {},
    'p_variable': {},
}


# ------------------------------------------------------------------------------------------------------------------
# Comparison
# ------------------------------------------------------------------------------------------------------------------

def assert_matches(actual: Any, expected: Any, path: str = '$') -> None:
    '''Deep-compare JSON-able structures; floats compared with a tight relative tolerance, NaN == NaN.'''
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f'{path}: expected dict, got {type(actual).__name__}'
        assert actual.keys() == expected.keys(), f'{path}: keys differ: {sorted(actual)} != {sorted(expected)}'
        for key in expected:
            assert_matches(actual[key], expected[key], f'{path}.{key}')
    elif isinstance(expected, list):
        assert isinstance(actual, list), f'{path}: expected list, got {type(actual).__name__}'
        assert len(actual) == len(expected), f'{path}: length {len(actual)} != {len(expected)}'
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_matches(a, e, f'{path}[{i}]')
    elif isinstance(expected, float) and not isinstance(actual, bool) and isinstance(actual, (int, float)):
        if math.isnan(expected):
            assert math.isnan(actual), f'{path}: expected NaN, got {actual}'
        else:
            assert math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=1e-15), f'{path}: {actual} != {expected}'
    else:
        assert actual == expected, f'{path}: {actual!r} != {expected!r}'


def normalize(value: Any) -> Any:
    '''Round-trip through JSON so freshly computed results have the same types as the stored fixture.'''
    return json.loads(json.dumps(value))


# ------------------------------------------------------------------------------------------------------------------
# Capture (legacy code only)
# ------------------------------------------------------------------------------------------------------------------

def capture_legacy(legacy_parent: pl.Path) -> Dict[str, Any]:
    '''Run every case through the legacy `spc` package found under `legacy_parent`.'''
    sys.path.insert(0, str(legacy_parent))
    # pylint: disable=import-error,import-outside-toplevel  # legacy layout exists only in the old checkout
    from spc.traces.p import PTrace
    from spc.traces.xmr import XMRTraces
    from spc.traces.xr import XRTraces
    from spc.traces.xs import XSTraces

    inputs = make_inputs()
    cases = chart_cases(inputs, XMRTraces, XRTraces, XSTraces, PTrace)
    charts = {name: snapshot_chart(factory) for name, factory in cases.items()}

    figures = {}
    for name, extra in FIGURE_CASES.items():
        chart = cases[name]()
        figures[name] = figure_dict(chart.to_plotly(**PLOT_KWARGS, **extra))

    return {'source_commit': '790f24a', 'inputs': inputs, 'charts': charts, 'figures': figures}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--legacy-parent', type=pl.Path, required=True,
                        help='directory containing the legacy `spc` package checkout')
    args = parser.parse_args()
    snapshot = capture_legacy(args.legacy_parent)
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(snapshot, separators=(',', ':')))
    print(f'wrote {FIXTURE_PATH} ({FIXTURE_PATH.stat().st_size / 1024:.0f} KiB)')
