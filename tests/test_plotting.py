'''Plotting backends: figures match the legacy `to_plotly()` output where the math did not change, and missing extras
fail with a helpful message.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import importlib
import json
import sys

import pandas as pd
import pytest

import _snapshot as snap
from spc_core.charts import p_chart_from_flags, xbar_r_from_values, xbar_s_from_values, xmr


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())


def test_plotly_xmr_figure_matches_legacy_except_mr_zone_rule_highlights():
    pytest.importorskip('plotly')
    plotly_backend = importlib.import_module('spc_core.plotting.plotly')
    result = xmr(snap.xmr_series(FIXTURE['inputs']['xmr_shift']))
    figure = snap.normalize(snap.figure_dict(
        plotly_backend.plot_xmr(result, **snap.PLOT_KWARGS, **snap.FIGURE_CASES['xmr_shift'])))
    legacy = FIXTURE['figures']['xmr_shift']
    # by design the mR panel only evaluates rule 1 now, so legacy's mR rule 2-4 highlights (lines on y2) disappear
    legacy_without_mr_zone_rules = [trace for trace in legacy['data']
                                    if not (trace['yaxis'] == 'y2' and trace['mode'] == 'lines')]
    assert len(legacy_without_mr_zone_rules) == len(legacy['data']) - 1
    snap.assert_matches(figure['data'], legacy_without_mr_zone_rules)
    snap.assert_matches(figure['layout'], legacy['layout'])


def _plotly():
    pytest.importorskip('plotly')
    return importlib.import_module('spc_core.plotting.plotly')


def _limit_traces(figure):
    '''Step-line limit traces (drawn when limits vary) and labelled horizontal limit lines (when they do not).'''
    steps = [trace for trace in figure.data if trace.line.shape == 'hvh']
    labels = [annotation.text for annotation in figure.layout.annotations]
    return steps, labels


def test_plotly_xbar_r_draws_varying_limits_as_steps_and_constant_limits_as_labelled_lines():
    plotly_backend = _plotly()
    variable = pd.DataFrame(FIXTURE['inputs']['subgroups_variable']['rows'])
    steps, _ = _limit_traces(plotly_backend.plot_xr(xbar_r_from_values(variable['value'], variable['group'])))
    assert len(steps) == 5  # UCL and LCL on the X-bar panel; UCL, LCL and the center line (d2 * sigma) on R
    fixed = pd.DataFrame(FIXTURE['inputs']['subgroups_fixed']['rows'])
    steps, labels = _limit_traces(plotly_backend.plot_xr(xbar_r_from_values(fixed['value'], fixed['group'])))
    assert not steps
    assert sum(label.startswith('UCL') for label in labels) == 2


def test_plotly_xbar_s_draws_varying_limits_as_steps_and_constant_limits_as_labelled_lines():
    plotly_backend = _plotly()
    variable = pd.DataFrame(FIXTURE['inputs']['subgroups_variable']['rows'])
    figure = plotly_backend.plot_xs(xbar_s_from_values(variable['value'], variable['group']))
    steps, _ = _limit_traces(figure)
    assert len(steps) == 5  # UCL and LCL on the X-bar panel; UCL, LCL and the center line (c4 * sigma) on S
    assert '<b>S</b>' in figure.layout.yaxis3.title.text
    fixed = pd.DataFrame(FIXTURE['inputs']['subgroups_fixed']['rows'])
    steps, labels = _limit_traces(plotly_backend.plot_xs(xbar_s_from_values(fixed['value'], fixed['group'])))
    assert not steps
    assert sum(label.startswith('UCL') for label in labels) == 2


def test_plotly_p_chart():
    plotly_backend = _plotly()
    rows = pd.DataFrame(FIXTURE['inputs']['proportions_variable']['rows'])
    figure = plotly_backend.plot_p(p_chart_from_flags(~rows['passed'], rows['group']), yaxis_title='Out of spec')
    steps, labels = _limit_traces(figure)
    assert len(steps) == 2
    assert any(label.startswith('Average') and label.endswith('%') for label in labels)  # p center shown as percent


def test_matplotlib_draws_zones_and_data():
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt  # pylint: disable=import-outside-toplevel  # backend must be chosen first
    from spc_core.plotting.matplotlib import draw_spc_matplotlib  # pylint: disable=import-outside-toplevel

    fig, ax = plt.subplots()
    result = xmr(snap.xmr_series(FIXTURE['inputs']['xmr_shift']))
    draw_spc_matplotlib(ax, result.x, y_label='X')
    assert len(ax.get_lines()) == 1 + 7  # data line + upper/lower boundaries of zones A, B, C + centerline
    assert ax.get_ylabel() == 'X'
    draw_spc_matplotlib(ax, result.mr)
    zone_a_high, zone_a_low = ax.get_lines()[-8:-6]  # lines are drawn zone by zone (high, low), then the data
    assert (zone_a_high.get_ydata()[0], zone_a_low.get_ydata()[0]) == (result.mr.ucl, 0)  # zone A = control limits
    rows = pd.DataFrame(FIXTURE['inputs']['subgroups_variable']['rows'])
    before = len(ax.get_lines())
    draw_spc_matplotlib(ax, xbar_r_from_values(rows['value'], rows['group']).xbar)  # limits vary with subgroup size
    zone_a_high = ax.get_lines()[before]
    assert len(set(zone_a_high.get_ydata())) > 1  # drawn as a step line, not one horizontal line
    plt.close(fig)


@pytest.mark.parametrize('backend, extra', [('plotly', 'plotly'), ('matplotlib', 'matplotlib')])
def test_missing_extra_raises_helpful_import_error(monkeypatch, backend, extra):
    monkeypatch.delitem(sys.modules, f'spc_core.plotting.{backend}', raising=False)
    # a None entry makes `import <name>` raise ImportError; block already-loaded submodules too
    for name in [extra] + [name for name in sys.modules if name.startswith(f'{extra}.')]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=rf"spc-core\[{extra}\]"):
        importlib.import_module(f'spc_core.plotting.{backend}')
