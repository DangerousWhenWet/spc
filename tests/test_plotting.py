'''Plotting backends: figures match the legacy `to_plotly()` output, and missing extras fail with a helpful message.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import importlib
import json
import sys

import pytest

import _snapshot as snap
from spc_core.traces.p import PTrace
from spc_core.charts import xmr
from spc_core.traces.xr import XRTraces
from spc_core.traces.xs import XSTraces


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())
CASES = snap.chart_cases(FIXTURE['inputs'], None, XRTraces, XSTraces, PTrace)


@pytest.mark.parametrize('case', sorted(set(FIXTURE['figures']) & set(CASES)))
def test_plotly_figure_matches_legacy(case):
    pytest.importorskip('plotly')
    plotly_backend = importlib.import_module('spc_core.plotting.plotly')
    plotter = {
        'xmr': plotly_backend.plot_xmr, 'xr': plotly_backend.plot_xr,
        'xs': plotly_backend.plot_xs, 'p': plotly_backend.plot_p,
    }[case.split('_')[0]]
    figure = plotter(CASES[case](), **snap.PLOT_KWARGS, **snap.FIGURE_CASES[case])
    snap.assert_matches(snap.normalize(snap.figure_dict(figure)), FIXTURE['figures'][case])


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
    draw_spc_matplotlib(ax, CASES['xr_fixed']().x)  # legacy traces still supported (scalar limits only)
    plt.close(fig)


@pytest.mark.parametrize('backend, extra', [('plotly', 'plotly'), ('matplotlib', 'matplotlib')])
def test_missing_extra_raises_helpful_import_error(monkeypatch, backend, extra):
    monkeypatch.delitem(sys.modules, f'spc_core.plotting.{backend}', raising=False)
    # a None entry makes `import <name>` raise ImportError; block already-loaded submodules too
    for name in [extra] + [name for name in sys.modules if name.startswith(f'{extra}.')]:
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=rf"spc-core\[{extra}\]"):
        importlib.import_module(f'spc_core.plotting.{backend}')
