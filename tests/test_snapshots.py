'''Replay the legacy snapshot inputs through the current code; results must match the pre-refactor code exactly.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json

import pytest

import _snapshot as snap
from spc_core.traces.p import PTrace
from spc_core.traces.xmr import XMRTraces
from spc_core.traces.xr import XRTraces
from spc_core.traces.xs import XSTraces


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())
CASES = snap.chart_cases(FIXTURE['inputs'], XMRTraces, XRTraces, XSTraces, PTrace)


def test_inputs_are_reproducible():
    assert snap.normalize(snap.make_inputs()) == FIXTURE['inputs']


@pytest.mark.parametrize('case', sorted(FIXTURE['charts']))
def test_chart_matches_legacy(case):
    actual = snap.normalize(snap.snapshot_chart(CASES[case]))
    snap.assert_matches(actual, FIXTURE['charts'][case])


@pytest.mark.parametrize('case', sorted(FIXTURE['figures']))
def test_plotly_figure_matches_legacy(case):
    chart = CASES[case]()
    figure = chart.to_plotly(**snap.PLOT_KWARGS, **snap.FIGURE_CASES[case])
    snap.assert_matches(snap.normalize(snap.figure_dict(figure)), FIXTURE['figures'][case])
