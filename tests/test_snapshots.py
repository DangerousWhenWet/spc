'''Replay the legacy snapshot inputs through the current code; results must match the pre-refactor code exactly.'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json

import pytest

import _snapshot as snap
from spc_core.traces.p import PTrace
from spc_core.traces.xr import XRTraces
from spc_core.traces.xs import XSTraces


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())
CASES = snap.chart_cases(FIXTURE['inputs'], None, XRTraces, XSTraces, PTrace)  # legacy XmR: see test_xmr.py


def test_inputs_are_reproducible():
    assert snap.normalize(snap.make_inputs()) == FIXTURE['inputs']


@pytest.mark.parametrize('case', sorted(CASES))
def test_chart_matches_legacy(case):
    actual = snap.normalize(snap.snapshot_chart(CASES[case]))
    snap.assert_matches(actual, FIXTURE['charts'][case])
