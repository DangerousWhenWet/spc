'''The legacy snapshot inputs are reproducible (the charts' comparisons with the legacy results use them).'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import json

import _snapshot as snap


FIXTURE = json.loads(snap.FIXTURE_PATH.read_text())


def test_inputs_are_reproducible():
    assert snap.normalize(snap.make_inputs()) == FIXTURE['inputs']
