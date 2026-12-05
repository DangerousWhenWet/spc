'''
Factor values checked against external references and independent derivations -- never against factors.py's own formulas.

Sources:
    [NIST-1] NIST/SEMATECH e-Handbook of Statistical Methods, 6.3.2.1 "Shewhart X-bar and R and S Control Charts",
             table of A2, D3, D4 for n = 2..10. https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc321.htm
    [NIST-2] Ibid., 6.3.2.2 "Individuals Control Charts", flow-rate worked example.
             https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc322.htm
    [ASTM]   ASTM MNL7, Manual on Presentation of Data and Control Chart Analysis, Chapter 3, Supplement 3.A:
             definitions of the A, B, D, E factor families in terms of d2, d3 and c4.
    Closed forms: d2(2) = 2/sqrt(pi), d2(3) = 3/sqrt(pi), d3(2) = sqrt(2 - 4/pi) (range of two normals is |N(0, 2)|);
             c4(n) = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2).
    Independent integrals: d2 and d3 from the density of the sample maximum / joint density of (min, max) of n standard
             normals -- a different formulation from the CDF-based integrals factors.py uses.
'''
# pylint: disable=missing-function-docstring  # test names are the documentation
import math

import pandas as pd
import pytest

from spc_core import factors
from spc_core.traces.xmr import XMRTraces


N_TABLE = range(2, 201)  # shipped lookup table coverage


def _pdf(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def _cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


# ---------------------------------------------------------------------------------------------------------------------
# [NIST-1] published X-bar/R factors
# ---------------------------------------------------------------------------------------------------------------------

NIST_XBAR_R = {  # n: (A2, D3, D4)
    2: (1.880, 0, 3.267), 3: (1.023, 0, 2.575), 4: (0.729, 0, 2.282), 5: (0.577, 0, 2.115), 6: (0.483, 0, 2.004),
    7: (0.419, 0.076, 1.924), 8: (0.373, 0.136, 1.864), 9: (0.337, 0.184, 1.816), 10: (0.308, 0.223, 1.777),
}
# Published tables disagree in the last digit where the exact value sits on a rounding boundary.
NIST_LAST_DIGIT_EXCEPTIONS = {
    ('D4', 5): 'exact 2.114499 rounds to 2.114 (as printed by Montgomery); NIST prints 2.115',
}


@pytest.mark.parametrize('n', sorted(NIST_XBAR_R))
def test_nist_xbar_r_table(n):
    for symbol, published in zip(('A2', 'D3', 'D4'), NIST_XBAR_R[n]):
        ours = getattr(factors, f'get_{symbol}')(n)
        tolerance = 0.001 if (symbol, n) in NIST_LAST_DIGIT_EXCEPTIONS else 0.0005
        assert abs(ours - published) <= tolerance + 1e-12, f'{symbol}(n={n}) = {ours:.6f}, NIST {published}'


# ---------------------------------------------------------------------------------------------------------------------
# [NIST-2] individuals chart worked example
# ---------------------------------------------------------------------------------------------------------------------

NIST_FLOW_RATE = [49.6, 47.6, 49.9, 51.3, 47.8, 51.2, 52.6, 52.4, 53.6, 52.1]


def test_nist_individuals_example():
    xmr = XMRTraces(pd.Series(NIST_FLOW_RATE))
    x_bar, mr_bar = xmr.x.centerline, xmr.mr.centerline
    assert round(x_bar, 2) == 50.81
    assert round(mr_bar, 4) == 1.8778
    # NIST rounds d2(2) to 1.128; with that rounding our x-bar and mR-bar reproduce its limits to every printed digit
    assert round(x_bar + 3 * mr_bar / 1.128, 4) == 55.8041
    assert round(x_bar - 3 * mr_bar / 1.128, 4) == 45.8159
    # ...and the library's limits use the exact d2(2)
    lcl, ucl = xmr.x.get_zone('a')
    assert ucl == pytest.approx(x_bar + 3 * mr_bar / (2 / math.sqrt(math.pi)), rel=1e-12)
    assert lcl == pytest.approx(x_bar - 3 * mr_bar / (2 / math.sqrt(math.pi)), rel=1e-12)
    assert not xmr.x.get_weco_rule1_events().any()  # NIST: "the process is in control"


# ---------------------------------------------------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------------------------------------------------

def test_d2_d3_closed_forms():
    assert factors.get_d2(2) == pytest.approx(2 / math.sqrt(math.pi), rel=1e-14)
    assert factors.get_d2(3) == pytest.approx(3 / math.sqrt(math.pi), rel=1e-14)
    assert factors.get_d3(2) == pytest.approx(math.sqrt(2 - 4 / math.pi), rel=1e-9)


def test_c4_gamma_closed_form():
    for n in N_TABLE:
        expected = math.sqrt(2 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))
        assert factors.get_c4(n) == pytest.approx(expected, rel=1e-12), f'c4(n={n})'


# ---------------------------------------------------------------------------------------------------------------------
# Independent integrals (order statistics of n standard normals)
# ---------------------------------------------------------------------------------------------------------------------

def _independent_d2(n):
    '''d2 = E[range] = 2 E[max], with E[max] = n * integral of x phi(x) Phi(x)^(n-1).'''
    quad = pytest.importorskip('scipy.integrate').quad
    return 2 * n * quad(lambda x: x * _pdf(x) * _cdf(x) ** (n - 1), -12, 12, epsabs=1e-13, epsrel=1e-13, limit=500)[0]


def _independent_d3(n):
    '''d3 = sd[range], with E[range^2] from the joint density of (min, max): n(n-1) phi(x) phi(y) (Phi(y) - Phi(x))^(n-2).'''
    dblquad = pytest.importorskip('scipy.integrate').dblquad
    e_r2 = dblquad(lambda y, x: (y - x) ** 2 * n * (n - 1) * _pdf(x) * _pdf(y) * (_cdf(y) - _cdf(x)) ** (n - 2),
                   -10, 10, lambda x: x, lambda x: 10, epsabs=1e-12, epsrel=1e-12)[0]
    return math.sqrt(e_r2 - _independent_d2(n) ** 2)


def test_d2_matches_independent_integral_for_every_tabulated_n():
    mismatches = [n for n in N_TABLE if factors.get_d2(n) != pytest.approx(_independent_d2(n), rel=1e-12)]
    assert not mismatches


@pytest.mark.parametrize('n', [2, 3, 4, 5, 6, 7, 10, 15, 25, 50, 100, 200])
def test_d3_matches_independent_integral(n):
    # the shipped table's d3 is limited to ~1e-9 relative by the integration tolerance used when it was generated
    assert factors.get_d3(n) == pytest.approx(_independent_d3(n), rel=1e-8)


# ---------------------------------------------------------------------------------------------------------------------
# [ASTM] definitions of the derived factors, applied to the table's own d2, d3, c4
# ---------------------------------------------------------------------------------------------------------------------

def _c4_terms(n):
    c4 = factors.get_c4(n)
    return c4, math.sqrt(1 - c4 ** 2)


DEFINITIONS = {
    'A': lambda n: 3 / math.sqrt(n),
    'A2': lambda n: 3 / (factors.get_d2(n) * math.sqrt(n)),
    'A3': lambda n: 3 / (factors.get_c4(n) * math.sqrt(n)),
    'B3': lambda n: max(0.0, 1 - 3 * _c4_terms(n)[1] / _c4_terms(n)[0]),
    'B4': lambda n: 1 + 3 * _c4_terms(n)[1] / _c4_terms(n)[0],
    'B5': lambda n: max(0.0, _c4_terms(n)[0] - 3 * _c4_terms(n)[1]),
    'B6': lambda n: _c4_terms(n)[0] + 3 * _c4_terms(n)[1],
    'D1': lambda n: max(0.0, factors.get_d2(n) - 3 * factors.get_d3(n)),
    'D2': lambda n: factors.get_d2(n) + 3 * factors.get_d3(n),
    'D3': lambda n: max(0.0, 1 - 3 * factors.get_d3(n) / factors.get_d2(n)),
    'D4': lambda n: 1 + 3 * factors.get_d3(n) / factors.get_d2(n),
    'E2': lambda n: 3 / factors.get_d2(n),  # individuals limits from moving ranges: 2.660 at n=2
    'E3': lambda n: 3 / factors.get_c4(n),
}
KNOWN_BUGS = {
    'E2': 'E2 and E3 formulas are swapped (E2 computed as 3/c4)',
    'E3': 'E2 and E3 formulas are swapped (E3 computed as 3/d2)',
}


@pytest.mark.parametrize('symbol', [
    pytest.param(symbol, marks=pytest.mark.xfail(reason=KNOWN_BUGS[symbol], strict=True)) if symbol in KNOWN_BUGS
    else symbol
    for symbol in DEFINITIONS
])
def test_derived_factor_matches_definition_for_every_tabulated_n(symbol):
    getter = getattr(factors, f'get_{symbol}')
    mismatches = {n: (getter(n), DEFINITIONS[symbol](n)) for n in N_TABLE
                  if getter(n) != pytest.approx(DEFINITIONS[symbol](n), rel=1e-12, abs=1e-15)}
    assert not mismatches, f'{len(mismatches)} mismatches, first: {next(iter(mismatches.items()))}'
