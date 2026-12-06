'''Subgroup averages and standard deviations (X-bar/S) chart.'''
import math
from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Union

import numpy as np
import pandas as pd

from spc_core import factors
from spc_core.charts.averages import estimates, factor_per_size, subgroup_inputs, xbar_panel
from spc_core.charts.common import Baseline, baseline_mask
from spc_core.charts.panel import Panel
from spc_core.charts.subgroups import Labels, subgroup_summary
from spc_core.rules import weco_signals

SigmaMethod = Literal['mvlue', 'uwave', 'rmsdf']

#: Largest subgroup size in the shipped factor table; c4 beyond it comes from the gamma function directly.
_C4_TABLE_MAX = 200


@dataclass(frozen=True)
class XbarSResult:
    '''
    Subgroup averages (`xbar`) and standard deviations (`s`) panels, each subgroup's size, and the subgroups the limits
    came from.
    '''
    xbar: Panel
    s: Panel
    sizes: pd.Series
    baseline: pd.Series

    def to_frame(self) -> pd.DataFrame:
        '''
        One row per subgroup: xbar, xbar_cl, xbar_ucl, xbar_lcl, xbar_rule_<k>..., s, s_cl, s_ucl, s_lcl, s_rule_<k>...,
        n, baseline (subgroup used for limits) and any_signal (any rule on either panel).
        '''
        frame = self.xbar.to_frame().join(self.s.to_frame())
        frame['n'] = self.sizes
        frame['baseline'] = self.baseline
        frame['any_signal'] = self.xbar.signals.any(axis=1) | self.s.signals.any(axis=1)
        return frame


def _c4(n: int) -> float:
    '''c4 for any n >= 2: from the factor table where it has one, else sqrt(2/(n-1)) Gamma(n/2) / Gamma((n-1)/2).'''
    if n <= _C4_TABLE_MAX:
        return factors.get_c4(n)
    return math.sqrt(2 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


def _sigma_from_stds(stds: pd.Series, sizes: pd.Series, method: SigmaMethod) -> float:
    '''
    Process sigma from subgroup standard deviations (subgroups of one observation have none and are skipped):
        mvlue: s_i / c4(n_i) weighted by c4^2 / (1 - c4^2), the precision of each estimate, so larger subgroups count
               more (the default; qcc's "MVLUE-SD")
        uwave: the plain average of s_i / c4(n_i)                                       (qcc's "UWAVE-SD")
        rmsdf: the pooled standard deviation sqrt(sum((n_i - 1) s_i^2) / sum(n_i - 1)), divided by c4 of the pooled
               degrees of freedom + 1                                                    (qcc's "RMSDF")
    mvlue and uwave equal s-bar / c4 when all subgroups have the same size.
    '''
    usable = stds.notna()
    if not usable.any():
        raise ValueError('the baseline needs at least one subgroup of two or more observations to estimate sigma')
    s, n = stds[usable], sizes[usable]
    c4 = factor_per_size(_c4, n)
    if method == 'uwave':
        return float((s / c4).mean())
    if method == 'mvlue':
        weights = c4 ** 2 / (1 - c4 ** 2)
        return float((s / c4 * weights).sum() / weights.sum())
    if method == 'rmsdf':
        dof = n - 1
        return float(np.sqrt((dof * s ** 2).sum() / dof.sum()) / _c4(int(dof.sum()) + 1))
    raise ValueError(f"sigma_method must be 'mvlue', 'uwave' or 'rmsdf'; got {method!r}")


def _s_panel(s: pd.Series, n: pd.Series, sigma_hat: float, rules: Iterable[int]) -> Panel:
    # limits (c4 +/- 3 sqrt(1 - c4^2)) sigma-hat, lower clipped at 0: the same as B5 and B6 sigma-hat
    c4 = factor_per_size(_c4, n)
    s_center = c4 * sigma_hat
    sigma_s = np.sqrt(1 - c4 ** 2) * sigma_hat
    return Panel(
        name='s', values=s, center_line=s_center,
        ucl=s_center + 3 * sigma_s, lcl=(s_center - 3 * sigma_s).clip(lower=0.0), sigma=sigma_s,
        signals=weco_signals(s, s_center.to_numpy(), sigma_s.to_numpy(), rules=rules),
    )


def xbar_s(means: Union[pd.Series, Iterable[float]], stds: Union[pd.Series, Iterable[float]],
           sizes: Union[pd.Series, Iterable[int]], baseline: Baseline = None, *, center: Optional[float] = None,
           sigma: Optional[float] = None, sigma_method: SigmaMethod = 'mvlue',
           xbar_rules: Iterable[int] = (1, 2, 3, 4), s_rules: Iterable[int] = (1,)) -> XbarSResult:
    '''
    X-bar/S chart from per-subgroup summaries: each subgroup's mean, sample standard deviation (ddof=1) and size, one
    value per subgroup in order. A Series' index (e.g. dates, lot numbers) labels the subgroups in the result.

    From the baseline subgroups (default all):
        grand mean = size-weighted average of the means (= the mean of all baseline observations)
        sigma-hat  = from the standard deviations, each scaled by c4 for its size; by default weighted by the precision
                     of each estimate (sigma_method='mvlue'), or a plain average ('uwave', qcc's default), or pooled
                     ('rmsdf')
    Each subgroup i then gets limits for its own size n_i:
        X-bar: grand mean +/- 3 sigma-hat / sqrt(n_i)                          (= A3 * s-bar when sizes are equal)
        S:     center c4(n_i) sigma-hat, limits B5(n_i) and B6(n_i) sigma-hat   (= s-bar, B3 and B4 s-bar when equal)
    `center` and `sigma` replace the estimates ("standards given"), each independently. Only rule 1 is evaluated on
    the S panel by default: standard deviations are skewed, so the zone rules (2-4) do not apply cleanly.
    '''
    xbar, s, n = subgroup_inputs(means, stds, sizes, 'stds')
    grand_mean, sigma_hat, used = estimates(xbar, s, n, baseline_mask(baseline, len(n)), center=center, sigma=sigma,
                                            sigma_from=lambda stds, sizes: _sigma_from_stds(stds, sizes, sigma_method))
    return XbarSResult(xbar=xbar_panel(xbar, n, grand_mean, sigma_hat, xbar_rules),
                       s=_s_panel(s, n, sigma_hat, s_rules), sizes=n, baseline=pd.Series(used, index=n.index))


def xbar_s_from_values(values: Union[pd.Series, Iterable[float]], subgroups: Labels, baseline: Baseline = None,
                       **options) -> XbarSResult:
    '''
    X-bar/S chart from raw observations and a subgroup label for each. Subgroups appear in sorted label order;
    `baseline` refers to that order. Same result as xbar_s on the subgroup summaries; `options` are xbar_s's.
    '''
    summary = subgroup_summary(values, subgroups)
    return xbar_s(summary['mean'], summary['std'], summary['n'], baseline, **options)
