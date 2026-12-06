'''Subgroup averages and ranges (X-bar/R) chart.'''
from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Union

import pandas as pd

from spc_core import factors
from spc_core.charts.averages import estimates, factor_per_size, subgroup_inputs, xbar_panel
from spc_core.charts.common import Baseline, baseline_mask
from spc_core.charts.panel import Panel
from spc_core.charts.subgroups import Labels, subgroup_summary
from spc_core.rules import weco_signals

SigmaMethod = Literal['uwave', 'mvlue']


@dataclass(frozen=True)
class XbarRResult:
    '''Subgroup averages (`xbar`) and ranges (`r`) panels, each subgroup's size, and the subgroups the limits came from.'''
    xbar: Panel
    r: Panel
    sizes: pd.Series
    baseline: pd.Series

    def to_frame(self) -> pd.DataFrame:
        '''
        One row per subgroup: xbar, xbar_cl, xbar_ucl, xbar_lcl, xbar_rule_<k>..., r, r_cl, r_ucl, r_lcl, r_rule_<k>...,
        n, baseline (subgroup used for limits) and any_signal (any rule on either panel).
        '''
        frame = self.xbar.to_frame().join(self.r.to_frame())
        frame['n'] = self.sizes
        frame['baseline'] = self.baseline
        frame['any_signal'] = self.xbar.signals.any(axis=1) | self.r.signals.any(axis=1)
        return frame


def _sigma_from_ranges(ranges: pd.Series, sizes: pd.Series, method: SigmaMethod) -> float:
    '''
    Process sigma from subgroup ranges, each scaled by d2 for its own size:
        mvlue: weighted by (d2(n_i) / d3(n_i))^2, the precision of each estimate, so larger subgroups count more
               (the default; qcc's "MVLUE-R")
        uwave: the plain average of R_i / d2(n_i)                      (qcc's default, "UWAVE-R")
    Both equal R-bar / d2 when all subgroups have the same size.
    '''
    d2 = factor_per_size(factors.get_d2, sizes)
    per_subgroup = ranges / d2
    usable = per_subgroup.notna()
    if not usable.any():
        raise ValueError('the baseline needs at least one subgroup of two or more observations to estimate sigma')
    if method == 'uwave':
        return float(per_subgroup[usable].mean())
    if method == 'mvlue':
        weights = (d2 / factor_per_size(factors.get_d3, sizes)) ** 2
        return float((per_subgroup[usable] * weights[usable]).sum() / weights[usable].sum())
    raise ValueError(f"sigma_method must be 'uwave' or 'mvlue'; got {method!r}")


def _r_panel(r: pd.Series, n: pd.Series, sigma_hat: float, rules: Iterable[int]) -> Panel:
    # limits (d2 +/- 3 d3) sigma-hat, lower clipped at 0: the same as D2 and D1 sigma-hat, written from d2 and d3
    r_center = factor_per_size(factors.get_d2, n) * sigma_hat
    sigma_r = factor_per_size(factors.get_d3, n) * sigma_hat
    return Panel(
        name='r', values=r, center_line=r_center,
        ucl=r_center + 3 * sigma_r, lcl=(r_center - 3 * sigma_r).clip(lower=0.0), sigma=sigma_r,
        signals=weco_signals(r, r_center.to_numpy(), sigma_r.to_numpy(), rules=rules),
    )


def xbar_r(means: Union[pd.Series, Iterable[float]], ranges: Union[pd.Series, Iterable[float]],
           sizes: Union[pd.Series, Iterable[int]], baseline: Baseline = None, *, center: Optional[float] = None,
           sigma: Optional[float] = None, sigma_method: SigmaMethod = 'mvlue',
           xbar_rules: Iterable[int] = (1, 2, 3, 4), r_rules: Iterable[int] = (1,)) -> XbarRResult:
    '''
    X-bar/R chart from per-subgroup summaries: each subgroup's mean, range and size, one value per subgroup in order.
    A Series' index (e.g. dates, lot numbers) labels the subgroups in the result.

    From the baseline subgroups (default all):
        grand mean = size-weighted average of the means (= the mean of all baseline observations)
        sigma-hat  = from the ranges, each scaled by d2 for its size; by default weighted by the precision of each
                     estimate (sigma_method='mvlue'), or a plain average ('uwave', qcc's default)
    Each subgroup i then gets limits for its own size n_i:
        X-bar: grand mean +/- 3 sigma-hat / sqrt(n_i)                        (= A2 * R-bar when sizes are equal)
        R:     center d2(n_i) sigma-hat, limits D1(n_i) and D2(n_i) sigma-hat (= R-bar, D3 and D4 R-bar when equal)
    `center` and `sigma` replace the estimates ("standards given"), each independently. Only rule 1 is evaluated on
    the R panel by default: ranges are skewed, so the zone rules (2-4) do not apply cleanly.
    '''
    xbar, r, n = subgroup_inputs(means, ranges, sizes, 'ranges')
    grand_mean, sigma_hat, used = estimates(xbar, r, n, baseline_mask(baseline, len(n)), center=center, sigma=sigma,
                                            sigma_from=lambda ranges, sizes: _sigma_from_ranges(ranges, sizes,
                                                                                                 sigma_method))
    return XbarRResult(xbar=xbar_panel(xbar, n, grand_mean, sigma_hat, xbar_rules),
                       r=_r_panel(r, n, sigma_hat, r_rules), sizes=n, baseline=pd.Series(used, index=n.index))


def xbar_r_from_values(values: Union[pd.Series, Iterable[float]], subgroups: Labels, baseline: Baseline = None,
                       **options) -> XbarRResult:
    '''
    X-bar/R chart from raw observations and a subgroup label for each. Subgroups appear in sorted label order;
    `baseline` refers to that order. Same result as xbar_r on the subgroup summaries; `options` are xbar_r's.
    '''
    summary = subgroup_summary(values, subgroups)
    return xbar_r(summary['mean'], summary['range'], summary['n'], baseline, **options)
