'''Proportion nonconforming (p) chart.'''
from dataclasses import dataclass
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from spc_core.charts.common import Baseline, baseline_mask, known_value
from spc_core.charts.panel import Panel
from spc_core.charts.subgroups import Labels, aligned, subgroup_summary
from spc_core.rules import weco_signals


@dataclass(frozen=True)
class PResult:
    '''The proportion panel (`p`), each subgroup's size, and which subgroups the center line was computed from.'''
    p: Panel
    sizes: pd.Series
    baseline: pd.Series

    def to_frame(self) -> pd.DataFrame:
        '''One row per subgroup: p, p_cl, p_ucl, p_lcl, p_rule_<k>..., n, baseline, any_signal.'''
        frame = self.p.to_frame()
        frame['n'] = self.sizes
        frame['baseline'] = self.baseline
        frame['any_signal'] = self.p.signals.any(axis=1)
        return frame


def _counts_and_sizes(nonconforming, sizes):
    '''(counts, sizes) as Series on one index (the counts' index, or positions), validated.'''
    if not isinstance(nonconforming, pd.Series):
        nonconforming = list(nonconforming)
    index = nonconforming.index if isinstance(nonconforming, pd.Series) else pd.RangeIndex(len(nonconforming))
    counts = aligned('nonconforming', nonconforming, index)
    n = aligned('sizes', sizes, index)
    if (n <= 0).any() or n.isna().any():
        raise ValueError('every subgroup size must be a positive number')
    if ((counts < 0) | (counts > n)).any():
        raise ValueError('nonconforming counts must be between 0 and the subgroup size')
    return counts, n


def p_chart(nonconforming: Union[pd.Series, Iterable[float]], sizes: Union[pd.Series, Iterable[int]],
            baseline: Baseline = None, *, p: Optional[float] = None, rules: Iterable[int] = (1, 2, 3, 4)) -> PResult:
    '''
    p chart from per-subgroup counts: `nonconforming` items out of `sizes` inspected, one value per subgroup in order.
    A Series' index (e.g. dates, lot numbers) labels the subgroups in the result.

    Center line: p-bar = total nonconforming / total inspected over the baseline subgroups (weighted by size, which
    differs from averaging the subgroup proportions when sizes vary), or the known proportion `p`. Each subgroup's
    limits are p-bar +/- 3 sqrt(p-bar (1 - p-bar) / n_i), clipped to [0, 1]; rule zones use the same per-subgroup sigma.
    '''
    counts, n = _counts_and_sizes(nonconforming, sizes)
    known = known_value('p', p)
    if known is not None and not 0 < known < 1:
        raise ValueError(f'p must be strictly between 0 and 1; got {known}')

    in_baseline = baseline_mask(baseline, len(n))
    present = in_baseline & counts.notna().to_numpy()
    if known is None:
        if not present.any():
            raise ValueError('the baseline has no subgroups with counts to compute the center line from')
        p_bar = float(counts[present].sum() / n[present].sum())
    else:
        p_bar = known
    sigma = np.sqrt(p_bar * (1 - p_bar) / n)
    proportions = counts / n
    panel = Panel(
        name='p', values=proportions, center_line=p_bar,
        ucl=(p_bar + 3 * sigma).clip(upper=1.0), lcl=(p_bar - 3 * sigma).clip(lower=0.0), sigma=sigma,
        signals=weco_signals(proportions, p_bar, sigma.to_numpy(), rules=rules),
    )
    used = in_baseline if known is None else np.zeros(len(n), dtype=bool)
    return PResult(p=panel, sizes=n, baseline=pd.Series(used, index=n.index))


def p_chart_from_flags(nonconforming: Union[pd.Series, Iterable[bool]], subgroups: Labels,
                       baseline: Baseline = None, *, p: Optional[float] = None,
                       rules: Iterable[int] = (1, 2, 3, 4)) -> PResult:
    '''
    p chart from raw pass/fail data: one True/False (nonconforming) flag per inspected item and its subgroup label.
    Subgroups appear in sorted label order; `baseline` refers to that order. Same result as p_chart on the counts.
    '''
    summary = subgroup_summary(nonconforming, subgroups)
    return p_chart(summary['nonconforming'], summary['n'], baseline, p=p, rules=rules)
