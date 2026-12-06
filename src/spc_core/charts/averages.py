'''The parts the subgroup-average charts (X-bar/R, X-bar/S) share: inputs, the grand mean, and the X-bar panel.'''
from typing import Callable, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from spc_core.charts.common import known_value
from spc_core.charts.panel import Panel
from spc_core.charts.subgroups import aligned
from spc_core.rules import weco_signals


def factor_per_size(getter: Callable[[int], float], sizes: pd.Series) -> pd.Series:
    '''A control chart factor per subgroup size (NaN where it is undefined, i.e. n < 2).'''
    return sizes.map(lambda n: getter(int(n)) if n >= 2 else np.nan).astype(float)


def subgroup_inputs(means, spreads, sizes, spread_name: str) -> Tuple[pd.Series, pd.Series, pd.Series]:
    '''
    (means, spreads, sizes) as Series on one index (the means' index, or positions). The spread (range or standard
    deviation) of a single observation is missing.
    '''
    if not isinstance(means, pd.Series):
        means = list(means)
    index = means.index if isinstance(means, pd.Series) else pd.RangeIndex(len(means))
    xbar = aligned('means', means, index)
    n = aligned('sizes', sizes, index)
    if (n < 1).any() or n.isna().any():
        raise ValueError('every subgroup size must be at least 1')
    return xbar, aligned(spread_name, spreads, index).where(n >= 2), n


def grand_mean(xbar: pd.Series, n: pd.Series) -> float:
    '''Size-weighted average of the subgroup means (the mean of all their observations).'''
    present = xbar.notna()
    if not present.any():
        raise ValueError('the baseline has no subgroups with values to compute the center line from')
    return float((xbar[present] * n[present]).sum() / n[present].sum())


def estimates(xbar: pd.Series, spreads: pd.Series, n: pd.Series, in_baseline: np.ndarray, *,
              center: Optional[float], sigma: Optional[float],
              sigma_from: Callable[[pd.Series, pd.Series], float]) -> Tuple[float, float, np.ndarray]:
    '''
    (grand mean, sigma-hat, mask of the subgroups actually used): known values where given, otherwise estimated from
    the baseline subgroups, sigma-hat by `sigma_from(spreads, sizes)`.
    '''
    known_center, known_sigma = known_value('center', center), known_value('sigma', sigma, positive=True)
    mean = known_center if known_center is not None else grand_mean(xbar[in_baseline], n[in_baseline])
    sigma_hat = known_sigma if known_sigma is not None else sigma_from(spreads[in_baseline], n[in_baseline])
    used = in_baseline if known_center is None or known_sigma is None else np.zeros(len(n), dtype=bool)
    return mean, sigma_hat, used


def xbar_panel(xbar: pd.Series, n: pd.Series, center: float, sigma_hat: float, rules: Iterable[int]) -> Panel:
    '''Subgroup averages: limits center +/- 3 sigma-hat / sqrt(n_i), for each subgroup's own size.'''
    sigma_xbar = sigma_hat / np.sqrt(n)
    return Panel(
        name='xbar', values=xbar, center_line=center,
        ucl=center + 3 * sigma_xbar, lcl=center - 3 * sigma_xbar, sigma=sigma_xbar,
        signals=weco_signals(xbar, center, sigma_xbar.to_numpy(), rules=rules),
    )
