'''Individuals and moving range (XmR, a.k.a. I-MR) chart.'''
from dataclasses import dataclass
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from spc_core import factors
from spc_core.charts.panel import Panel
from spc_core.rules import weco_signals

Baseline = Union[slice, Iterable[bool], None]


@dataclass(frozen=True)
class XmRResult:
    '''Individuals (`x`) and moving range (`mr`) panels, plus which points the limits were computed from.'''
    x: Panel
    mr: Panel
    baseline: pd.Series

    def to_frame(self) -> pd.DataFrame:
        '''
        One row per observation, indexed like the input: x, x_cl, x_ucl, x_lcl, x_rule_<k>..., mr, mr_cl, mr_ucl, mr_lcl,
        mr_rule_<k>..., baseline (point used for limits) and any_signal (any rule on either panel).
        '''
        frame = self.x.to_frame().join(self.mr.to_frame())
        frame['baseline'] = self.baseline
        frame['any_signal'] = self.x.signals.any(axis=1) | self.mr.signals.any(axis=1)
        return frame


def _baseline_mask(baseline: Baseline, n: int) -> np.ndarray:
    if baseline is None:
        return np.ones(n, dtype=bool)
    if isinstance(baseline, slice):
        mask = np.zeros(n, dtype=bool)
        mask[baseline] = True
        return mask
    mask = np.asarray(baseline, dtype=bool)
    if mask.shape != (n,):
        raise ValueError(f'baseline mask has shape {mask.shape}; expected ({n},) to match the values')
    return mask


def _known_value(name: str, value: Optional[float], positive: bool = False) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value) \
            or (positive and value <= 0):
        raise ValueError(f'{name} must be a finite {"positive " if positive else ""}number; got {value!r}')
    return float(value)


def _center_and_mr_bar(x: pd.Series, mr: pd.Series, in_baseline: np.ndarray, center: Optional[float],
                       sigma: Optional[float]):
    '''(x-bar, mR-bar, mask of the points actually used): known values where given, baseline estimates otherwise.'''
    previous_in_baseline = np.zeros_like(in_baseline)
    previous_in_baseline[1:] = in_baseline[:-1]
    x_bar = x[in_baseline].mean() if center is None else center
    mr_bar = mr[in_baseline & previous_in_baseline].mean() if sigma is None else factors.get_d2(2) * sigma
    if np.isnan(mr_bar):
        raise ValueError('the baseline needs at least two consecutive non-missing values to compute a moving range')
    if np.isnan(x_bar):
        raise ValueError('the baseline has no non-missing values to compute the center line from')
    used = in_baseline if center is None or sigma is None else np.zeros_like(in_baseline)
    return x_bar, mr_bar, used


def xmr(values: Union[pd.Series, Iterable[float]], baseline: Baseline = None, *,
        center: Optional[float] = None, sigma: Optional[float] = None,
        x_rules: Iterable[int] = (1, 2, 3, 4), mr_rules: Iterable[int] = (1,)) -> XmRResult:
    '''
    XmR chart for individual observations, in time order.

    Limits come from the points selected by `baseline` (a positional slice or boolean mask; default all points) and are
    applied to every point:
        X:  average of the baseline values, +/- E2 * mR-bar   (E2 = 3/d2 = 2.6587, tabled as 2.660)
        mR: average of the baseline moving ranges (mR-bar); UCL = D4 * mR-bar (3.268), LCL = D3 * mR-bar (0)
    A moving range counts toward mR-bar only when both of its points are in the baseline. Missing values (NaN) are
    skipped in the averages; the moving ranges next to them are missing too.

    Known values ("standards given"): `center` replaces the baseline average and `sigma` replaces the estimate from the
    moving ranges, each independently; mR-bar then becomes its expected value d2 * sigma, so the X limits are
    center +/- 3 sigma and the mR limits D2 * sigma and D1 * sigma (ASTM MNL7 notation). When both are given nothing
    is estimated, and `baseline` in the result is all False.

    `x_rules` and `mr_rules` select the WECO rules evaluated on each panel. Only rule 1 is evaluated on the mR panel by
    default: moving ranges are skewed and successive ones overlap, so the zone rules (2-4) are not meaningful there.
    '''
    x = pd.Series(values, dtype=float) if not isinstance(values, pd.Series) else values.astype(float)
    mr = x.diff().abs()
    x_bar, mr_bar, in_baseline = _center_and_mr_bar(x, mr, _baseline_mask(baseline, len(x)),
                                                    _known_value('center', center),
                                                    _known_value('sigma', sigma, positive=True))

    sigma_x = mr_bar / factors.get_d2(2)
    x_panel = Panel(
        name='x', values=x, center_line=x_bar,
        ucl=x_bar + factors.get_E2(2) * mr_bar, lcl=x_bar - factors.get_E2(2) * mr_bar, sigma=sigma_x,
        signals=weco_signals(x, x_bar, sigma_x, rules=x_rules),
    )
    sigma_mr = mr_bar * factors.get_d3(2) / factors.get_d2(2)
    mr_panel = Panel(
        name='mr', values=mr, center_line=mr_bar,
        ucl=factors.get_D4(2) * mr_bar, lcl=factors.get_D3(2) * mr_bar, sigma=sigma_mr,
        signals=weco_signals(mr, mr_bar, sigma_mr, rules=mr_rules),
    )
    return XmRResult(x=x_panel, mr=mr_panel, baseline=pd.Series(in_baseline, index=x.index))
