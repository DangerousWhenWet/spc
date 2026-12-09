'''Process capability: how the spread of a process compares with its specification limits.'''
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd

from spc_core.charts.xbar_r import XbarRResult
from spc_core.charts.xbar_s import XbarSResult
from spc_core.charts.xmr import XmRResult
from spc_core.stages import StagedResult

#: A chart result that capability can use: a chart of a measured value, with a process sigma.
VariablesResult = Union[XmRResult, XbarRResult, XbarSResult]


class Indices(NamedTuple):
    '''
    The capability indices for one mean and one sigma. `potential` is Cp (or Pp), `lower` and `upper` are the
    one-sided indices Cpl and Cpu (Ppl, Ppu), `k` is Cpk (Ppk), the smaller one-sided index. An index is None when a
    spec limit that it needs is missing.
    '''
    potential: Optional[float]
    lower: Optional[float]
    upper: Optional[float]
    k: Optional[float]


@dataclass(frozen=True)
class Capability:  # pylint: disable=too-many-instance-attributes  # a record of the indices
    '''
    Capability of a process, from a control chart and its spec limits.

    Cp, Cpl, Cpu and Cpk use the chart's center line and its sigma-hat: the variation within subgroups (or between
    neighbouring points on an XmR chart). Pp, Ppl, Ppu and Ppk use the mean and the standard deviation of all the
    measured values: the total variation. If the process is in control, the two sets are almost equal; if Ppk is much
    smaller than Cpk, the process moves between subgroups.

    `baseline_signals` is the number of points used for the limits that have a signal on either panel. Capability is
    meaningful only for a process in control, so a caller can show a warning when it is not zero.
    '''
    lsl: Optional[float]
    usl: Optional[float]
    center: float
    sigma_within: float
    cp: Optional[float]
    cpl: Optional[float]
    cpu: Optional[float]
    cpk: Optional[float]
    mean_overall: Optional[float]
    sigma_overall: Optional[float]
    pp: Optional[float]
    ppl: Optional[float]
    ppu: Optional[float]
    ppk: Optional[float]
    baseline_signals: int


def _spec_limit(name: str, value: Optional[float]) -> Optional[float]:
    '''A spec limit as a float, or None when missing (None or NaN).'''
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or np.isinf(value):
        raise ValueError(f'{name} must be a finite number or None; got {value!r}')
    return None if np.isnan(value) else float(value)


def _spec_limits(lsl: Optional[float], usl: Optional[float]):
    low, high = _spec_limit('lsl', lsl), _spec_limit('usl', usl)
    if low is None and high is None:
        raise ValueError('capability needs at least one spec limit (lsl or usl)')
    if low is not None and high is not None and low >= high:
        raise ValueError(f'lsl must be less than usl; got lsl={low}, usl={high}')
    return low, high


def capability_indices(center: float, sigma: float, lsl: Optional[float] = None,
                       usl: Optional[float] = None) -> Indices:
    '''
    The capability indices of a process with this center and sigma:
        Cp  = (USL - LSL) / 6 sigma
        Cpl = (center - LSL) / 3 sigma,  Cpu = (USL - center) / 3 sigma,  Cpk = min(Cpl, Cpu)
    With one spec limit only, Cp is None and Cpk is the one-sided index. Use the same function for Pp and Ppk, with the
    overall mean and standard deviation.
    '''
    low, high = _spec_limits(lsl, usl)
    if not np.isfinite(center) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f'center must be finite and sigma finite and positive; got center={center}, sigma={sigma}')
    lower = None if low is None else float((center - low) / (3 * sigma))
    upper = None if high is None else float((high - center) / (3 * sigma))
    potential = None if low is None or high is None else float((high - low) / (6 * sigma))
    k = min(side for side in (lower, upper) if side is not None)
    return Indices(potential, lower, upper, k)


def _within(result: VariablesResult):
    '''(center line, sigma-hat) of the chart: the X panel sigma is sigma-hat / sqrt(n) on the averages charts.'''
    if isinstance(result, XmRResult):
        return float(result.x.center_line), float(np.nanmean(np.asarray(result.x.sigma, dtype=float)))
    if isinstance(result, (XbarRResult, XbarSResult)):
        sigma = np.asarray(result.xbar.sigma, dtype=float) * np.sqrt(result.sizes.to_numpy(dtype=float))
        return float(result.xbar.center_line), float(np.nanmean(sigma))
    raise TypeError(f'capability needs an XmR, X-bar/R or X-bar/S chart result; got {type(result).__name__}')


def overall_from_summaries(means: Iterable[float], stds: Iterable[float],
                           sizes: Iterable[float]) -> Tuple[Optional[float], Optional[float]]:
    '''
    (mean, standard deviation) of all observations, exactly, from the subgroup means, standard deviations (n - 1) and
    sizes: the total sum of squares is the sum within the subgroups plus the sum between them. A subgroup of one
    observation may have a missing standard deviation. (None, None) when a standard deviation of a larger subgroup is
    missing, or when there are fewer than two observations. Use it with `capability_indices` for Pp and Ppk when only
    subgroup summaries are available.
    '''
    means, stds = np.asarray(list(means), dtype=float), np.asarray(list(stds), dtype=float)
    sizes = np.asarray(list(sizes), dtype=float)
    present = ~np.isnan(means)
    means, stds, sizes = means[present], np.where(sizes[present] < 2, 0.0, stds[present]), sizes[present]
    total = sizes.sum()
    if total < 2 or np.isnan(stds).any():
        return None, None
    mean = float((means * sizes).sum() / total)
    squares = ((sizes - 1) * stds ** 2).sum() + (sizes * (means - mean) ** 2).sum()
    return mean, float(np.sqrt(squares / (total - 1)))


def _overall(result: VariablesResult, values: Optional[Iterable[float]]):
    '''(mean, standard deviation) of all measured values, or (None, None) when the chart result cannot give them.'''
    if values is None and isinstance(result, XmRResult):
        values = result.x.values
    if values is not None:
        data = pd.Series(values, dtype=float).dropna()
        if len(data) < 2:
            return None, None
        return float(data.mean()), float(data.std(ddof=1))
    if isinstance(result, XbarSResult):
        return overall_from_summaries(result.xbar.values, result.s.values, result.sizes)
    return None, None


def capability(result: Union[VariablesResult, StagedResult], lsl: Optional[float] = None,
               usl: Optional[float] = None, *, values: Optional[Iterable[float]] = None) -> Capability:
    '''
    Capability of the process of a variables chart (`xmr`, `xbar_r`, `xbar_s` and their `_from_values` forms) against
    spec limits `lsl` and `usl`. One spec limit is enough: then only the one-sided indices (Cpk, Ppk) have values.
    A missing limit is None or NaN.

    Cp and Cpk use the chart's center line and sigma-hat, as qcc's `process.capability` does. Thus known values and
    the baseline of the chart apply. Pp and Ppk use the mean and standard deviation (n - 1) of all measured values:
    on an XmR chart the plotted values; on an X-bar/S chart they are calculated exactly from the subgroup means,
    standard deviations and sizes. An X-bar/R chart has no standard deviations, so Pp and Ppk need `values`, the
    individual observations (they also replace the values of the other charts when given).

    For a chart with stages (`by_stage`), the capability is that of the last stage: the current process. Then `values`
    are those of the last stage only.
    '''
    if isinstance(result, StagedResult):
        result = result.last
    low, high = _spec_limits(lsl, usl)
    center, sigma = _within(result)
    within = capability_indices(center, sigma, low, high)
    mean, std = _overall(result, values)
    overall = capability_indices(mean, std, low, high) if mean is not None and std else Indices(None, None, None, None)
    frame = result.to_frame()
    baseline_signals = int((frame['baseline'].astype(bool) & frame['any_signal'].astype(bool)).sum())
    return Capability(lsl=low, usl=high, center=center, sigma_within=sigma, cp=within.potential, cpl=within.lower,
                      cpu=within.upper, cpk=within.k, mean_overall=mean, sigma_overall=std, pp=overall.potential,
                      ppl=overall.lower, ppu=overall.upper, ppk=overall.k, baseline_signals=baseline_signals)
