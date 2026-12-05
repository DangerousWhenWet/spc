'''
Western Electric (WECO) run rules, vectorized over a whole series.

A signal is flagged on the point that completes a qualifying pattern. Every point of the pattern's window must be present:
a window containing a missing value (NaN) never signals.

    Rule 1: one point beyond 3 sigma from the centerline.
    Rule 2: 2 of 3 consecutive points beyond 2 sigma, on the same side.
    Rule 3: 4 of 5 consecutive points beyond 1 sigma, on the same side.
    Rule 4: 8 consecutive points on the same side of the centerline.
'''
from typing import Iterable, List, Tuple, Union

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ArrayLike = Union[float, np.ndarray, pd.Series]

# rule: (window length, points required beyond the zone boundary, zone boundary in sigmas from the centerline)
WECO_RULES = {
    1: (1, 1, 3),
    2: (3, 2, 2),
    3: (5, 4, 1),
    4: (8, 8, 0),
}


def _windowed(mask: np.ndarray, window: int, reduce) -> np.ndarray:
    '''Apply `reduce(windows, axis=1)` over trailing windows; positions without a full window get 0/False.'''
    out = np.zeros(mask.shape, dtype=int if reduce is np.sum else bool)
    if len(mask) >= window:
        out[window - 1:] = reduce(sliding_window_view(mask, window), axis=1)
    return out


def weco_signals(values: ArrayLike, center_line: ArrayLike, sigma: ArrayLike,
                 rules: Iterable[int] = (1, 2, 3, 4)) -> pd.DataFrame:
    '''
    Boolean DataFrame with one `rule_<k>` column per requested rule, aligned to `values` (its index is kept if it is
    a Series). `center_line` and `sigma` may be scalars or arrays aligned to `values` (e.g. limits that vary with
    subgroup size).
    '''
    x = np.asarray(values, dtype=float)
    center = np.broadcast_to(np.asarray(center_line, dtype=float), x.shape)
    spread = np.broadcast_to(np.asarray(sigma, dtype=float), x.shape)
    return pd.DataFrame({f'rule_{rule}': _rule_flags(rule, x, center, spread) for rule in rules},
                        index=values.index if isinstance(values, pd.Series) else None)


def _rule_flags(rule: int, x: np.ndarray, center: np.ndarray, spread: np.ndarray) -> np.ndarray:
    window, required, sigmas = WECO_RULES[rule]
    above = x > center + sigmas * spread  # NaN compares False
    below = x < center - sigmas * spread
    complete = _windowed(~np.isnan(x), window, np.all)
    return complete & ((_windowed(above, window, np.sum) >= required) | (_windowed(below, window, np.sum) >= required))


def signal_spans(flags: ArrayLike, rule: int) -> List[Tuple[int, int]]:
    '''
    Merged (start, end) positional spans, inclusive, covering every window that produced a signal for `rule`.
    Useful for highlighting whole patterns rather than just the point that completed them.
    '''
    window = WECO_RULES[rule][0]
    spans: List[Tuple[int, int]] = []
    for end in np.flatnonzero(np.asarray(flags, dtype=bool)):
        start = max(0, end - window + 1)
        if spans and start <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], int(end))
        else:
            spans.append((int(start), int(end)))
    return spans
