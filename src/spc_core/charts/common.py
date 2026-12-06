'''Helpers shared by the chart functions: which points set the limits, and validation of known values.'''
from typing import Iterable, Optional, Union

import numpy as np

#: Which points the limits are computed from: a positional slice, a boolean mask, or None for all points.
Baseline = Union[slice, Iterable[bool], None]


def baseline_mask(baseline: Baseline, n: int) -> np.ndarray:
    '''Boolean mask of the n points selected by `baseline` (all points when it is None).'''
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


def known_value(name: str, value: Optional[float], positive: bool = False) -> Optional[float]:
    '''A validated known ("standards given") value as a float, or None when not given.'''
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value) \
            or (positive and value <= 0):
        raise ValueError(f'{name} must be a finite {"positive " if positive else ""}number; got {value!r}')
    return float(value)
