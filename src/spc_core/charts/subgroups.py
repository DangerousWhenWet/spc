'''Per-subgroup summary statistics from raw observations, for the subgroup charts (X-bar/R, p).'''
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

Labels = Union[pd.Series, Iterable]


def subgroup_summary(values: Union[pd.Series, Iterable[float]], subgroups: Labels) -> pd.DataFrame:
    '''
    One row per subgroup, indexed by subgroup label in sorted order, with columns:
        n (non-missing observations), mean, range (max - min), std (sample standard deviation, ddof=1),
        nonconforming (count of True values; only meaningful when `values` are pass/fail flags).
    Missing values are ignored. `values` and `subgroups` are aligned by position.
    '''
    frame = pd.DataFrame({
        'value': np.asarray(values, dtype=float),
        'subgroup': np.asarray(subgroups.to_numpy() if isinstance(subgroups, pd.Series) else list(subgroups)),
    })
    if len(frame) == 0:
        raise ValueError('no observations to summarize')
    grouped = frame.groupby('subgroup', sort=True)['value']
    summary = pd.DataFrame({
        'n': grouped.count(),
        'mean': grouped.mean(),
        'range': grouped.max() - grouped.min(),
        'std': grouped.std(ddof=1),
        'nonconforming': grouped.sum(min_count=1),
    })
    summary.index.name = None
    return summary


def _as_series(values: Union[pd.Series, Iterable], index: Optional[pd.Index] = None) -> pd.Series:
    if isinstance(values, pd.Series):
        return values if index is None else pd.Series(values.to_numpy(), index=index)
    return pd.Series(np.asarray(list(values)), index=index)


def aligned(name: str, values: Union[pd.Series, Iterable], index: pd.Index, dtype=float) -> pd.Series:
    '''`values` as a Series on `index` (Series are used by position), checking the length matches.'''
    series = _as_series(values)
    if len(series) != len(index):
        raise ValueError(f'{name} has {len(series)} values; expected {len(index)} (one per subgroup)')
    return pd.Series(series.to_numpy(dtype=dtype), index=index)
