'''Subgroup averages and ranges (X-bar/R) chart.'''
from typing import Iterable, Optional

import pandas as pd

from spc_core import factors
from . import SPCTrace


class XRTraces:
    '''
    X-bar and R traces for observations in `data_column`, grouped into rational subgroups by `grouper`.
    Subgroup size is inferred per subgroup unless `subgroup_size` is given; `groups_for_limits` (requires a fixed
    `subgroup_size`) restricts which subgroups the limits are computed from.
    '''
    def __init__(self, data:pd.DataFrame, data_column:str, grouper:str, *, subgroup_size:Optional[int]=None, xaxis_proxy:Optional[pd.Series]=None, reset_grouped_index=False, groups_for_limits:Optional[Iterable[str]] = None):
        allow_variable_subgroup_size = subgroup_size is None and groups_for_limits is None
        if groups_for_limits is not None and subgroup_size is None:
            raise ValueError("If you want to use groups_for_limits, you must specify a fixed subgroup_size.")

        self.n = data.groupby(grouper).size() if allow_variable_subgroup_size else subgroup_size
        rational_subgroups = data.groupby(grouper)[data_column]
        r = rational_subgroups.max() - rational_subgroups.min()
        r_bar = r.mean() if groups_for_limits is None else r[groups_for_limits].mean()
        antibias_D4 = self.n.apply(factors.get_D4) if allow_variable_subgroup_size else factors.get_D4(n=self.n)
        self.r = SPCTrace(
            data = r,
            centerline = r_bar,
            sigma = (antibias_D4 * r_bar - r_bar)/3,
            n = self.n,
        )

        x_bar = rational_subgroups.mean()
        antibias_A2 = self.n.apply(factors.get_A2) if allow_variable_subgroup_size else factors.get_A2(n=self.n)
        self.x = SPCTrace(
            data = x_bar,
            centerline = x_bar.mean(),
            sigma = (antibias_A2 * r_bar)/3,
            n = self.n,
        )

        if reset_grouped_index:
            self.x.data.reset_index(drop=True, inplace=True)
            self.r.data.reset_index(drop=True, inplace=True)
            self.n.reset_index(drop=True, inplace=True)
        self.xaxis_proxy = xaxis_proxy


    @property
    def traces(self):
        '''The chart's traces, top panel first.'''
        return self.x, self.r
