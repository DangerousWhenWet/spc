from typing import Optional, List, Dict, Union, Iterable

import numpy as np
import pandas as pd

from . import SPCTrace
import spc_core.factors as factors


class XRTraces: 
    def __init__(self, data:pd.DataFrame, data_column:str, grouper:str, subgroup_size:Optional[int]=None, xaxis_proxy:Optional[pd.Series]=None, reset_grouped_index=False, groups_for_limits:Optional[Iterable[str]] = None):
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
        grand_mean = x_bar.mean()
        antibias_A2 = self.n.apply(factors.get_A2) if allow_variable_subgroup_size else factors.get_A2(n=self.n)
        self.x = SPCTrace(
            data = x_bar,
            centerline = grand_mean,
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
        return self.x, self.r
