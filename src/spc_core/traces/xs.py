from typing import Optional, List, Dict, Union

import numpy as np
import pandas as pd

from . import SPCTrace
import spc_core.factors as factors


class XSTraces:
    def __init__(self, data:pd.DataFrame, data_column:str, grouper:str, subgroup_size:Optional[int]=None, xaxis_proxy:Optional[pd.Series]=None, reset_grouped_index=False):
        allow_variable_subgroup_size = subgroup_size is None

        self.n = data.groupby(grouper).size() if allow_variable_subgroup_size else subgroup_size
        rational_subgroups = data.groupby(grouper)[data_column]
        s = rational_subgroups.std()
        s_bar = s.mean()
        antibias_B4 = self.n.apply(lambda n: float(factors.get_B4(n))) if allow_variable_subgroup_size else float(factors.get_B4(n=self.n))
        self.s = SPCTrace(
            data = s,
            centerline = s_bar,
            sigma = (antibias_B4 * s_bar - s_bar)/3,
            n = self.n,
        )

        x_bar = rational_subgroups.mean()
        grand_mean = x_bar.mean()
        antibias_A3 = self.n.apply(lambda n: float(factors.get_A3(n))) if allow_variable_subgroup_size else float(factors.get_A3(n=self.n))
        self.x = SPCTrace(
            data = x_bar,
            centerline = grand_mean,
            sigma = (antibias_A3 * s_bar)/3,
            n = self.n,
        )

        if reset_grouped_index:
            self.x.data.reset_index(drop=True, inplace=True)
            self.s.data.reset_index(drop=True, inplace=True)
            self.n.reset_index(drop=True, inplace=True)
        self.xaxis_proxy = xaxis_proxy


    @property
    def traces(self):
        return self.x, self.s
