'''Proportion (p) chart.'''
import math
from typing import Optional

import numpy as np
import pandas as pd

from . import SPCTrace


class PTrace(SPCTrace):
    '''
    Proportion trace: per-subgroup mean of the boolean/0-1 `data_column`, grouped into subgroups by `grouper`.
    Subgroup size is inferred per subgroup unless `subgroup_size` is given.
    '''
    is_proportion = True

    def __init__(self, data:pd.DataFrame, data_column:str, grouper:str, *, subgroup_size:Optional[int]=None, reset_grouped_index:bool=False, xaxis_proxy:Optional[pd.Series]=None):
        allow_variable_subgroup_size = subgroup_size is None

        n = data.groupby(grouper).size() if allow_variable_subgroup_size else subgroup_size
        grouped_data = data.groupby(grouper)[data_column].mean()
        if reset_grouped_index:
            grouped_data.reset_index(drop=True, inplace=True)
        centerline = grouped_data.mean()
        sigma = np.sqrt((centerline * (1 - centerline)) / n) if allow_variable_subgroup_size else math.sqrt(centerline * (1 - centerline) / n)
        super().__init__(data=grouped_data, centerline=centerline, sigma=sigma, n=n)
        self.xaxis_proxy = xaxis_proxy

    @property
    def traces(self):
        '''The chart's single trace (this object), as a tuple for consistency with other charts.'''
        return (self,)
