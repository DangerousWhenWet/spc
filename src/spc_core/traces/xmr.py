'''Individuals and moving range (XmR, a.k.a. I-MR) chart.'''
from typing import Optional

import pandas as pd

from spc_core import factors
from . import SPCTrace


class XMRTraces:
    '''
    X and mR traces for a series of individual observations, with limits from the average moving range
    (moving ranges of span 2, hence the n=2 factors).
    '''
    def __init__(self, data:pd.Series, xaxis_proxy:Optional[pd.Series]=None):
        antibias_D4 = factors.get_D4(n=2)
        antibias_d2 = factors.get_d2(n=2)

        mr = data.diff().abs()
        mr_bar = mr.dropna().mean()
        self.mr = SPCTrace(
            data = mr,
            centerline = mr_bar,
            sigma = (antibias_D4 * mr_bar - mr_bar)/3,
            name = 'mR'
        )
        self.x = SPCTrace(
            data = data,
            centerline = data.mean(),
            sigma = (3/antibias_d2 * mr_bar)/3,
            name = 'X'
        )
        self.xaxis_proxy = xaxis_proxy
    
    @property
    def traces(self):
        '''The chart's traces, top panel first.'''
        return self.x, self.mr
