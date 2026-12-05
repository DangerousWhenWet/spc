from typing import Optional, List, Dict, Union

import numpy as np
import pandas as pd

from . import SPCTrace
import spc_core.factors as factors


class XMRTraces:
    def __init__(self, data:pd.Series, xaxis_proxy:Optional[pd.Series]=None):
        ANTIBIAS_D4 = factors.get_D4(n=2)
        ANTIBIAS_d2 = factors.get_d2(n=2)

        mr = data.diff().abs()
        mr_bar = mr.dropna().mean()
        self.mr = SPCTrace(
            data = mr,
            centerline = mr_bar,
            sigma = (ANTIBIAS_D4 * mr_bar - mr_bar)/3,
            name = 'mR'
        )
        self.x = SPCTrace(
            data = data,
            centerline = data.mean(),
            sigma = (3/ANTIBIAS_d2 * mr_bar)/3,
            name = 'X'
        )
        self.xaxis_proxy = xaxis_proxy
    
    @property
    def traces(self):
        return self.x, self.mr
