'''Control chart computations: each chart function returns panels with limits and rule signals, ready to plot or export.'''
from spc_core.charts.panel import Panel
from spc_core.charts.xmr import XmRResult, xmr

__all__ = ['Panel', 'XmRResult', 'xmr']
