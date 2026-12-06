'''Control chart computations: each chart function returns panels with limits and rule signals, ready to plot or export.'''
from spc_core.charts.p import PResult, p_chart, p_chart_from_flags
from spc_core.charts.panel import Panel
from spc_core.charts.subgroups import subgroup_summary
from spc_core.charts.xbar_r import XbarRResult, xbar_r, xbar_r_from_values
from spc_core.charts.xbar_s import XbarSResult, xbar_s, xbar_s_from_values
from spc_core.charts.xmr import XmRResult, xmr

__all__ = ['PResult', 'Panel', 'XbarRResult', 'XbarSResult', 'XmRResult', 'p_chart', 'p_chart_from_flags',
           'subgroup_summary', 'xbar_r', 'xbar_r_from_values', 'xbar_s', 'xbar_s_from_values', 'xmr']
