'''Matplotlib rendering for SPC charts. Requires the `matplotlib` extra: pip install 'spc-core[matplotlib]'.'''
from typing import Optional, Tuple, Union

import pandas as pd

try:
    from matplotlib.axes import Axes
except ImportError as exc:
    raise ImportError(
        "spc_core.plotting.matplotlib requires matplotlib; install it with: pip install 'spc-core[matplotlib]'"
    ) from exc

from spc_core.charts import Panel
from spc_core.traces import SPCTrace


ZONE_STYLES = {
    'a': {'color': 'red', 'linestyle': 'dotted'},
    'b': {'color': 'orange', 'linestyle': 'dotted'},
    'c': {'color': 'yellow', 'linestyle': 'dotted'},
    'center': {'color': 'lime', 'linestyle': 'solid'},
}


def _zone(trace: Union[Panel, SPCTrace], zone: str) -> Tuple[Union[float, pd.Series], Union[float, pd.Series]]:
    '''(low, high) boundary of a zone; for a Panel, zone A's boundaries are its actual control limits.'''
    if isinstance(trace, SPCTrace):
        return trace.get_zone(zone)
    if zone == 'a':
        return trace.lcl, trace.ucl
    sigmas = {'b': 2, 'c': 1, 'center': 0}[zone]
    return trace.center_line - sigmas * trace.sigma, trace.center_line + sigmas * trace.sigma


def _level(ax: Axes, level: Union[float, pd.Series], **style) -> None:
    '''A horizontal line, or a step line following the points when the level varies (e.g. with subgroup size).'''
    if isinstance(level, pd.Series) and level.nunique(dropna=False) > 1:
        ax.step(level.index, level, where='mid', **style)
    else:
        ax.axhline(float(level.iloc[0]) if isinstance(level, pd.Series) else level, **style)


def draw_spc_matplotlib(ax: Axes, trace: Union[Panel, SPCTrace], y_label: Optional[str] = None) -> None:
    '''Draw a chart panel's (or legacy trace's) data with its zone A/B/C boundaries and centerline onto `ax`.'''
    values = trace.values if isinstance(trace, Panel) else trace.data
    for zone, style in ZONE_STYLES.items():
        zone_low, zone_high = _zone(trace, zone)
        _level(ax, zone_high, color=style['color'], linestyle=style['linestyle'],
               label=f"Zone {zone.upper()}" if zone in 'abc' else None)
        if zone in 'abc':
            _level(ax, zone_low, color=style['color'], linestyle=style['linestyle'])
    ax.plot(values.index, values, marker='o', color='black')
    if y_label:
        ax.set_ylabel(y_label)
