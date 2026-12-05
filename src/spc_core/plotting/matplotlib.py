'''Matplotlib rendering for SPC charts. Requires the `matplotlib` extra: pip install 'spc-core[matplotlib]'.'''
from typing import Optional, Tuple, Union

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


def _zone(trace: Union[Panel, SPCTrace], zone: str) -> Tuple[float, float]:
    '''(low, high) boundary of a zone; for a Panel, zone A's boundaries are its actual control limits.'''
    if isinstance(trace, SPCTrace):
        return trace.get_zone(zone)
    if zone == 'a':
        return trace.lcl, trace.ucl
    sigmas = {'b': 2, 'c': 1, 'center': 0}[zone]
    return trace.center_line - sigmas * trace.sigma, trace.center_line + sigmas * trace.sigma


def draw_spc_matplotlib(ax: Axes, trace: Union[Panel, SPCTrace], y_label: Optional[str] = None) -> None:
    '''Draw a chart panel's (or legacy trace's) data with its zone A/B/C boundaries and centerline onto `ax`.'''
    values = trace.values if isinstance(trace, Panel) else trace.data
    for zone, style in ZONE_STYLES.items():
        zone_low, zone_high = _zone(trace, zone)
        ax.axhline(zone_high, color=style['color'], linestyle=style['linestyle'],
                   label=f"Zone {zone.upper()}" if zone in 'abc' else None)
        if zone in 'abc':
            ax.axhline(zone_low, color=style['color'], linestyle=style['linestyle'])
    ax.plot(values.index, values, marker='o', color='black')
    if y_label:
        ax.set_ylabel(y_label)
