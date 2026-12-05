'''Matplotlib rendering for SPC charts. Requires the `matplotlib` extra: pip install 'spc-core[matplotlib]'.'''
from typing import Optional

try:
    from matplotlib.axes import Axes
except ImportError as exc:
    raise ImportError(
        "spc_core.plotting.matplotlib requires matplotlib; install it with: pip install 'spc-core[matplotlib]'"
    ) from exc

from spc_core.traces import SPCTrace


ZONE_STYLES = {
    'a': {'color': 'red', 'linestyle': 'dotted'},
    'b': {'color': 'orange', 'linestyle': 'dotted'},
    'c': {'color': 'yellow', 'linestyle': 'dotted'},
    'center': {'color': 'lime', 'linestyle': 'solid'},
}


def draw_spc_matplotlib(ax: Axes, trace: SPCTrace, y_label: Optional[str] = None) -> None:
    '''Draw a trace's data with its zone A/B/C boundaries and centerline onto `ax`.'''
    for zone, style in ZONE_STYLES.items():
        zone_low, zone_high = trace.get_zone(zone)
        ax.axhline(zone_high, color=style['color'], linestyle=style['linestyle'],
                   label=f"Zone {zone.upper()}" if zone in 'abc' else None)
        if zone in 'abc':
            ax.axhline(zone_low, color=style['color'], linestyle=style['linestyle'])
    ax.plot(trace.data.index, trace.data, marker='o', color='black')
    if y_label:
        ax.set_ylabel(y_label)
