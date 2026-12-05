'''XmR chart demo. Usage: python examples/xmr_demo.py [--backend plotly|matplotlib]'''
import argparse

import pandas as pd

from spc_core.traces.xmr import XMRTraces


DATA = pd.Series([50, 60, 10, 50, 40, 30, 20, 50, 50, 60, 150, 125, 70, 80, 60, 70, 60, 80, 60, 50])


def show_plotly(xmr: XMRTraces) -> None:
    '''Interactive plotly figure with all WECO rules highlighted.'''
    from spc_core.plotting.plotly import plot_xmr  # pylint: disable=import-outside-toplevel  # optional extra
    plot_xmr(xmr, xaxis_title='Sample', yaxis_titles=['Value', 'Moving Range'], show_weco_rules=[1, 2, 3, 4],
             line_color='black', mode='markers+lines', line_width=2).show()


def show_matplotlib(xmr: XMRTraces) -> None:
    '''Static matplotlib figure with zone lines; rule 1 events drawn in red.'''
    # pylint: disable=import-outside-toplevel  # optional extra
    from matplotlib import pyplot as plt
    from matplotlib import ticker as mticks
    from spc_core.plotting.matplotlib import draw_spc_matplotlib

    _, (ax_x, ax_mr) = plt.subplots(nrows=2, ncols=1, sharex=True)
    plt.subplots_adjust(hspace=0)
    draw_spc_matplotlib(ax_x, xmr.x, 'X')
    draw_spc_matplotlib(ax_mr, xmr.mr, 'mR')
    ax_mr.xaxis.set_major_locator(mticks.MultipleLocator(5))
    ax_mr.xaxis.set_minor_locator(mticks.MultipleLocator(1))
    ax_mr.set_ylim([-0.05 * (ax_mr.get_ylim()[1] - ax_mr.get_ylim()[0]), ax_mr.get_ylim()[1]])

    for ax, trace in ((ax_x, xmr.x), (ax_mr, xmr.mr)):
        for event in trace.get_weco_event_slices(rule_number=1):
            ax.plot(event.index, event, color='red', marker='o', zorder=2)
    plt.show()


def main() -> None:
    '''Build the demo chart and show it with the chosen backend.'''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['plotly', 'matplotlib'], default='plotly')
    args = parser.parse_args()
    xmr = XMRTraces(DATA)
    if args.backend == 'plotly':
        show_plotly(xmr)
    else:
        show_matplotlib(xmr)


if __name__ == '__main__':
    main()
