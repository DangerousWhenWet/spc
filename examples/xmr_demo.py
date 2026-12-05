'''XmR chart demo. Usage: python examples/xmr_demo.py [--backend plotly|matplotlib|table]'''
import argparse

import pandas as pd

from spc_core.charts import XmRResult, xmr


DATA = pd.Series([50, 60, 10, 50, 40, 30, 20, 50, 50, 60, 150, 125, 70, 80, 60, 70, 60, 80, 60, 50])


def show_plotly(result: XmRResult) -> None:
    '''Interactive plotly figure with all evaluated WECO rules highlighted.'''
    from spc_core.plotting.plotly import plot_xmr  # pylint: disable=import-outside-toplevel  # optional extra
    plot_xmr(result, xaxis_title='Sample', yaxis_titles=['Value', 'Moving Range'], show_weco_rules=[1, 2, 3, 4],
             line_color='black', mode='markers+lines', line_width=2).show()


def show_matplotlib(result: XmRResult) -> None:
    '''Static matplotlib figure with zone lines; rule 1 signals drawn in red.'''
    # pylint: disable=import-outside-toplevel  # optional extra
    from matplotlib import pyplot as plt
    from matplotlib import ticker as mticks
    from spc_core.plotting.matplotlib import draw_spc_matplotlib

    _, (ax_x, ax_mr) = plt.subplots(nrows=2, ncols=1, sharex=True)
    plt.subplots_adjust(hspace=0)
    draw_spc_matplotlib(ax_x, result.x, 'X')
    draw_spc_matplotlib(ax_mr, result.mr, 'mR')
    ax_mr.xaxis.set_major_locator(mticks.MultipleLocator(5))
    ax_mr.xaxis.set_minor_locator(mticks.MultipleLocator(1))
    ax_mr.set_ylim([-0.05 * (ax_mr.get_ylim()[1] - ax_mr.get_ylim()[0]), ax_mr.get_ylim()[1]])

    for ax, panel in ((ax_x, result.x), (ax_mr, result.mr)):
        signals = panel.values[panel.signals['rule_1']]
        ax.plot(signals.index, signals, linestyle='none', color='red', marker='o', zorder=2)
    plt.show()


def main() -> None:
    '''Build the demo chart and show it with the chosen backend (or print the flat table).'''
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['plotly', 'matplotlib', 'table'], default='plotly')
    args = parser.parse_args()
    result = xmr(DATA)
    if args.backend == 'plotly':
        show_plotly(result)
    elif args.backend == 'matplotlib':
        show_matplotlib(result)
    else:
        with pd.option_context('display.width', 200, 'display.max_columns', None):
            print(result.to_frame())


if __name__ == '__main__':
    main()
