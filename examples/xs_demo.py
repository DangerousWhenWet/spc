'''X-bar/S chart demo (plotly). Usage: python examples/xs_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.plotting.plotly import plot_xs
from spc_core.traces.xs import XSTraces


def main() -> None:
    '''Build the demo chart and show it.'''
    data, subgroup_size = from_command_line(__doc__)
    xs = XSTraces(data=data, data_column='value', grouper='group', subgroup_size=subgroup_size)
    plot_xs(xs, xaxis_title='Group', yaxis_titles=['Value', 'Standard Deviation'], show_weco_rules=[4],
            line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
