'''X-bar/R chart demo (plotly). Usage: python examples/xr_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.plotting.plotly import plot_xr
from spc_core.traces.xr import XRTraces


def main() -> None:
    '''Build the demo chart and show it.'''
    data, subgroup_size = from_command_line(__doc__)
    xr = XRTraces(data=data, data_column='value', grouper='group', subgroup_size=subgroup_size)
    plot_xr(xr, xaxis_title='Group', yaxis_titles=['Value', 'Range'], show_weco_rules=[2, 3],
            line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
