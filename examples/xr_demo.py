'''X-bar/R chart demo (plotly). Usage: python examples/xr_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.charts import xbar_r_from_values
from spc_core.plotting.plotly import plot_xr


def main() -> None:
    '''Build the demo chart and show it.'''
    data, _ = from_command_line(__doc__)
    xr = xbar_r_from_values(data['value'], data['group'])
    plot_xr(xr, xaxis_title='Group', yaxis_titles=['Value', 'Range'], show_weco_rules=[2, 3],
            line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
