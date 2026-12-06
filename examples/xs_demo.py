'''X-bar/S chart demo (plotly). Usage: python examples/xs_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.charts import xbar_s_from_values
from spc_core.plotting.plotly import plot_xs


def main() -> None:
    '''Build the demo chart and show it.'''
    data, _ = from_command_line(__doc__)
    xs = xbar_s_from_values(data['value'], data['group'])
    plot_xs(xs, xaxis_title='Group', yaxis_titles=['Value', 'Standard Deviation'], show_weco_rules=[4],
            line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
