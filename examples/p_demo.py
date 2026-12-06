'''p chart demo (plotly): proportion of values outside 85-95. Usage: python examples/p_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.charts import p_chart_from_flags
from spc_core.plotting.plotly import plot_p


def main() -> None:
    '''Build the demo chart and show it.'''
    data, _ = from_command_line(__doc__)
    nonconforming = (data['value'] <= 85) | (data['value'] >= 95)
    p = p_chart_from_flags(nonconforming, data['group'])
    plot_p(p, xaxis_title='Group', yaxis_title='Outside 85-95', show_weco_rules=[4],
           line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
