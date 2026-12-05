'''p chart demo (plotly): proportion of values within 85-95. Usage: python examples/p_demo.py [--fixed-sizes]'''
from demo_data import from_command_line
from spc_core.plotting.plotly import plot_p
from spc_core.traces.p import PTrace


def main() -> None:
    '''Build the demo chart and show it.'''
    data, subgroup_size = from_command_line(__doc__)
    data['passed'] = (data['value'] > 85) & (data['value'] < 95)
    p = PTrace(data=data, data_column='passed', grouper='group', subgroup_size=subgroup_size)
    plot_p(p, xaxis_title='Group', yaxis_title='Pass Rate', show_weco_rules=[4],
           line_color='black', mode='markers+lines', line_width=2).show()


if __name__ == '__main__':
    main()
