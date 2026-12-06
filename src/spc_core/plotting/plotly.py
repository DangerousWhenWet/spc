'''Plotly rendering for SPC charts. Requires the `plotly` extra: pip install 'spc-core[plotly]'.'''
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.colors import qualitative as qualitative_color_scales
    from plotly.subplots import make_subplots
except ImportError as exc:
    raise ImportError("spc_core.plotting.plotly requires plotly; install it with: pip install 'spc-core[plotly]'") from exc

from spc_core.charts import Panel, PResult, XbarRResult, XbarSResult, XmRResult


D3 = qualitative_color_scales.D3


def hex_to_rgba(hex_color: str, a: float) -> str:
    '''Convert '#RRGGBB' plus an alpha (0-1, or 0-255) into a CSS rgba() string.'''
    if a > 1.0:
        a /= 255.0
    r, g, b = tuple(int(hex_color.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {a})"


def clamp(value: Union[float, pd.Series], minimum: Union[float, pd.Series] = float('-Infinity'),
          maximum: Union[float, pd.Series] = float('Infinity')):
    '''Clamp a scalar or Series between bounds.'''
    if not isinstance(value, pd.Series):
        return max(minimum, min(value, maximum))
    return value.clip(lower=minimum, upper=maximum)


RULE_STYLES = {
    1: {'line_color': hex_to_rgba(D3[3], 0.75), 'line_width': 2, 'color': hex_to_rgba('#FFFFFF', 0.0), 'size': 20},
    2: {'color': hex_to_rgba(D3[1], 0.750), 'width': 12},
    3: {'color': hex_to_rgba(D3[4], 0.500), 'width': 12},
    4: {'color': hex_to_rgba(D3[9], 0.500), 'width': 12},
}


def _scalar_if_constant(limit: Union[float, pd.Series]) -> Union[float, pd.Series]:
    '''A per-point limit that never changes (equal subgroup sizes) is drawn as one labelled horizontal line.'''
    if isinstance(limit, pd.Series) and limit.nunique(dropna=False) == 1:
        return float(limit.iloc[0])
    return limit


@dataclass(frozen=True)
class _Drawable:
    '''A panel as drawn: limits that never change (equal subgroup sizes) collapse to scalars.'''
    panel: Panel
    values: pd.Series
    center_line: Union[float, pd.Series]
    ucl: Union[float, pd.Series]
    lcl: Union[float, pd.Series]
    is_proportion: bool

    def pattern_points(self, rule_number: int) -> Optional[pd.Series]:
        '''Values of the points in the rule's patterns (NaN elsewhere), or None if it has none or was not evaluated.'''
        panel = self.panel
        if f'rule_{rule_number}' not in panel.signals.columns or not (spans := panel.events(rule_number)):
            return None
        in_pattern = np.zeros(len(panel.values), dtype=bool)
        for start, end in spans:
            in_pattern[start:end + 1] = True
        return panel.values.where(in_pattern)


def _drawable(panel: Panel) -> _Drawable:
    return _Drawable(panel, panel.values, _scalar_if_constant(panel.center_line), _scalar_if_constant(panel.ucl),
                     _scalar_if_constant(panel.lcl), is_proportion=panel.name == 'p')


def _draw_rule_highlights(fig: go.Figure, item: _Drawable, show_weco_rules: List[int], cell: dict) -> pd.Series:
    '''Highlight requested WECO rule patterns; returns rule 1 points (NaN where none) for marker coloring.'''
    for rule_number in (2, 3, 4):
        if rule_number in show_weco_rules and (points := item.pattern_points(rule_number)) is not None:
            fig.add_trace(
                go.Scatter(x=points.index, y=points, connectgaps=False, showlegend=False, mode='lines',
                           line=RULE_STYLES[rule_number], hoverinfo='none'),
                **cell)

    # We always show a subtle version of Rule 1 (see data marker colors), but make it more obvious if user asked to plot Rule 1
    rule1_points = item.pattern_points(1)
    if rule1_points is None:
        return pd.Series(np.nan, index=item.values.index)
    if 1 in show_weco_rules:
        fig.add_trace(
            go.Scatter(x=rule1_points.index, y=rule1_points, showlegend=False, mode='markers',
                       marker=RULE_STYLES[1], hoverinfo='none'),
            **cell)
    return rule1_points


def _draw_hlines(fig: go.Figure, item: _Drawable, control_limits: tuple, spec_limits: tuple, cell: dict) -> None:
    '''Scalar centerline and control limits, and finite spec limits, as labelled horizontal lines.'''
    (ucl, lcl), (lsl, usl) = control_limits, spec_limits
    hlines = []
    if not isinstance(item.center_line, pd.Series):
        hlines.append((item.center_line, {'width': 3, 'dash': 'solid', 'color': 'grey'}, 'Average'))
    if not isinstance(ucl, pd.Series):
        hlines.append((ucl, {'width': 2, 'dash': 'dash', 'color': 'grey'}, 'UCL'))
    if not isinstance(lcl, pd.Series):
        hlines.append((lcl, {'width': 2, 'dash': 'dash', 'color': 'grey'}, 'LCL'))
    if not (lsl is None or np.isneginf(lsl or np.nan)):
        hlines.append((lsl, {'width': 2, 'dash': 'dot', 'color': 'grey'}, 'LSL'))
    if not (usl is None or np.isposinf(usl or np.nan)):
        hlines.append((usl, {'width': 2, 'dash': 'dot', 'color': 'grey'}, 'USL'))
    for value, line_dict, label in hlines:
        as_percent = item.is_proportion and label == 'Average'
        fig.add_hline(y=value, line=line_dict,
                      annotation_text=f"{label}: {value:.01%}" if as_percent else f"{label}: {value:.04g}", **cell)


def _draw_staircases(fig: go.Figure, item: _Drawable, control_limits: tuple, cell: dict) -> None:
    '''Limits (and, e.g. for ranges, the center line) that vary with subgroup size, drawn as "staircase" lines.'''
    levels = [(limit, {'width': 2, 'dash': 'dash', 'color': 'grey'}) for limit in control_limits]
    levels.append((item.center_line, {'width': 3, 'dash': 'solid', 'color': 'grey'}))
    for level, line in levels:
        if isinstance(level, pd.Series):
            fig.add_trace(
                go.Scatter(x=level.index, y=level, mode='lines', line=line,
                           showlegend=False, line_shape='hvh', hoverinfo='none', connectgaps=True),
                **cell)


def draw_spc_plotly(fig: go.Figure, trace: Panel, *, show_weco_rules: Optional[List[int]] = None,
                    row_number: int = 1, column_number: int = 1,
                    clamp_control_limits: Optional[Tuple[float, float]] = None,
                    lsl: Optional[float] = None, usl: Optional[float] = None, **kwargs):
    '''
    Draw one chart panel into a (sub)plot of `fig`: data, WECO rule highlights, centerline,
    control limits and spec limits. Extra keyword arguments are passed to the data trace's `go.Scatter`.
    '''
    item = _drawable(trace)
    cell = {'row': row_number, 'col': column_number}
    rule1_points = _draw_rule_highlights(fig, item, show_weco_rules or [], cell)

    # actual data trace here
    # appending <extra></extra> to hovertemplate prevents plotly from displaying the trace index in the hoverlabel when hovermode='x unified'
    hovertemplate = (kwargs.pop('hovertemplate', None) or '') + '<extra></extra>'
    fig.add_trace(go.Scatter(
        x=item.values.index, y=item.values,
        showlegend=False, marker_line_color=rule1_points.notna().replace({True: 'red', False: 'green'}),
        marker_line_width=2, connectgaps=True, hovertemplate=hovertemplate,
        **kwargs
    ), **cell)

    control_limits = (item.ucl, item.lcl)
    if clamp_control_limits:
        control_limits = tuple(clamp(limit, *clamp_control_limits) for limit in control_limits)
    _draw_staircases(fig, item, control_limits, cell)
    _draw_hlines(fig, item, control_limits, (lsl, usl), cell)
    fig.update_layout(
        hovermode='x unified',
        xaxis_hoverformat=None,
        hoverlabel={'bgcolor': 'rgba(0, 0, 0, 0.75)', 'font': {'color': 'white', 'size': 10}}
    )


def _axis_title(user_title: Optional[str], symbol: str) -> str:
    return '<b>' + (f"{user_title}, " if user_title else '') + symbol + '</b>'


@dataclass(frozen=True)
class _TwoPanelLayout:
    '''What differs between the two-panel (location + dispersion) charts.'''
    top_symbol: str
    bottom_symbol: str
    bottom_clamp: Optional[Tuple[float, float]]
    top_secondary_y: bool  # adds a secondary y axis on the top panel, shifting the bottom panel to "yaxis3"


_XMR_LAYOUT = _TwoPanelLayout('X', 'mR', (0, float('Infinity')), top_secondary_y=False)
_XBAR = '<span style="text-decoration:overline">x</span>'
_XR_LAYOUT = _TwoPanelLayout(_XBAR, 'R', (0, float('Infinity')), top_secondary_y=True)
_XS_LAYOUT = _TwoPanelLayout(_XBAR, 'S', (0, float('Infinity')), top_secondary_y=True)


def _two_panel_figure(panels: tuple, layout: _TwoPanelLayout, options: dict) -> go.Figure:
    '''Shared body of plot_xmr / plot_xr / plot_xs; `options` holds the public functions' keyword arguments.'''
    top, bottom = panels
    yaxis_titles = options['yaxis_titles'] or [None, None]
    hover = list(zip(options['hover_customdata'] or [None, None], options['hover_template'] or [None, None]))
    bottom_axis = 'yaxis3' if layout.top_secondary_y else 'yaxis2'

    fig = make_subplots(
        rows=2, row_heights=[0.5, 0.5], cols=1, shared_xaxes=True, vertical_spacing=0.02,
        **({'specs': [[{'secondary_y': True}], [{}]]} if layout.top_secondary_y else {})
    )
    fig.update_layout(**{
        'template': options['plotly_theme'], 'margin': {'l': 0, 'r': 0, 't': 0, 'b': 0},
        'paper_bgcolor': 'rgba(0,0,0,0)',
        'yaxis_title': _axis_title(yaxis_titles[0], layout.top_symbol),
        f'{bottom_axis}_title': _axis_title(yaxis_titles[1], layout.bottom_symbol),
    })
    if options.get('force_categorical'):
        fig.update_xaxes(type='category', categoryorder='category ascending')
    if options['xaxis_title']:
        fig.update_xaxes(title_text=f"<b>{options['xaxis_title']}</b>", row=2)

    for trace, row_number, clamp_limits, lsl, usl in [(top, 1, None, options['lsl'], options['usl']),
                                                      (bottom, 2, layout.bottom_clamp, None, None)]:
        draw_spc_plotly(fig, trace, show_weco_rules=options['show_weco_rules'], row_number=row_number,
                        clamp_control_limits=clamp_limits, lsl=lsl, usl=usl,
                        customdata=hover[row_number - 1][0], hovertemplate=hover[row_number - 1][1],
                        **options['scatter_kwargs'])
    return fig


def plot_xmr(xmr: XmRResult, *, xaxis_title: Optional[str] = None, yaxis_titles: Optional[Sequence[str]] = None,
             plotly_theme: Optional[str] = 'seaborn', show_weco_rules: Optional[List[int]] = None,
             force_categorical: bool = False, lsl: Optional[float] = None, usl: Optional[float] = None,
             hover_customdata: Optional[List[Any]] = None, hover_template: Optional[List[str]] = None,
             **scatter_kwargs) -> go.Figure:
    '''
    Individuals (X) and moving range (mR) chart as a two-row figure.
    Extra keyword arguments are passed to each data trace's `go.Scatter` (e.g. line_color, mode).
    '''
    return _two_panel_figure((xmr.x, xmr.mr), _XMR_LAYOUT, {
        'xaxis_title': xaxis_title, 'yaxis_titles': yaxis_titles, 'plotly_theme': plotly_theme,
        'show_weco_rules': show_weco_rules, 'force_categorical': force_categorical, 'lsl': lsl, 'usl': usl,
        'hover_customdata': hover_customdata, 'hover_template': hover_template, 'scatter_kwargs': scatter_kwargs,
    })


def plot_xr(xr: XbarRResult, *, xaxis_title: Optional[str] = None, yaxis_titles: Optional[Sequence[str]] = None,
            plotly_theme: Optional[str] = 'seaborn', show_weco_rules: Optional[List[int]] = None,
            lsl: Optional[float] = None, usl: Optional[float] = None,
            hover_customdata: Optional[List[Any]] = None, hover_template: Optional[List[str]] = None,
            **scatter_kwargs) -> go.Figure:
    '''
    Subgroup averages (X-bar) and ranges (R) chart as a two-row figure.
    Extra keyword arguments are passed to each data trace's `go.Scatter` (e.g. line_color, mode).
    '''
    return _two_panel_figure((xr.xbar, xr.r), _XR_LAYOUT, {
        'xaxis_title': xaxis_title, 'yaxis_titles': yaxis_titles, 'plotly_theme': plotly_theme,
        'show_weco_rules': show_weco_rules, 'lsl': lsl, 'usl': usl,
        'hover_customdata': hover_customdata, 'hover_template': hover_template, 'scatter_kwargs': scatter_kwargs,
    })


def plot_xs(xs: XbarSResult, *, xaxis_title: Optional[str] = None, yaxis_titles: Optional[Sequence[str]] = None,
            plotly_theme: Optional[str] = 'seaborn', show_weco_rules: Optional[List[int]] = None,
            lsl: Optional[float] = None, usl: Optional[float] = None,
            hover_customdata: Optional[List[Any]] = None, hover_template: Optional[List[str]] = None,
            **scatter_kwargs) -> go.Figure:
    '''
    Subgroup averages (X-bar) and standard deviations (S) chart as a two-row figure.
    Extra keyword arguments are passed to each data trace's `go.Scatter` (e.g. line_color, mode).
    '''
    return _two_panel_figure((xs.xbar, xs.s), _XS_LAYOUT, {
        'xaxis_title': xaxis_title, 'yaxis_titles': yaxis_titles, 'plotly_theme': plotly_theme,
        'show_weco_rules': show_weco_rules, 'lsl': lsl, 'usl': usl,
        'hover_customdata': hover_customdata, 'hover_template': hover_template, 'scatter_kwargs': scatter_kwargs,
    })


def plot_p(p: PResult, *, xaxis_title: Optional[str] = None, yaxis_title: Optional[str] = None,
           plotly_theme: Optional[str] = 'seaborn', show_weco_rules: Optional[List[int]] = None,
           lsl: Optional[float] = None, usl: Optional[float] = None,
           hover_customdata: Optional[List[Any]] = None, hover_template: Optional[List[str]] = None,
           **scatter_kwargs) -> go.Figure:
    '''
    Proportion nonconforming (p) chart as a single-panel figure, y axis formatted as percent.
    Extra keyword arguments are passed to the data trace's `go.Scatter` (e.g. line_color, mode).
    '''
    hover_customdata = hover_customdata or [None]
    hover_template = hover_template or [None]

    fig = make_subplots(rows=1, cols=1, specs=[[{'secondary_y': True}]])
    fig.update_layout(
        template=plotly_theme, margin={'l': 0, 'r': 0, 't': 0, 'b': 0}, paper_bgcolor='rgba(0,0,0,0)',
        yaxis_title=_axis_title(yaxis_title, 'p'),
    )
    fig.update_yaxes(range=[-0.05, 1.05], tickformat='.1%')
    if xaxis_title:
        fig.update_xaxes(title_text=f"<b>{xaxis_title}</b>")

    draw_spc_plotly(fig, p.p, show_weco_rules=show_weco_rules, clamp_control_limits=(0.0, 1.0), lsl=lsl, usl=usl,
                    hovertemplate=hover_template[0], customdata=hover_customdata[0], **scatter_kwargs)
    return fig
