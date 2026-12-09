'''
Stages: separate limits for each stage (phase) of the process, on one chart. Each point keeps the limits of its own
stage, so new limits after a process change do not change the past.
'''
import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Generic, Hashable, Iterable, List, Tuple, TypeVar, Union

import numpy as np
import pandas as pd

from spc_core.charts.common import Baseline, baseline_mask
from spc_core.charts.panel import Panel

R = TypeVar('R')


@dataclass(frozen=True)
class Stage(Generic[R]):
    '''One stage: its label, the positions of its points in the input, and its own chart result.'''
    label: Hashable
    positions: slice
    result: R


@dataclass(frozen=True)
class StagedResult(Generic[R]):
    '''
    The chart of each stage (`stages`, in order), and `result`: all stages joined into one result of the same type,
    one row per point, with the limits of each point's own stage (center lines and limits are Series).
    '''
    stages: List[Stage[R]]
    result: R
    labels: pd.Series

    def to_frame(self) -> pd.DataFrame:
        '''The frame of the joined result, with a `stage` column: the stage label of each point.'''
        frame = self.result.to_frame()  # type: ignore[attr-defined]
        frame['stage'] = self.labels
        return frame

    @property
    def last(self) -> R:
        '''The result of the last stage: the current state of the process (use it for capability).'''
        return self.stages[-1].result


def _missing(label: Any) -> bool:
    return label is None or (isinstance(label, float) and np.isnan(label)) or label is pd.NA or label is pd.NaT


def stage_runs(labels: Iterable[Hashable]) -> List[Tuple[Hashable, slice]]:
    '''
    (label, positions) of each stage: a stage is a run of points with the same label. A new stage starts where the
    label changes, also when the label was used before. A missing label (None, NaN) continues the stage before it;
    leading missing labels belong to the first stage.
    '''
    runs: List[List[Any]] = []
    for position, label in enumerate(labels):
        if _missing(label) or (runs and runs[-1][0] == label):
            if runs:
                runs[-1][2] = position + 1
            continue
        runs.append([label, position if runs else 0, position + 1])
    return [(label, slice(start, stop)) for label, start, stop in runs]


def _as_series(values: Union[pd.Series, Iterable], index: pd.Index, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        series = values
    else:
        series = pd.Series(list(values))
    if len(series) != len(index):
        raise ValueError(f'{name} has {len(series)} values; expected {len(index)} (one per point)')
    return pd.Series(series.to_numpy(), index=index)


def _per_point(value: Any, index: pd.Index) -> pd.Series:
    '''A limit (one number or a Series) as a Series on `index`.'''
    if isinstance(value, pd.Series):
        return pd.Series(value.to_numpy(dtype=float), index=index)
    return pd.Series(float(value), index=index)


def _join_panels(panels: List[Panel]) -> Panel:
    values = pd.concat([panel.values for panel in panels])
    joined = {field: pd.concat([_per_point(getattr(panel, field), panel.values.index) for panel in panels])
              for field in ('center_line', 'ucl', 'lcl', 'sigma')}
    signals = pd.concat([panel.signals for panel in panels]).fillna(False).astype(bool)
    return Panel(name=panels[0].name, values=values, signals=signals, **joined)


def _join(results: List[R]) -> R:
    '''One result from the results of the stages: panels and per-point Series joined in order.'''
    first = results[0]
    joined = {}
    for field in dataclasses.fields(first):  # type: ignore[arg-type]
        parts = [getattr(result, field.name) for result in results]
        joined[field.name] = _join_panels(parts) if isinstance(parts[0], Panel) else pd.concat(parts)
    return type(first)(**joined)


def _run_stages(chart: Callable[..., R], runs: List[Tuple[Hashable, slice]], series: List[pd.Series],
                baseline: Baseline, options: dict) -> List[Stage[R]]:
    '''The chart of each stage, from the points of the stage and its part of the baseline.'''
    mask = None if baseline is None or isinstance(baseline, slice) else baseline_mask(baseline, len(series[0]))
    stages = []
    for label, positions in runs:
        stage_baseline = baseline if mask is None else mask[positions]
        try:
            result = chart(*(values.iloc[positions] for values in series), stage_baseline, **options)
        except ValueError as error:
            raise ValueError(f'stage {label!r}: {error}') from error
        stages.append(Stage(label=label, positions=positions, result=result))
    return stages


def by_stage(chart: Callable[..., R], stages: Union[pd.Series, Iterable[Hashable]], *inputs: Any,
             baseline: Baseline = None, **options: Any) -> StagedResult[R]:
    '''
    The chart `chart` (e.g. `xmr`, `xbar_r`, `xbar_s`, `p_chart`) for each stage of the process, on one chart.

    `stages` gives the stage label of each point (e.g. the product revision), in the order of the points; a stage is a
    run of points with the same label (see `stage_runs`). `inputs` are the positional inputs of the chart (`values`;
    `means, ranges, sizes`; `means, stds, sizes`; `nonconforming, sizes`), one value per point. The index of the first
    input, if it is a Series, labels the points in the result.

    Each stage gets its own center line, limits and sigma, from its own points only, exactly as if it were a separate
    chart. Thus the rules restart at each stage, and on an XmR chart the first point of a stage has no moving range.
    `baseline` applies within each stage: a slice selects positions in each stage (slice(0, 20): the first 20 points
    of each stage), a boolean mask (over all points) selects the points of each stage. The other options (known
    values, rules, sigma method) apply to every stage. An error in a stage names the stage.
    '''
    if not inputs:
        raise ValueError('by_stage needs the inputs of the chart, e.g. the values')
    first = inputs[0]
    index = first.index if isinstance(first, pd.Series) else pd.RangeIndex(len(list(first)))
    series = [_as_series(values, index, f'input {position + 1}') for position, values in enumerate(inputs)]
    labels = _as_series(stages, index, 'stages')
    runs = stage_runs(labels.tolist())
    if not runs:
        raise ValueError('by_stage needs at least one point')
    results = _run_stages(chart, runs, series, baseline, options)
    filled = pd.Series([label for label, positions in runs for _ in range(positions.stop - positions.start)],
                       index=index)
    return StagedResult(stages=results, result=_join([stage.result for stage in results]), labels=filled)
