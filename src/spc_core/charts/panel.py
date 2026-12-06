'''One panel of a control chart: the plotted statistic, its limits, and rule signals.'''
from dataclasses import dataclass
from typing import List, Tuple, Union

import pandas as pd

from spc_core.rules import signal_spans

#: A limit is one number for the whole panel, or one value per point (e.g. when subgroup sizes vary).
Limit = Union[float, pd.Series]


@dataclass(frozen=True)
class Panel:
    '''
    A plotted statistic (e.g. individual values, moving ranges, subgroup averages) with its centerline, control limits
    and the sigma used for rule zones; each of those is a single number, or a Series aligned to `values` when it varies
    from point to point. `signals` has one boolean `rule_<k>` column per rule that was evaluated, aligned to `values`.
    '''
    name: str
    values: pd.Series
    center_line: Limit
    ucl: Limit
    lcl: Limit
    sigma: Limit
    signals: pd.DataFrame

    def events(self, rule: int) -> List[Tuple[int, int]]:
        '''Merged (start, end) positional spans, inclusive, of every pattern that signalled `rule`.'''
        return signal_spans(self.signals[f'rule_{rule}'], rule)

    def to_frame(self) -> pd.DataFrame:
        '''One row per point: value, cl, ucl, lcl and rule columns, all prefixed with the panel name.'''
        frame = pd.DataFrame({
            self.name: self.values,
            f'{self.name}_cl': self.center_line,
            f'{self.name}_ucl': self.ucl,
            f'{self.name}_lcl': self.lcl,
        }, index=self.values.index)
        return frame.join(self.signals.add_prefix(f'{self.name}_'))
