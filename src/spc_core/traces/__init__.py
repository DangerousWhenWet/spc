'''Chart-independent SPC trace: data, centerline, sigma, zones and Western Electric (WECO) rule detection.'''
from typing import Literal, Optional, Tuple, Union

import pandas as pd


class SPCTrace:
    '''
    One plotted statistic of a control chart (e.g. X, mR, R), with its centerline and sigma.
    `sigma` (and `n`) are Series aligned to `data` when subgroup size varies, otherwise scalars.
    '''
    is_proportion = False

    def __init__(self, data:pd.Series, centerline:float, sigma:Union[float, pd.Series], name:Optional[str]=None, n:Optional[Union[int, 'pd.Series']]=None):
        self.data = data
        self.centerline = centerline
        self.sigma = sigma
        self.name = name
        self.n = n


    def get_zone(self, zone:Literal['a', 'b', 'c', 'center']) -> Tuple[Union[pd.Series, float], Union[pd.Series, float]]:
        '''(low, high) boundaries of zone A (±3σ), B (±2σ), C (±1σ), or the centerline.'''
        multiple = {'a':3, 'b':2, 'c':1, 'center': 0}[zone]
        return (
            self.centerline - multiple * self.sigma,
            self.centerline + multiple * self.sigma
        )


    # condense_recurring_events is unused (rule 1 events are single points) but kept for a uniform rule-finder signature
    def get_weco_rule1_events(self, condense_recurring_events=False, as_reset_index=False):  # pylint: disable=unused-argument
        '''any single point beyond beyond ± 3σ'''
        zone_low, zone_high = self.get_zone('a')

        def rule1(row:pd.Series):
            idx = row.iloc[0]
            x = row.iloc[1]

            # zones must be scalars if there are no subgroups (individuals trace) or if subgroup size is fixed, but they can be Series if subgroup size is variable
            return (zone_low > x or x > zone_high) if any(  (self.n is None, not isinstance(self.n, pd.Series))  ) else ((zone_low[idx] > x) or (x > zone_high[idx]))

        hits = self.data.reset_index().apply(rule1, axis='columns')
        hits.index = self.data.index
        return hits.reset_index(drop=True) if as_reset_index else hits

    def _windowed_threshold_count(self, window, threshold_low, threshold_high, minimum_count):
        '''
        count how many values in the window are above or below given thresholds
        '''
        # thresholds based on zones must be scalars if there are no subgroups (individuals trace) or if subgroup size is fixed, but they can be Series if subgroup size is variable
        if any(  (self.n is None, not isinstance(self.n, pd.Series))  ):
            count_beyond_low = (window < threshold_low).sum()
            count_beyond_high = (window > threshold_high).sum()
        else:
            count_beyond_low = (window < threshold_low[window.index]).sum()
            count_beyond_high = (window > threshold_high[window.index]).sum()
        return count_beyond_low >= minimum_count or count_beyond_high >= minimum_count

    @staticmethod
    def _condense_recurring_events(ser):
        '''
        find the place where an event stopped occurring `.diff() == -1.0`, then take 1 position backwards from there
        '''
        return ser.diff().shift(-1) == -1.0

    def get_weco_rule2_events(self, condense_recurring_events=False, as_reset_index=False):
        '''2 out of 3 consecutive points beyond ± 2σ in the same direction'''
        zone_low, zone_high = self.get_zone('b')

        hits = self.data.rolling(3).apply(
            self._windowed_threshold_count,
            args=(zone_low, zone_high, 2)
        ).fillna(0)
        if condense_recurring_events:
            hits = SPCTrace._condense_recurring_events(hits)
        else:
            hits = hits.astype(bool)
        return hits.reset_index(drop=True) if as_reset_index else hits


    def get_weco_rule3_events(self, condense_recurring_events=False, as_reset_index=False):
        '''4 out of 5 consecutive points beyond ± 1σ in the same direction'''
        zone_low, zone_high = self.get_zone('c')

        hits = self.data.rolling(5).apply(
            self._windowed_threshold_count,
            args=(zone_low, zone_high, 4)
        ).fillna(0)
        if condense_recurring_events:
            cleaned_hits = SPCTrace._condense_recurring_events(hits)
            hits = cleaned_hits
        else:
            hits = hits.astype(bool)
        return hits.reset_index(drop=True) if as_reset_index else hits


    def get_weco_rule4_events(self, condense_recurring_events=False, as_reset_index=False):
        '''8 consecutive points beyond on the same side of centerline'''

        def rule4(window):
            count_beyond_high = (window > self.centerline).sum()
            count_beyond_low = (window < self.centerline).sum()
            return count_beyond_high == 8 or count_beyond_low == 8

        hits = self.data.rolling(8).apply(rule4).fillna(0)
        if condense_recurring_events:
            hits = SPCTrace._condense_recurring_events(hits)
        else:
            hits = hits.astype(bool)
        return hits.reset_index(drop=True) if as_reset_index else hits


    def get_weco_event_slices(self, rule_number:int):
        '''generates 1 Series containing all windowed points for each detected event'''
        switcher = {
            1: (self.get_weco_rule1_events, 1),
            2: (self.get_weco_rule2_events, 3),
            3: (self.get_weco_rule3_events, 5),
            4: (self.get_weco_rule4_events, 8),
        }
        rule_finder, lookback = switcher[rule_number]
        # timestamps can be ambiguous as indices -- they can be duplicated (rarely) -- treat them differently and use integer location within index instead
        is_datetimeindex = pd.api.types.is_datetime64_any_dtype(self.data.index)
        if is_datetimeindex:
            events = self.data.reset_index(drop=True)[rule_finder(condense_recurring_events=True, as_reset_index=is_datetimeindex)]
        else:
            events = self.data[rule_finder(condense_recurring_events=True)]

        # find integer location of the events within indices, so you can take integer "lookback" slices for multi-point events
        for event_idx, _ in events.items():
            idx_position = self.data.index.get_loc(event_idx) if not is_datetimeindex else event_idx
            # get_loc can do some unexpected things if your index contains duplicates and this `event_idx` happens to be one of the duplicates; be defensive about it (but you should get rid of duplicates before getting to this point...)
            if not isinstance(idx_position, int):
                raise ValueError(f"{self.__class__.__name__} for {self.data.name} has bad index while checking for WECO event {rule_number}. (Does the index have duplicates?)\n{idx_position=}")
            idx_position += 1
            event_slice = self.data.iloc[idx_position - lookback: idx_position]
            yield event_slice
