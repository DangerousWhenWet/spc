'''Random subgrouped demo data shared by the example scripts.'''
import argparse
import random
from typing import Optional, Tuple

import numpy as np
import pandas as pd


FIXED_SUBGROUP_SIZE = 30


def from_command_line(description: str) -> Tuple[pd.DataFrame, Optional[int]]:
    '''Parse the demos' shared `--fixed-sizes` flag; returns (data, subgroup_size or None for variable sizes).'''
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--fixed-sizes', action='store_true', help=f'use a fixed subgroup size of {FIXED_SUBGROUP_SIZE}')
    fixed = parser.parse_args().fixed_sizes
    data = random_subgroups(variable_sizes=not fixed)
    print(data)
    return data, FIXED_SUBGROUP_SIZE if fixed else None


def random_subgroups(variable_sizes: bool = True, num_subgroups: int = 30, seed: int = 908) -> pd.DataFrame:
    '''
    Long-format data (columns `value`, `group`): each subgroup gets a random mean (85-95) and stddev (1-20),
    with either a fixed size of 30 or random sizes between 50 and 99.
    '''
    random.seed(seed)
    np.random.seed(seed)
    subgroup_means = np.random.uniform(90, 95, size=num_subgroups)
    biases = np.random.uniform(0, -5, size=num_subgroups)
    subgroup_stddevs = np.random.uniform(1, 20, size=num_subgroups)
    subgroup_sizes = [random.choice(range(50, 100, 1)) for _ in range(num_subgroups)] if variable_sizes else [FIXED_SUBGROUP_SIZE] * num_subgroups

    data_per_subgroup = []
    for mean, stddev, size in zip(subgroup_means + biases, subgroup_stddevs, subgroup_sizes):
        data_per_subgroup.append(pd.DataFrame({
            'value': np.random.normal(loc=mean, scale=stddev, size=size),
            'group': np.repeat(len(data_per_subgroup) + 1, repeats=size),
        }))
    return pd.concat(data_per_subgroup, ignore_index=True)
