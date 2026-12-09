# spc-core

spc-core is a Python library for statistical process control (SPC) charts. It calculates the control limits and finds
the signals of the Western Electric rules for these charts:

- XmR: individual values and moving ranges
- X̄-R: subgroup averages and ranges
- X̄-S: subgroup averages and standard deviations
- p: proportion nonconforming

Subgroups can have different sizes. The limits of each subgroup change with the size of the subgroup. The results are
pandas objects. Plots are optional.

spc-core calculates the control chart factors. It does not copy them from printed tables:

- d₂ and d₃: numerical integration over the normal distribution.
- c₄: its closed form.
- The A, B, D and E factors: from d₂, d₃ and c₄.

The tests compare the charts with the R package [qcc](https://cran.r-project.org/package=qcc) and with textbook
examples.

spc-core does the calculations for [superset-spc](https://github.com/DangerousWhenWet/superset-spc), which adds SPC
charts to Apache Superset. You can also use spc-core without Superset.

> Status: alpha. The API can change between 0.x releases.

## Install

spc-core needs only numpy and pandas. The other dependencies are optional extras:

```bash
pip install spc-core                # Calculations only.
pip install 'spc-core[plotly]'      # Adds spc_core.plotting.plotly.
pip install 'spc-core[matplotlib]'  # Adds spc_core.plotting.matplotlib.
pip install 'spc-core[scipy]'       # Adds the factors for subgroups larger than the factor table (n > 200).
```

## Quick start

Individual values (XmR):

```python
from spc_core.charts import xmr

values = [49.6, 47.6, 49.9, 51.3, 47.8, 51.2, 52.6, 52.4, 53.6, 52.1]
result = xmr(values)
result.x.center_line, result.x.lcl, result.x.ucl   # Natural process limits.
result.to_frame()                                  # One row for each point: values, limits, rule signals.
```

Measurements in subgroups (X̄-R, or X̄-S for larger subgroups). Give the measurements and the subgroup of each
measurement:

```python
import pandas as pd
from spc_core.charts import xbar_s_from_values

readings = pd.DataFrame({
    'lot':      [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3],
    'diameter': [74.03, 74.00, 74.02, 73.99, 74.00, 73.99, 74.01, 73.99, 74.01, 74.00, 74.02, 74.00],
})
chart = xbar_s_from_values(readings['diameter'], readings['lot'])
chart.to_frame()[['n', 'xbar', 'xbar_ucl', 'xbar_lcl', 's', 's_ucl', 'any_signal']]
```

`xbar_r` and `xbar_s` can also use a summary of each subgroup: the mean, the range or the standard deviation, and the
size. For example, a database can calculate these summaries.

Proportion nonconforming. Give the counts of each subgroup:

```python
from spc_core.charts import p_chart

chart = p_chart(nonconforming=[12, 15, 8, 10, 4, 7], sizes=[50, 60, 40, 50, 60, 40])
chart.p.center_line   # 0.187: all nonconforming items (56) divided by all inspected items (300).
```

All charts can calculate the limits from a baseline (the first N points, or a mask) and apply them to the subsequent
points. All charts can also use known values ("standards given"):

```python
xmr(values, baseline=slice(0, 6))      # Limits from the first 6 points.
xmr(values, center=50.0, sigma=1.5)    # Known center line and sigma.
```

A process change, for example a new product revision, moves the process. Give each point its stage, and each stage
gets its own limits, from its own points. The old points keep the limits of their stage:

```python
from spc_core.stages import by_stage

stages = ['Rev A'] * 5 + ['Rev B'] * 5
staged = by_stage(xmr, stages, values)
staged.to_frame()        # As xmr(values).to_frame(), with the limits of each stage and a `stage` column.
staged.stages[1].result  # The chart of stage 'Rev B' only: equal to xmr(values[5:]).
```

A new stage starts where the label changes. The rules restart at each stage. `by_stage` works with all charts; give
the inputs of the chart after the stages (`by_stage(xbar_r, stages, means, ranges, sizes)`). A baseline applies in
each stage: `baseline=slice(0, 20)` uses the first 20 points of each stage.

Capability compares the spread of the process with the spec limits. Give the result of a variables chart (XmR, X̄-R
or X̄-S):

```python
from spc_core.capability import capability

c = capability(result, lsl=44, usl=58)
c.cp, c.cpk           # 1.402, 1.364: from the center line and sigma-hat of the chart (variation within subgroups).
c.pp, c.ppk           # 1.147, 1.116: from the standard deviation of all values (total variation).
c.baseline_signals    # 0: the points used for the limits have no signals. Capability needs a stable process.
capability(result, usl=58).cpk   # 1.44: with one spec limit, only the one-sided index.
```

Cp and Cpk agree with `process.capability` of the R package qcc. For an X̄-R chart, give the individual measurements
(`values=`) to get Pp and Ppk. For a chart with stages, the capability is that of the last stage.

Plotting:

```python
from spc_core.plotting.plotly import plot_xmr

plot_xmr(result, show_weco_rules=[1, 2, 3, 4]).show()
```

[examples/](https://github.com/DangerousWhenWet/spc/tree/main/examples) has a demonstration script for each chart.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

To make the qcc reference results again, run
[tests/fixtures/qcc_reference.R](https://github.com/DangerousWhenWet/spc/blob/main/tests/fixtures/qcc_reference.R)
in R.

- [CHANGELOG.md](https://github.com/DangerousWhenWet/spc/blob/main/CHANGELOG.md) lists the changes in each release.
- [RELEASING.md](https://github.com/DangerousWhenWet/spc/blob/main/RELEASING.md) gives the release procedure.
- [ROADMAP.md](https://github.com/DangerousWhenWet/spc/blob/main/ROADMAP.md) lists possible next steps.

## License

Apache-2.0. Refer to [LICENSE](https://github.com/DangerousWhenWet/spc/blob/main/LICENSE).
