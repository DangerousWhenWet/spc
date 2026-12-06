# spc-core

Statistical process control (SPC) charts in Python: control limits and Western Electric rule signals for

- **XmR** (individuals and moving ranges)
- **X̄-R** (subgroup averages and ranges)
- **X̄-S** (subgroup averages and standard deviations)
- **p** (proportion nonconforming)

Subgroups may vary in size: limits follow each subgroup's size. Results are pandas objects, and plotting is optional.
The control chart factors are calculated from first principles rather than copied from printed tables (d₂ and d₃ by
numerical integration over the normal distribution, c₄ from its closed form, and the A/B/D/E families from those), and
the charts are tested against R's [qcc](https://cran.r-project.org/package=qcc) package and textbook examples.

spc-core does the math behind [superset-spc](https://github.com/DangerousWhenWet/superset-spc), SPC charts for Apache
Superset, and works on its own.

> **Status:** alpha. The API may still change between 0.x releases.

## Install

The core depends only on numpy and pandas. Everything else is an optional extra:

```bash
pip install spc-core                # computation only
pip install 'spc-core[plotly]'      # + spc_core.plotting.plotly
pip install 'spc-core[matplotlib]'  # + spc_core.plotting.matplotlib
pip install 'spc-core[scipy]'       # + d2/d3-based factors for subgroups larger than the shipped table (n > 200)
```

## Quick start

Individual values (XmR):

```python
from spc_core.charts import xmr

values = [49.6, 47.6, 49.9, 51.3, 47.8, 51.2, 52.6, 52.4, 53.6, 52.1]
result = xmr(values)
result.x.center_line, result.x.lcl, result.x.ucl   # natural process limits
result.to_frame()                                  # one row per point: values, limits, rule signals
```

Measurements in subgroups (X̄-R, or X̄-S for larger subgroups), from raw values and a subgroup label for each:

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

`xbar_r` and `xbar_s` also take per-subgroup summaries (means, ranges or standard deviations, and sizes), e.g. as
computed by a database. Proportion nonconforming, from counts per subgroup:

```python
from spc_core.charts import p_chart

chart = p_chart(nonconforming=[12, 15, 8, 10, 4, 7], sizes=[50, 60, 40, 50, 60, 40])
chart.p.center_line   # 0.187: all nonconforming items (56) over all inspected (300)
```

Every chart can compute its limits from a baseline (the first N points, or a mask) and apply them to later points, or
take known values ("standards given"):

```python
xmr(values, baseline=slice(0, 6))      # limits from the first 6 points
xmr(values, center=50.0, sigma=1.5)    # known center and sigma
```

Plotting:

```python
from spc_core.plotting.plotly import plot_xmr

plot_xmr(result, show_weco_rules=[1, 2, 3, 4]).show()
```

See [examples/](https://github.com/DangerousWhenWet/spc/tree/main/examples) for runnable demos of every chart.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

The qcc reference results are regenerated with R; see
[tests/fixtures/qcc_reference.R](https://github.com/DangerousWhenWet/spc/blob/main/tests/fixtures/qcc_reference.R).
Releases: [RELEASING.md](https://github.com/DangerousWhenWet/spc/blob/main/RELEASING.md).

## License

Apache-2.0. See [LICENSE](https://github.com/DangerousWhenWet/spc/blob/main/LICENSE).
