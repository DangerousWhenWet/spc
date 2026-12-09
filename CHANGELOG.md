# Changelog

All notable changes to spc-core. Versions follow [semantic versioning](https://semver.org/); while the version is 0.x,
a minor release (0.2, 0.3, ...) may change the API.

## 0.1.1 (2026-12-09)

- Stages (`spc_core.stages`): `by_stage(chart, stages, *inputs)` gives each stage of the process (a run of points with
  the same label, for example a product revision) its own limits, on one chart. Each stage equals its separate chart:
  the rules restart and the baseline applies in each stage. `capability` of a staged chart uses the last stage.
- `capability` (`spc_core.capability`): Cp, Cpk, Pp and Ppk of an XmR, X̄-R or X̄-S chart, with one or two spec limits,
  and the number of baseline points with signals. Cp and Cpk tested against qcc `process.capability`.
  `capability_indices` gives the indices for any center and sigma, and `overall_from_summaries` the mean and
  standard deviation of all observations from subgroup summaries.

## 0.1.0 (2026-12-06)

First release.

- Charts, each with control limits, Western Electric rules 1-4 and a `to_frame()` table of the results:
  - `xmr`: individuals and moving ranges.
  - `xbar_r` / `xbar_r_from_values`: subgroup averages and ranges; sigma from ranges, precision-weighted (MVLUE,
    default) or a plain average (UWAVE).
  - `xbar_s` / `xbar_s_from_values`: subgroup averages and standard deviations; sigma precision-weighted (MVLUE,
    default), a plain average (UWAVE) or pooled (RMSDF).
  - `p_chart` / `p_chart_from_flags`: proportion nonconforming.
- Subgroup sizes may vary: limits follow each subgroup's size.
- Limits from a baseline (a slice or mask of the points) or from known values ("standards given").
- Control chart factors calculated from first principles (d2 and d3 by numerical integration, c4 from its closed
  form, and the A, B, D and E families from those), with a shipped table up to n = 200; the `scipy` extra computes
  d2/d3-based factors beyond it.
- Optional plotting with plotly (`spc-core[plotly]`) or matplotlib (`spc-core[matplotlib]`).
- Tested against R's qcc package and textbook examples (Montgomery, Wheeler).
