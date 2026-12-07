# Roadmap

Possible next steps after release 0.1.0. The list is not a commitment, and the items have no fixed order. For the
Superset charts, refer to the
[superset-spc ROADMAP.md](https://github.com/DangerousWhenWet/superset-spc/blob/main/ROADMAP.md).

## Charts

- np, c and u charts. These are the remaining standard attribute charts. Use `p_chart` as the template. Test them
  against qcc, as for the other charts: add cases to `tests/fixtures/qcc_reference.R`.
- Stages. A stage is a phase of the process, for example before and after a process change. Each stage gets its own
  limits on the same chart (as in Wheeler and Minitab). The results already have the limits on each row, so the
  output format does not need to change.

## Validation

- Compare d₂, d₃ and c₄ with a published table. At this time, the tests compare these factors with their closed forms,
  with independent integrals, and with the A₂, D₃ and D₄ values from the NIST handbook.

## Project

- Continuous integration, for example GitHub Actions. Run the tests on Python 3.11, 3.12 and 3.13, and the
  distribution check, on each push.
