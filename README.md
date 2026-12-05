# spc-core

Statistical process control (SPC) chart computations in Python, with control chart factors
(d₂, d₃, c₄ and the A/B/D/E families derived from them) calculated from first principles by
numerical integration rather than copied from printed tables.

> **Status:** early alpha, mid-refactor. The API will change.

## Install

The core depends only on numpy and pandas. Everything else is an optional extra:

```bash
pip install spc-core                # computation only
pip install 'spc-core[scipy]'       # + computing d2/d3-based factors for subgroup sizes beyond the shipped table (n > 200)
pip install 'spc-core[plotly]'      # + spc_core.plotting.plotly
pip install 'spc-core[matplotlib]'  # + spc_core.plotting.matplotlib
```

See `examples/` for runnable demos.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
