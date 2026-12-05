# spc-core

Statistical process control (SPC) chart computations in Python, with control chart factors
(d₂, d₃, c₄ and the A/B/D/E families derived from them) calculated from first principles by
numerical integration rather than copied from printed tables.

> **Status:** early alpha, mid-refactor. The API will change.

## Install (development)

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
