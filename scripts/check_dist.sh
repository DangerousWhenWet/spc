#!/usr/bin/env bash
# Test built distributions (dist/*.whl and dist/*.tar.gz) the way users get them: in a fresh container per Python
# version, install the wheel with every extra, unpack the sdist, and run the sdist's test suite against the installed
# wheel. A last run pins the lowest dependency versions pyproject.toml declares.
# Usage (from the repo root, after `python -m build`):  scripts/check_dist.sh [dist directory]
set -euo pipefail

DIST=$(realpath "${1:-dist}")
PYTHONS=(3.11 3.12 3.13)
LOWEST="numpy==1.23.5 pandas==2.0.0 scipy==1.10.0"  # keep in step with pyproject.toml

read -r -d '' SCRIPT <<'INNER' || true
set -e
python -m venv /venv && . /venv/bin/activate
pip install -q --disable-pip-version-check "$(ls /dist/*.whl)[plotly,matplotlib,scipy]" pytest $EXTRA
mkdir /work && tar -xzf /dist/*.tar.gz -C /work && cd /work/spc_core-*
python -c "import sys, spc_core, numpy, pandas
assert 'site-packages' in spc_core.__file__, spc_core.__file__
print(f'python {sys.version.split()[0]}: spc-core {spc_core.__version__}, numpy {numpy.__version__}, pandas {pandas.__version__}')"
python -m pytest -q -p no:cacheprovider | tail -1
INNER

run() {  # python version, extra pip requirements
  docker run --rm -e EXTRA="$2" -e PIP_ROOT_USER_ACTION=ignore -v "$DIST:/dist:ro" "python:$1-slim" bash -c "$SCRIPT"
}
for python in "${PYTHONS[@]}"; do run "$python" ''; done
run "${PYTHONS[0]}" "$LOWEST"
