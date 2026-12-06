'''The computation core must not pull in any optional dependency.'''
import subprocess
import sys


CORE_MODULES = ['spc_core', 'spc_core.factors', 'spc_core.traces',
                'spc_core.charts', 'spc_core.charts.xmr', 'spc_core.charts.xbar_r', 'spc_core.charts.p',
                'spc_core.charts.subgroups', 'spc_core.charts.common', 'spc_core.rules', 'spc_core.traces.xs',
                'spc_core.plotting']
OPTIONAL_LIBRARIES = ['scipy', 'plotly', 'matplotlib']


def test_core_imports_no_optional_libraries():
    '''Checked in a fresh interpreter, so other tests' imports can't mask a leak.'''
    code = (
        f'import importlib, sys\n'
        f'for module in {CORE_MODULES!r}: importlib.import_module(module)\n'
        f'print(",".join(lib for lib in {OPTIONAL_LIBRARIES!r} if lib in sys.modules))\n'
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == ''
