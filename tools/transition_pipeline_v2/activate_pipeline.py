"""Runtime activation for a new isolated build, after path configuration."""
from pathlib import Path
import importlib.util
import sys


def activate_planner(finite_module,invariant_module):
    here=Path(__file__).resolve().parent
    v1=here.parent/'transition_index_v1'
    if str(v1) not in sys.path:sys.path.append(str(v1))
    spec=importlib.util.spec_from_file_location('superdj_index_v1_integration',v1/'integration.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.install_in_isolated_module(finite_module,invariant_module=invariant_module)
