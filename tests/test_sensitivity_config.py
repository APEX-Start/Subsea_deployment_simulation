"""The sampled payload mass must reach the masses used by the dynamics."""
import importlib.util
from pathlib import Path
import numpy as np


def test_sampled_payload_mass_changes_actual_terminal_mass():
    path = Path(__file__).resolve().parents[1] / 'scripts/sensitivity_analysis.py'
    spec = importlib.util.spec_from_file_location('sensitivity_config_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module.create_config_from_sample(np.array([1400.0]), ['m_b'])
    config['verbose'] = False
    system = module.DynamicWireRopeSystem3D(config)
    assert np.isclose(system.payload_total_mass, 1400.0)
    assert np.isclose(system.pch_mass / system.tool_mass, 3.0 / 4.0)
