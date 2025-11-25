"""
Validation Module
=================

Testing and validation utilities for the HegriVRU engine.
"""

from .validators import (
    validate_wave_packet,
    validate_routing_tensor,
    validate_material_tensor,
    test_volumetric_rendering,
    benchmark_performance,
    run_all_tests,
    print_test_results
)

__all__ = [
    'validate_wave_packet',
    'validate_routing_tensor',
    'validate_material_tensor',
    'test_volumetric_rendering',
    'benchmark_performance',
    'run_all_tests',
    'print_test_results'
]
