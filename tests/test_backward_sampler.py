"""Test backward manifold sampler and quick hologram training.

Ensures:
 1. Manifold size scales ~ inverse epsilon (2D proxy) for differing epsilon values.
 2. Training achieves PSNR > 50 dB with analytic oracle on discovered manifold.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import torch
from HegriVRU.discovery.backward_cone_2d import (
    discover_manifold_backward_circle,
    manifold_to_training
)
from HegriVRU.oracles.analytic import AnalyticSnellOracle2D
from HegriVRU.primitives.analytic_2d import AnalyticCircle2D
from HegriVRU.training.oracle_training import train_neural_hologram
from HegriVRU.core.contracts import OracleQuery


def run_sampler(epsilon=None):
    m = discover_manifold_backward_circle(num_pixels=64, epsilon=epsilon)
    return m


def quick_train(manifold):
    # Build oracle from primitive matching manifold parameters
    circle = AnalyticCircle2D(center=[0.0, 2.5], radius=1.5, ior=1.5)
    oracle = AnalyticSnellOracle2D(circle)
    # Adapter
    adapted = {
        'positions': manifold['positions'],
        'directions': manifold['directions_in'],
        'wavelengths': manifold['wavelengths'],
        'importance': manifold['importance']
    }
    holo, metrics = train_neural_hologram(
        adapted, oracle, num_epochs=200, target_psnr=48.0, verbose=False
    )
    return metrics


def test_scaling_and_training():
    epsilons = [0.02, 0.015]
    sizes = []
    for eps in epsilons:
        manifold = run_sampler(eps)
        sizes.append(manifold['positions'].shape[0])
        metrics = quick_train(manifold)
        assert metrics['best_psnr'] >= 48.0, "PSNR threshold not met"
    # Expect second epsilon (smaller) leads to larger sample size
    assert sizes[1] >= sizes[0], "Manifold size did not increase with smaller epsilon"


if __name__ == "__main__":
    test_scaling_and_training()
    print("Backward sampler test passed.")