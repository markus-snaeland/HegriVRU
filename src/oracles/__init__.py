"""
Physics Oracles for HegriVRU

Training-time ground truth providers that wrap primitives.
"""

from .analytic import AnalyticSnellOracle2D

__all__ = ['AnalyticSnellOracle2D']
