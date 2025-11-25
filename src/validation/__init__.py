"""
HegriVRU Validation Module

Oracle retirement validation and permanent deletion.
Ensures neural hologram can replace oracle before physics computation is retired.
"""

from .retirement import retire_oracle, validate_retirement_readiness

__all__ = ['retire_oracle', 'validate_retirement_readiness']
