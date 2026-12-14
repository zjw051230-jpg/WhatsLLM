"""NTL-R12 experiment implementation.

All execution entry points are fail-closed.  This package never loads the
protected official source file, lockbox data, quarantine data, or executable
model artifacts.
"""

from .contracts import R12ContractError

__all__ = ["R12ContractError"]
