"""Complex-task architecture experiments for the Qwen/Roll-JEPA fusion.

This package holds lightweight implementations of the architecture directions
from ``ARCHITECTURE_REVIEW.md``:

* token-level cross-attention conditioning (P0-A/P0-B),
* multi-view and short-history fusion (P1-A),
* flow-matching action generation with a V/Q value expert (P1-B).

Each module is self-contained and exposes unit-testable nn.Modules; the
training/evaluation entry points live next to this file.
"""
