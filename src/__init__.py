"""The Marketing Compass — Causal Time Series & Budget Optimization."""

import os

# Prevent BLAS thread-pool thrashing on small state-space & regression matrices (100x+ speedup on macOS/ARM)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

__version__ = "1.0.0"
