"""Importable facade for the optimized multi-block CUDA flood-fill code."""

import sys
from pathlib import Path


LEGACY_MULTI_BLOCKS_DIR = (
    Path(__file__).resolve().parents[3]
    / "gpu"
    / "single_blob"
    / "multi-blocks"
)

if str(LEGACY_MULTI_BLOCKS_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_MULTI_BLOCKS_DIR))

from debug_logging import create_global_queue_arrays  # noqa: E402,F401
from kernels_fixed import (  # noqa: E402,F401
    calculate_debug_warp_slots,
    reset_global_queue,
    run_multi_iteration_flood_fill,
)
from utils import RTX_4060_CONFIG  # noqa: E402,F401


__all__ = [
    "RTX_4060_CONFIG",
    "calculate_debug_warp_slots",
    "create_global_queue_arrays",
    "reset_global_queue",
    "run_multi_iteration_flood_fill",
]
