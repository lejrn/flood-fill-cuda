"""Backward-compatible imports for the package-level semantics module."""

from flood_fill_cuda.common.flood_fill_semantics import (  # noqa: F401
    EXACT_RED,
    NEIGHBORS_4,
    NEIGHBORS_8,
    connected_red_mask,
    is_red_pixel,
    neighbor_offsets,
)
