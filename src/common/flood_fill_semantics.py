from collections import deque

import numpy as np


EXACT_RED = np.array([255, 0, 0], dtype=np.uint8)

NEIGHBORS_4 = ((0, 1), (1, 0), (0, -1), (-1, 0))
NEIGHBORS_8 = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)


def is_red_pixel(pixel):
    """Return True when a pixel matches the CUDA exact-red convention."""
    return bool(np.array_equal(np.asarray(pixel, dtype=np.uint8), EXACT_RED))


def neighbor_offsets(connectivity=8):
    """Return row/column neighbor offsets for 4- or 8-connected flood fill."""
    if connectivity == 4:
        return NEIGHBORS_4
    if connectivity == 8:
        return NEIGHBORS_8
    raise ValueError("connectivity must be 4 or 8")


def connected_red_mask(image, start, connectivity=8):
    """
    Return a boolean mask for the exact-red component reached from start.

    Coordinates are consistently represented as (row, col), matching NumPy's
    image[row, col] indexing.
    """
    img = np.asarray(image)
    height, width = img.shape[:2]
    start_row, start_col = start
    mask = np.zeros((height, width), dtype=bool)

    if not (0 <= start_row < height and 0 <= start_col < width):
        return mask
    if not is_red_pixel(img[start_row, start_col]):
        return mask

    offsets = neighbor_offsets(connectivity)
    queue = deque([(start_row, start_col)])
    mask[start_row, start_col] = True

    while queue:
        row, col = queue.popleft()

        for d_row, d_col in offsets:
            next_row = row + d_row
            next_col = col + d_col
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if mask[next_row, next_col]:
                continue
            if not is_red_pixel(img[next_row, next_col]):
                continue

            mask[next_row, next_col] = True
            queue.append((next_row, next_col))

    return mask
