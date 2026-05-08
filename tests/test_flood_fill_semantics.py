import importlib
import sys
import unittest
from pathlib import Path

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))
MULTI_BLOCKS_DIR = SRC_DIR / "gpu" / "single_blob" / "multi-blocks"
sys.path.insert(0, str(MULTI_BLOCKS_DIR))


class FloodFillSemanticsTest(unittest.TestCase):
    def test_exact_red_matches_cuda_semantics(self):
        from common.flood_fill_semantics import is_red_pixel

        self.assertTrue(is_red_pixel(np.array([255, 0, 0], dtype=np.uint8)))
        self.assertFalse(is_red_pixel(np.array([254, 0, 0], dtype=np.uint8)))
        self.assertFalse(is_red_pixel(np.array([255, 1, 0], dtype=np.uint8)))

    def test_neighbor_offsets_make_connectivity_explicit(self):
        from common.flood_fill_semantics import neighbor_offsets

        self.assertEqual(set(neighbor_offsets(4)), {(0, 1), (1, 0), (0, -1), (-1, 0)})
        self.assertEqual(len(neighbor_offsets(8)), 8)
        self.assertIn((1, 1), neighbor_offsets(8))

    def test_connected_red_mask_uses_row_col_coordinates(self):
        from common.flood_fill_semantics import connected_red_mask

        image = np.full((3, 3, 3), 255, dtype=np.uint8)
        image[0, 0] = [255, 0, 0]
        image[1, 1] = [255, 0, 0]
        image[2, 2] = [255, 0, 0]

        mask_4 = connected_red_mask(image, (0, 0), connectivity=4)
        mask_8 = connected_red_mask(image, (0, 0), connectivity=8)

        self.assertEqual(mask_4.sum(), 1)
        self.assertEqual(mask_8.sum(), 3)
        self.assertTrue(mask_8[2, 2])

    def test_connected_red_mask_rejects_background_start(self):
        from common.flood_fill_semantics import connected_red_mask

        image = np.full((2, 2, 3), 255, dtype=np.uint8)

        self.assertFalse(connected_red_mask(image, (0, 0), connectivity=8).any())

    def test_cpu_sequential_import_has_no_side_effects_and_uses_exact_red(self):
        sequential = importlib.import_module("cpu.sequential")

        self.assertTrue(sequential.is_red(np.array([255, 0, 0], dtype=np.uint8)))
        self.assertFalse(sequential.is_red(np.array([254, 0, 0], dtype=np.uint8)))

    def test_gpu_direction_constants_match_shared_eight_connectivity(self):
        from common.flood_fill_semantics import neighbor_offsets
        import utils

        gpu_offsets = list(zip(utils.DX_host.tolist(), utils.DY_host.tolist()))

        self.assertEqual(gpu_offsets, list(neighbor_offsets(8)))


if __name__ == "__main__":
    unittest.main()
