import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_cpu_gpu


class CompareCpuGpuTest(unittest.TestCase):
    def test_synthetic_scene_contains_requested_blobs(self):
        image, seeds, expected_mask = compare_cpu_gpu.create_synthetic_scene(
            size=32,
            blob_count=3,
            blob_radius=3,
        )

        self.assertEqual(image.shape, (32, 32, 3))
        self.assertEqual(len(seeds), 3)
        self.assertEqual(expected_mask.dtype, np.bool_)
        self.assertGreater(expected_mask.sum(), 0)

    def test_cpu_flood_fill_colors_all_exact_red_objects(self):
        image = np.full((8, 8, 3), 255, dtype=np.uint8)
        image[1:3, 1:3] = [255, 0, 0]
        image[5:7, 5:7] = [255, 0, 0]

        result = compare_cpu_gpu.run_cpu_all_blobs(image)

        self.assertEqual(result.blob_count, 2)
        self.assertEqual(result.visited_mask.sum(), 8)
        self.assertFalse(np.any(np.all(result.image == [255, 0, 0], axis=2)))
        self.assertGreater(result.elapsed_ms, 0)

    def test_colorize_block_gradient_is_deterministic(self):
        mask = np.array([[True, False], [True, True]])
        image = compare_cpu_gpu.colorize_block_gradient(mask, block_size=1)

        self.assertEqual(image.shape, (2, 2, 3))
        self.assertTrue(np.array_equal(image[0, 1], [255, 255, 255]))
        self.assertFalse(np.array_equal(image[0, 0], image[1, 1]))


if __name__ == "__main__":
    unittest.main()
