import sys
import unittest
from pathlib import Path

import tomli


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))


class PackageLayoutTest(unittest.TestCase):
    def test_project_declares_importable_package(self):
        config = tomli.loads((ROOT / "pyproject.toml").read_text())

        self.assertTrue(config["tool"]["poetry"]["package-mode"])
        self.assertIn(
            {"include": "flood_fill_cuda", "from": "src"},
            config["tool"]["poetry"]["packages"],
        )

    def test_package_exports_version_and_semantics(self):
        import flood_fill_cuda
        from flood_fill_cuda.common.flood_fill_semantics import is_red_pixel

        self.assertEqual(flood_fill_cuda.__version__, "0.3.0")
        self.assertTrue(is_red_pixel([255, 0, 0]))

    def test_multi_block_facade_exports_supported_api(self):
        from flood_fill_cuda.gpu import multi_blocks

        self.assertEqual(multi_blocks.calculate_debug_warp_slots(48, 128), 192)
        self.assertIn("threads_per_block", multi_blocks.RTX_4060_CONFIG)
        self.assertTrue(callable(multi_blocks.run_multi_iteration_flood_fill))
        self.assertTrue(callable(multi_blocks.create_global_queue_arrays))


if __name__ == "__main__":
    unittest.main()
