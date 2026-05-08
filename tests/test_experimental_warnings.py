from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
KERNELS_FIXED = ROOT / "src" / "gpu" / "single_blob" / "multi-blocks" / "kernels_fixed.py"
MULTI_BLOCKS = ROOT / "src" / "gpu" / "single_blob" / "multi_blocks.py"


class ExperimentalWarningsTest(unittest.TestCase):
    def test_device_side_full_kernel_warns_about_grid_sync(self):
        source = KERNELS_FIXED.read_text()

        self.assertIn("WARNING: experimental", source)
        self.assertIn("no grid-wide synchronization", source)

    def test_legacy_multi_blocks_warns_about_grid_sync(self):
        source = MULTI_BLOCKS.read_text()

        self.assertIn("WARNING: experimental", source)
        self.assertIn("no grid-wide synchronization", source)


if __name__ == "__main__":
    unittest.main()
