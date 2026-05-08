import sys
from pathlib import Path
import unittest


MULTI_BLOCKS_DIR = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "gpu"
    / "single_blob"
    / "multi-blocks"
)
sys.path.insert(0, str(MULTI_BLOCKS_DIR))

import kernels_fixed


class DebugArraySizingTest(unittest.TestCase):
    def test_warp_usage_slots_match_launch_geometry(self):
        self.assertEqual(kernels_fixed.calculate_debug_warp_slots(48, 128), 192)
        self.assertEqual(kernels_fixed.calculate_debug_warp_slots(96, 512), 1536)

    def test_callers_do_not_hardcode_two_warps_per_block(self):
        for filename in ("main_optimized.py", "benchmark_optimizer.py"):
            source = (MULTI_BLOCKS_DIR / filename).read_text()

            self.assertNotIn("blocks_per_grid * 2", source)


if __name__ == "__main__":
    unittest.main()
