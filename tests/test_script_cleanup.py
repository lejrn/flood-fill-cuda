from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]

CORE_SCRIPTS = {
    "src/cpu/sequential.py",
    "src/common/flood_fill_semantics.py",
    "src/gpu/single_blob/single_block.py",
    "src/gpu/single_blob/multi-blocks/kernels_fixed.py",
    "src/gpu/single_blob/multi-blocks/main_optimized.py",
    "src/gpu/single_blob/multi-blocks/benchmark_optimizer.py",
    "src/gpu/single_blob/multi-blocks/debug_logging.py",
    "src/gpu/single_blob/multi-blocks/utils.py",
    "scripts/compare_cpu_gpu.py",
}

REDUNDANT_SCRIPTS = {
    "src/cpu/getting_started_with_numba.py",
    "src/gpu/getting_started_with_numba_gpu.py",
    "src/gpu/bfs_plus_scan.py",
    "src/gpu/scan_only.py",
    "src/gpu/single_blob/multi_blocks.py",
    "src/gpu/single_blob/multi_blocks_simple.py",
    "src/gpu/single_blob/multi-blocks/__init__.py",
    "src/gpu/single_blob/multi-blocks/analyze_expanded_results.py",
    "src/gpu/single_blob/multi-blocks/cleanup_directory.py",
    "src/gpu/single_blob/multi-blocks/create_milestones.py",
    "src/gpu/single_blob/multi-blocks/final_summary.py",
    "src/gpu/single_blob/multi-blocks/test_new_optimal_config.py",
}


class ScriptCleanupTest(unittest.TestCase):
    def test_core_scripts_are_kept(self):
        for relative_path in CORE_SCRIPTS:
            with self.subTest(path=relative_path):
                self.assertTrue((ROOT / relative_path).is_file())

    def test_redundant_experimental_scripts_are_removed(self):
        for relative_path in REDUNDANT_SCRIPTS:
            with self.subTest(path=relative_path):
                self.assertFalse((ROOT / relative_path).exists())


if __name__ == "__main__":
    unittest.main()
