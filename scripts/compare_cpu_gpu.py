"""Compare CPU BFS flood fill against the optimized Numba CUDA implementation.

This is a script-oriented runner. It creates a deterministic multi-blob scene,
colors every red object on CPU, then colors the same object seeds with the GPU
BFS implementation when CUDA is available.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
MULTI_BLOCKS_DIR = SRC_DIR / "gpu" / "single_blob" / "multi-blocks"
for path in (SRC_DIR, MULTI_BLOCKS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common.flood_fill_semantics import connected_red_mask, is_red_pixel  # noqa: E402


BACKGROUND = np.array([255, 255, 255], dtype=np.uint8)
CPU_COLORS = (
    np.array([0, 96, 255], dtype=np.uint8),
    np.array([0, 180, 96], dtype=np.uint8),
    np.array([255, 160, 0], dtype=np.uint8),
    np.array([160, 64, 255], dtype=np.uint8),
    np.array([255, 64, 128], dtype=np.uint8),
)


@dataclass
class FillResult:
    image: np.ndarray
    visited_mask: np.ndarray
    elapsed_ms: float
    blob_count: int
    pixels_colored: int


def create_synthetic_scene(size=512, blob_count=4, blob_radius=36):
    """Create a deterministic white image with separated exact-red blobs."""
    image = np.full((size, size, 3), BACKGROUND, dtype=np.uint8)
    expected_mask = np.zeros((size, size), dtype=bool)
    seeds = []

    margin = max(blob_radius + 4, size // (blob_count + 2))
    usable_span = max(1, size - 2 * margin)

    for idx in range(blob_count):
        row = margin + (idx * usable_span) // max(1, blob_count - 1)
        col = margin + ((idx * 2 + 1) * usable_span) // max(1, 2 * blob_count)
        seeds.append((row, col))

        row_min = max(0, row - blob_radius)
        row_max = min(size, row + blob_radius + 1)
        col_min = max(0, col - blob_radius)
        col_max = min(size, col + blob_radius + 1)

        for current_row in range(row_min, row_max):
            for current_col in range(col_min, col_max):
                d_row = current_row - row
                d_col = current_col - col
                if d_row * d_row + d_col * d_col <= blob_radius * blob_radius:
                    image[current_row, current_col] = [255, 0, 0]
                    expected_mask[current_row, current_col] = True

    return image, seeds, expected_mask


def run_cpu_all_blobs(image):
    """Scan the image and color every exact-red connected component on CPU."""
    output = image.copy()
    visited = np.zeros(image.shape[:2], dtype=bool)
    blob_count = 0

    start = time.perf_counter()
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            if visited[row, col] or not is_red_pixel(image[row, col]):
                continue

            component = connected_red_mask(image, (row, col), connectivity=8)
            visited |= component
            output[component] = CPU_COLORS[blob_count % len(CPU_COLORS)]
            blob_count += 1

    elapsed_ms = (time.perf_counter() - start) * 1000
    return FillResult(
        image=output,
        visited_mask=visited,
        elapsed_ms=elapsed_ms,
        blob_count=blob_count,
        pixels_colored=int(visited.sum()),
    )


def colorize_mask(mask, color=(255, 255, 255)):
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask] = np.array(color, dtype=np.uint8)
    return image


def colorize_block_gradient(mask, block_size=32):
    """Visualize mask coverage with a deterministic block-coordinate gradient."""
    image = np.full((*mask.shape, 3), BACKGROUND, dtype=np.uint8)
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return image

    max_block_row = max(1, mask.shape[0] // block_size)
    max_block_col = max(1, mask.shape[1] // block_size)

    for row, col in zip(rows, cols):
        block_row = row // block_size
        block_col = col // block_size
        image[row, col, 0] = min(255, 40 + block_row * 215 // max_block_row)
        image[row, col, 1] = min(255, 40 + block_col * 215 // max_block_col)
        image[row, col, 2] = min(255, 80 + (block_row + block_col) * 120 // (max_block_row + max_block_col))

    return image


def run_gpu_for_seeds(image, seeds, blocks_per_grid=48, threads_per_block=128, chunk_size=32):
    """Color all provided object seeds using the optimized multi-kernel GPU BFS."""
    from numba import cuda
    from debug_logging import create_global_queue_arrays
    from kernels_fixed import calculate_debug_warp_slots, reset_global_queue, run_multi_iteration_flood_fill

    if not cuda.is_available():
        return None

    output = image.copy()
    visited_total = np.zeros(image.shape[:2], dtype=bool)
    start = time.perf_counter()

    img_device = cuda.to_device(output)
    new_color_host = np.array([0, 0, 255], dtype=np.uint8)
    new_color_device = cuda.to_device(new_color_host)
    height, width = image.shape[:2]
    warp_slots = calculate_debug_warp_slots(blocks_per_grid, threads_per_block)

    for seed_idx, (row, col) in enumerate(seeds):
        current_host = img_device.copy_to_host()
        if not is_red_pixel(current_host[row, col]):
            continue

        visited_device = cuda.device_array((height, width), dtype=np.int32)
        visited_device[:] = 0
        global_queue_x, global_queue_y, global_queue_front, global_queue_rear = create_global_queue_arrays()
        debug_block_usage = cuda.device_array(blocks_per_grid, dtype=np.int32)
        debug_thread_usage = cuda.device_array(blocks_per_grid * threads_per_block, dtype=np.int32)
        debug_warp_usage = cuda.device_array(warp_slots, dtype=np.int32)
        debug_pixel_count = cuda.device_array(1, dtype=np.int32)

        debug_block_usage[:] = 0
        debug_thread_usage[:] = 0
        debug_warp_usage[:] = 0
        debug_pixel_count[:] = 0
        reset_global_queue(global_queue_front, global_queue_rear)

        new_color_host[0] = CPU_COLORS[seed_idx % len(CPU_COLORS)][0]
        new_color_host[1] = CPU_COLORS[seed_idx % len(CPU_COLORS)][1]
        new_color_device = cuda.to_device(new_color_host)

        run_multi_iteration_flood_fill(
            img_device,
            visited_device,
            row,
            col,
            width,
            height,
            new_color_device,
            global_queue_x,
            global_queue_y,
            global_queue_front,
            global_queue_rear,
            debug_block_usage,
            debug_thread_usage,
            debug_warp_usage,
            debug_pixel_count,
            blocks_per_grid=blocks_per_grid,
            threads_per_block=threads_per_block,
            chunk_size=chunk_size,
            max_iterations=height + width,
        )

        visited_total |= visited_device.copy_to_host().astype(bool)

    cuda.synchronize()
    output = img_device.copy_to_host()
    elapsed_ms = (time.perf_counter() - start) * 1000
    colored_mask = np.any(output != image, axis=2)

    return FillResult(
        image=output,
        visited_mask=colored_mask | visited_total,
        elapsed_ms=elapsed_ms,
        blob_count=len(seeds),
        pixels_colored=int(colored_mask.sum()),
    )


def save_image(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)


def run_comparison(args):
    image, seeds, expected_mask = create_synthetic_scene(
        size=args.size,
        blob_count=args.blobs,
        blob_radius=args.radius,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cpu_result = run_cpu_all_blobs(image)
    gpu_result = run_gpu_for_seeds(
        image,
        seeds,
        blocks_per_grid=args.blocks,
        threads_per_block=args.threads,
        chunk_size=args.chunk_size,
    )

    save_image(output_dir / "input_blobs.png", image)
    save_image(output_dir / "expected_mask.png", colorize_mask(expected_mask))
    save_image(output_dir / "cpu_colored_blobs.png", cpu_result.image)
    save_image(output_dir / "cpu_visited_mask.png", colorize_mask(cpu_result.visited_mask))
    save_image(output_dir / "block_gradient_visualization.png", colorize_block_gradient(expected_mask, args.block_visual_size))

    metrics = {
        "scene": {
            "size": args.size,
            "blob_count": args.blobs,
            "blob_radius": args.radius,
            "expected_red_pixels": int(expected_mask.sum()),
        },
        "cpu": {
            "elapsed_ms": cpu_result.elapsed_ms,
            "blob_count": cpu_result.blob_count,
            "pixels_colored": cpu_result.pixels_colored,
        },
        "gpu": None,
    }

    if gpu_result is not None:
        save_image(output_dir / "gpu_colored_blobs.png", gpu_result.image)
        save_image(output_dir / "gpu_visited_mask.png", colorize_mask(gpu_result.visited_mask))
        save_image(output_dir / "gpu_thread_color_visualization.png", gpu_result.image)
        metrics["gpu"] = {
            "elapsed_ms": gpu_result.elapsed_ms,
            "blob_count": gpu_result.blob_count,
            "pixels_colored": gpu_result.pixels_colored,
            "speedup_vs_cpu": cpu_result.elapsed_ms / gpu_result.elapsed_ms if gpu_result.elapsed_ms > 0 else None,
        }

    metrics_path = output_dir / "comparison_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Compare CPU and GPU BFS flood-fill implementations.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--blobs", type=int, default=4)
    parser.add_argument("--radius", type=int, default=36)
    parser.add_argument("--blocks", type=int, default=48)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--block-visual-size", type=int, default=32)
    parser.add_argument("--output-dir", default="images/results/cpu_gpu_comparison")
    return parser.parse_args()


def main():
    metrics = run_comparison(parse_args())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
