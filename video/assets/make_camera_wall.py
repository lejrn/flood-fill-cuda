"""The intro's camera wall: the 80 cameras of the measured frame, as one picture.

    ../.venv/bin/python assets/make_camera_wall.py      (from video/)

The intro shows a site guarded by 80 full HD cameras and the frame they
make together (i1_compare). That frame was measured: ch09's benchmark
scene `cameras_80` lays 80 drone masks, each scaled to 1080 x 1920, 10 to
a row (session ch09_20261208T175349Z, which records every mask's file and
SHA-1). This script draws the same 80 masks in the same order, each
shrunk to a cell, and writes assets/cameras_wall/:

    frame_000.png ... frame_080.png   the wall with its first k cameras in
    meta.json                         the session, the files, the checks

Frame k is what `stage.Replay` shows while the cameras' frames arrive.
The masks are checked against the session's SHA-1 list, so the wall is
the measured frame's cameras and nothing else.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
MASKS = HERE / "drones_mask"
OUT = HERE / "cameras_wall"
SESSION = (HERE.parents[1] / "src" / "flood_fill_cuda" / "results" / "ch09_cpu_nthreads" / "benchmark_results"
           / "ch09_20261208T175349Z.json")
SCENE = "cameras_80"
CELL = (54, 96)             # a camera on the wall, px (9:16, as the footage)
GUTTER = 2
BG = (11, 15, 20)           # style.BG
EMPTY = (22, 28, 36)        # a camera whose frame has not arrived
SKY = (0, 0, 0)             # the filter's black


def cell(path: Path) -> np.ndarray:
    """A mask as a cell: grown a little first, so a drone of a few pixels
    still shows at a tenth of the size."""
    m = Image.open(path).convert("L").filter(ImageFilter.MaxFilter(5))
    small = np.asarray(m.resize(CELL, Image.BOX), dtype=np.float32) / 255.0
    a = np.clip(small * 1.5, 0.0, 1.0)[..., None]
    return (np.array(SKY) * (1 - a) + 255 * a).astype(np.uint8)


def main() -> None:
    session = json.loads(SESSION.read_text(encoding="utf-8"))
    inp = session["settings"]["inputs"][SCENE]
    cols, rows, frames = inp["cols"], inp["rows"], inp["frames"]
    for f in frames:
        sha = hashlib.sha1((MASKS / f["file"]).read_bytes()).hexdigest()
        if sha != f["sha1"]:
            raise SystemExit(f"{f['file']}: not the mask the session measured")
    cw, ch = CELL
    w, h = cols * cw + (cols - 1) * GUTTER, rows * ch + (rows - 1) * GUTTER
    wall = np.empty((h, w, 3), np.uint8)
    wall[:] = BG
    spots = []
    for i in range(len(frames)):
        x0, y0 = (i % cols) * (cw + GUTTER), (i // cols) * (ch + GUTTER)
        spots.append((x0, y0))
        wall[y0:y0 + ch, x0:x0 + cw] = EMPTY
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("frame_*.png"):
        old.unlink()
    Image.fromarray(wall).save(OUT / "frame_000.png")
    for i, f in enumerate(frames):
        x0, y0 = spots[i]
        wall[y0:y0 + ch, x0:x0 + cw] = cell(MASKS / f["file"])
        Image.fromarray(wall).save(OUT / f"frame_{i + 1:03d}.png")
    (OUT / "meta.json").write_text(json.dumps({
        "session": session["session"], "scene": SCENE, "cameras": len(frames), "cols": cols, "rows": rows,
        "camera_size": inp["camera_size"], "n_blobs": inp["n_blobs"], "wall_px": [w, h], "cell_px": list(CELL),
        "files": [f["file"] for f in frames], "sha1_checked": True}, indent=1), encoding="utf-8")
    print(f"{len(frames) + 1} frames of {w} x {h} -> {OUT}")


if __name__ == "__main__":
    main()
