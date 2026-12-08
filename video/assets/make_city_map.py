"""The intro's city: a made-up metropolitan area, drawn as a dark map, with
lookout points on its border.

    ../.venv/bin/python assets/make_city_map.py      (from video/)

The intro guards a city with cameras (i1_compare). The user asked for a
map that reads as a real place: a big city with towns around it, lookout
points along its border at least 3 km apart, and two to four cameras on
each point, looking in different directions.

The city is invented (seeded, drawn here): no real place, no map data
from anyone. The map is 40 x 25 km at 25 m a pixel: a coast, a river, a
dense centre, seven towns, street grids by district, ring roads and
roads between the centres, parks. The border is a closed curve around
the built-up area; the lookout points are spaced evenly along it.

Writes assets/city_map/:

    map.png      the map (RGBA, row 0 = north)
    meta.json    the scale, the border's length, every point (pixel, km,
                 its cameras and their compass bearings), the least
                 distance between two points, the camera total
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "city_map"
W, H = 1600, 1000
KM_PER_PX = 0.025                   # 40 x 25 km
POINTS = 26
CAMERAS = 80                        # the measured frame: ch09's cameras_80
MIN_KM = 3.0
SEED = 11

LAND = (15, 21, 27)
BUILT = (28, 37, 48)
STREET = (52, 65, 80)
ROAD = (86, 102, 122)
HIGHWAY = (128, 146, 168)
WATER = (9, 24, 36)
SHORE = (24, 55, 76)
PARK = (17, 36, 29)
BORDER = (42, 161, 152)             # style.TEAL

CENTRE = (850, 500, 230, 170, 1.0)  # x, y, sigma x, sigma y, weight
TOWNS = ((420, 250, 70, 60, 0.8), (1250, 230, 80, 60, 0.8), (1330, 690, 85, 70, 0.8), (520, 790, 75, 60, 0.8),
         (900, 190, 60, 45, 0.7), (1010, 810, 65, 50, 0.7), (1420, 455, 50, 45, 0.6))


def smooth_noise(rng, sigma: float) -> np.ndarray:
    a = rng.integers(0, 256, (H, W), dtype=np.uint8)
    b = np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32)
    return (b - b.mean()) / (b.std() + 1e-6)


def border_curve(n: int = 4000) -> np.ndarray:
    """The metropolitan border: a wavy ellipse around the built-up area."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + 0.07 * np.sin(3 * t + 1.0) + 0.05 * np.sin(5 * t + 2.0)
    return np.column_stack([880 + 640 * k * np.cos(t), 500 + 400 * k * np.sin(t)])


def lookout_points(curve: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    want = (np.arange(n) + 0.5) * seg.sum() / n
    return curve[np.searchsorted(s, want)]


def camera_counts(rng, n: int, total: int) -> list[int]:
    """Two to four cameras a point, `total` in all."""
    counts = [3] * n
    extra = total - 3 * n
    order = list(rng.permutation(n))
    for i in order[:abs(extra)]:
        counts[i] += 1 if extra > 0 else -1
    # a few points trade a camera, so all three sizes show
    for a, b in zip(order[abs(extra)::2][:4], order[abs(extra) + 1::2][:4]):
        counts[a] += 1
        counts[b] -= 1
    assert sum(counts) == total and min(counts) >= 2 and max(counts) <= 4
    return counts


def bearings(count: int, outward: float) -> list[float]:
    """Compass bearings (degrees, 0 = north, clockwise). Four cameras look
    north, east, south and west; fewer fan out around the way out of the city."""
    if count == 4:
        return [0.0, 90.0, 180.0, 270.0]
    spread = (-60.0, 0.0, 60.0) if count == 3 else (-45.0, 45.0)
    return [round((outward + d) % 360.0, 1) for d in spread]


def main() -> None:
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # ---- water: a coast in the west, a river from the east to the sea
    coast_line = 165 + 50 * np.sin(yy / 160) + 24 * np.sin(yy / 53 + 1.0)
    coast = coast_line + 10 * smooth_noise(rng, 30)
    sea = xx < coast
    rx = np.arange(0, W, 2, dtype=np.float32)
    ry = 420 + 180 * (1 - rx / W) + 38 * np.sin(rx / 95) + 14 * np.sin(rx / 37 + 2.0)
    river_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(river_img).line(list(zip(rx.tolist(), ry.tolist())), fill=255, width=9, joint="curve")
    river = np.asarray(river_img.filter(ImageFilter.GaussianBlur(1.2))) > 110
    water = sea | river
    shore = np.asarray(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0

    # ---- built-up land: the centre and the towns
    dens = np.zeros((H, W), np.float32)
    for cx, cy, sx, sy, wgt in (CENTRE, *TOWNS):
        dens += wgt * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
    built = (dens + 0.10 * smooth_noise(rng, 14) > 0.30) & ~water
    park = (smooth_noise(rng, 22) > 1.45) & built

    # ---- streets: a grid for every district, each at its own angle
    k = 44
    seeds = np.column_stack([rng.uniform(0, W, k), rng.uniform(0, H, k)]).astype(np.float32)
    district = np.zeros((H, W), np.int32)
    best = np.full((H, W), np.inf, np.float32)
    for i, (sx, sy) in enumerate(seeds):
        d = (xx - sx) ** 2 + (yy - sy) ** 2
        closer = d < best
        district[closer], best[closer] = i, d[closer]
    ang = rng.uniform(0, np.pi / 2, k).astype(np.float32)[district]
    step = rng.uniform(9, 14, k).astype(np.float32)[district]
    u = xx * np.cos(ang) + yy * np.sin(ang)
    v = -xx * np.sin(ang) + yy * np.cos(ang)
    street = ((np.mod(u, step) < 1.0) | (np.mod(v, step) < 1.0)) & built & ~park

    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = LAND
    rgb[built] = BUILT
    rgb[park] = PARK
    rgb[street] = STREET
    rgb[shore & ~water] = SHORE
    rgb[water] = WATER
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    # ---- roads: centre to every town, two rings, a coast road
    def road(pts, color, width):
        draw.line([tuple(map(float, p)) for p in pts], fill=color, width=width, joint="curve")

    c = np.array(CENTRE[:2], float)
    for cx, cy, *_ in TOWNS:
        t = np.array([cx, cy], float)
        mid = (c + t) / 2 + rng.normal(0, 28, 2)
        s = np.linspace(0, 1, 40)[:, None]
        road((1 - s) ** 2 * c + 2 * s * (1 - s) * mid + s ** 2 * t, ROAD, 2)
    for rxr, ryr, col, wd in ((300, 215, HIGHWAY, 3), (560, 350, ROAD, 2)):
        a = np.linspace(0, 2 * np.pi, 240)
        ring = np.column_stack([c[0] + rxr * np.cos(a) * (1 + 0.04 * np.sin(4 * a)), c[1] + ryr * np.sin(a)])
        road(ring[ring[:, 0] > coast[np.clip(ring[:, 1].astype(int), 0, H - 1), 0] + 12], col, wd)
    ys = np.arange(0, H, 8)
    road(np.column_stack([coast_line[ys, 0] + 34, ys]), HIGHWAY, 3)
    rgb = np.asarray(img).copy()
    rgb[water] = WATER                      # bridges aside, roads do not run on water
    rgb[river & ~sea & (np.abs(xx - c[0]) < 6)] = HIGHWAY       # one bridge at the centre

    # ---- the border and the lookout points
    curve = border_curve()
    pts = lookout_points(curve, POINTS)
    gaps = [float(np.linalg.norm(pts[i] - pts[j])) * KM_PER_PX for i in range(POINTS) for j in range(i)]
    if min(gaps) < MIN_KM:
        raise SystemExit(f"two lookout points are {min(gaps):.2f} km apart")
    img = Image.fromarray(rgb).convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for i in range(0, len(curve), 24):                          # dashed
        od.line([tuple(curve[j % len(curve)]) for j in range(i, i + 14)], fill=(*BORDER, 150), width=2)
    for x, y in pts:
        od.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(*BORDER, 220), width=2)
    img = Image.alpha_composite(img, over)

    counts = camera_counts(rng, POINTS, CAMERAS)
    centre = curve.mean(axis=0)
    meta_pts = []
    for (x, y), n in zip(pts, counts):
        out = float(np.degrees(np.arctan2(x - centre[0], -(y - centre[1]))) % 360.0)     # 0 = north (up)
        meta_pts.append({"px": [round(float(x), 1), round(float(y), 1)],
                         "km": [round(float(x) * KM_PER_PX, 2), round(float(H - y) * KM_PER_PX, 2)],
                         "cameras": n, "bearings": bearings(n, out)})
    seg = np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)
    OUT.mkdir(exist_ok=True)
    img.save(OUT / "map.png")
    (OUT / "meta.json").write_text(json.dumps({
        "made_up": True, "seed": SEED,
        "note": "an illustration: the city is made up, no such network was filmed", "size_px": [W, H], "km_per_px": KM_PER_PX,
        "size_km": [W * KM_PER_PX, H * KM_PER_PX], "border_km": round(float(seg.sum()) * KM_PER_PX, 1),
        "points": POINTS, "cameras": sum(counts), "least_gap_km": round(min(gaps), 2),
        "cameras_per_point": sorted(set(counts)), "lookouts": meta_pts}, indent=1), encoding="utf-8")
    print(f"{W} x {H} px, {W * KM_PER_PX:.0f} x {H * KM_PER_PX:.0f} km; border {seg.sum() * KM_PER_PX:.1f} km; "
          f"{POINTS} points, least gap {min(gaps):.2f} km; cameras {sum(counts)} "
          f"({counts.count(2)} x 2, {counts.count(3)} x 3, {counts.count(4)} x 4) -> {OUT}")


if __name__ == "__main__":
    main()
