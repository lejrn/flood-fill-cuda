"""The intro's city, from a real map: Indianapolis and the towns around
it, drawn in the made-up map's style, with the same lookout points.

    ../.venv/bin/python assets/make_city_map_osm.py      (from video/)

The user asked for a real city beside the invented one
(`make_city_map.py`), somewhere in the United States. Indianapolis fits
the story: a big city inside a ring road, towns around it. The border
drawn here runs a little outside the ring road, 85 km round, so lookout
points 3 km apart ring it with 26 points.

Map data: OpenStreetMap contributors, under the ODbL
(https://www.openstreetmap.org/copyright). The picture made here is a
produced work and must carry the credit "© OpenStreetMap contributors"
wherever it is shown; the scene's caption says it (meta.json "note").

Input, assets/city_osm/ (gitignored, fetched once from an Overpass API
server with the query in QUERY, the box in BBOX):

    major.json        roads from tertiary up, rivers, water
    streets_N.json    residential streets, in tiles (any that are there)

Writes assets/city_map_osm/map.png and meta.json, in the layout of
assets/city_map/. The lookout network is an illustration: it does not
exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from make_city_map import (BORDER, BUILT, HIGHWAY, LAND, ROAD, STREET, WATER, bearings, camera_counts,
                           lookout_points)

HERE = Path(__file__).resolve().parent
SRC = HERE / "city_osm"
OUT = HERE / "city_map_osm"
PLACE = "Indianapolis, Indiana, USA"
BBOX = (39.6335, -86.4160, 39.9035, -85.9000)       # south, west, north, east
CENTRE = (39.7684, -86.1581)                        # Monument Circle
QUERY = ('way[highway~"^(motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link)$"](BBOX);'
         'way[waterway~"^(river|canal)$"](BBOX); way[natural=water](BBOX); relation[natural=water](BBOX); '
         'and, for the streets: way[highway~"^(residential|unclassified|living_street)$"](BBOX); out skel geom;')
KM_PER_PX = 0.025
RADII_KM = (13.6, 13.2)                             # the border: about the ring road
POINTS, CAMERAS, MIN_KM, SEED = 26, 80, 3.0, 12

S, W_, N, E = BBOX
KM_X = (E - W_) * np.cos(np.radians((S + N) / 2)) * 111.32
KM_Y = (N - S) * 110.57
W, H = int(round(KM_X / KM_PER_PX)), int(round(KM_Y / KM_PER_PX))


def px(lat: float, lon: float) -> tuple[float, float]:
    return (lon - W_) / (E - W_) * W, (N - lat) / (N - S) * H


def line(geom) -> list:
    return [px(p["lat"], p["lon"]) for p in geom]


def border_curve(n: int = 4000) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + 0.05 * np.sin(3 * t + 1.0) + 0.04 * np.sin(5 * t + 2.0)
    cx, cy = px(*CENTRE)
    return np.column_stack([cx + RADII_KM[0] / KM_PER_PX * k * np.cos(t), cy + RADII_KM[1] / KM_PER_PX * k * np.sin(t)])


def main() -> None:
    major = json.loads((SRC / "major.json").read_text(encoding="utf-8"))["elements"]
    tiles = sorted(SRC.glob("streets_*.json"))
    streets, used = [], []
    for t in tiles:
        try:
            streets += json.loads(t.read_text(encoding="utf-8"))["elements"]
            used.append(t.name)
        except ValueError:
            print(f"skipped {t.name}: not a result")

    # ---- the streets, and built-up land where they are dense
    st = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(st)
    for e in streets:
        if e.get("geometry"):
            sd.line(line(e["geometry"]), fill=255, width=1)
    dense = np.asarray(st.filter(ImageFilter.GaussianBlur(7)), dtype=np.float32) > 18

    rgb = np.empty((H, W, 3), np.uint8)
    rgb[:] = LAND
    rgb[dense] = BUILT
    rgb[np.asarray(st) > 0] = STREET
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    # ---- water under the roads
    for e in major:
        tags = e.get("tags", {})
        if tags.get("natural") == "water":
            rings = [e["geometry"]] if e["type"] == "way" else [
                m["geometry"] for m in e.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
            for g in rings:
                if len(g) >= 3:
                    draw.polygon(line(g), fill=WATER)
    for e in major:
        kind = e.get("tags", {}).get("waterway")
        if kind and e.get("geometry"):
            draw.line(line(e["geometry"]), fill=WATER, width=6 if kind == "river" else 3, joint="curve")

    # ---- the roads, small to large
    style = {"tertiary": (ROAD, 1), "secondary": (ROAD, 2), "primary": (ROAD, 2), "trunk": (HIGHWAY, 2),
             "trunk_link": (HIGHWAY, 1), "motorway_link": (HIGHWAY, 1), "motorway": (HIGHWAY, 3)}
    for kind in style:
        col, wd = style[kind]
        for e in major:
            if e.get("tags", {}).get("highway") == kind and e.get("geometry"):
                draw.line(line(e["geometry"]), fill=col, width=wd, joint="curve")

    # ---- the border and the lookout points
    curve = border_curve()
    pts = lookout_points(curve, POINTS)
    gaps = [float(np.linalg.norm(pts[i] - pts[j])) * KM_PER_PX for i in range(POINTS) for j in range(i)]
    if min(gaps) < MIN_KM:
        raise SystemExit(f"two lookout points are {min(gaps):.2f} km apart")
    img = img.convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for i in range(0, len(curve), 24):
        od.line([tuple(curve[j % len(curve)]) for j in range(i, i + 14)], fill=(*BORDER, 170), width=2)
    for x, y in pts:
        od.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(*BORDER, 230), width=2)
    img = Image.alpha_composite(img, over)

    rng = np.random.default_rng(SEED)
    counts = camera_counts(rng, POINTS, CAMERAS)
    centre = curve.mean(axis=0)
    look = []
    for (x, y), n in zip(pts, counts):
        out = float(np.degrees(np.arctan2(x - centre[0], -(y - centre[1]))) % 360.0)
        look.append({"px": [round(float(x), 1), round(float(y), 1)],
                     "km": [round(float(x) * KM_PER_PX, 2), round(float(H - y) * KM_PER_PX, 2)],
                     "cameras": n, "bearings": bearings(n, out)})
    seg = np.linalg.norm(np.roll(curve, -1, axis=0) - curve, axis=1)
    OUT.mkdir(exist_ok=True)
    img.save(OUT / "map.png")
    (OUT / "meta.json").write_text(json.dumps({
        "made_up": False, "place": PLACE, "seed": SEED, "bbox": list(BBOX),
        "credit": "© OpenStreetMap contributors", "licence": "ODbL, https://www.openstreetmap.org/copyright",
        "note": "an illustration: no such network exists. Map data © OpenStreetMap contributors",
        "street_tiles": used, "size_px": [W, H], "km_per_px": KM_PER_PX,
        "size_km": [round(KM_X, 1), round(KM_Y, 1)], "border_km": round(float(seg.sum()) * KM_PER_PX, 1),
        "points": POINTS, "cameras": sum(counts), "least_gap_km": round(min(gaps), 2),
        "cameras_per_point": sorted(set(counts)), "lookouts": look}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{PLACE}: {W} x {H} px, {KM_X:.1f} x {KM_Y:.1f} km; {len(streets):,} streets from {len(used)} tile(s); "
          f"border {seg.sum() * KM_PER_PX:.1f} km; {POINTS} points, least gap {min(gaps):.2f} km; "
          f"cameras {sum(counts)} -> {OUT}")


if __name__ == "__main__":
    main()
