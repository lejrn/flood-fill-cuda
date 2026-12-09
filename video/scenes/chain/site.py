"""The intro's camera network: a city seen as a map, lookout points on
its border with two to four cameras each, a server in the middle, and
the cameras' frames streaming to it (i1_compare).

An illustration: no such network exists. The map is Indianapolis, drawn
from OpenStreetMap data (`assets/make_city_map_osm.py`; the credit is in
the scene's caption and in the notices), and `CITY_MAP=city_map` swaps in
the made-up city of `assets/make_city_map.py`. What is measured is the frame the cameras make
together (ch09's `cameras_80`); the scene draws that as a wall beside
the city.

World (x east, y north, z up), drawn through `iso` like every other part
of the cut: the map lies on the plate [0, W] x [0, D] at z = 0, one
world unit to 2.5 km. A lookout is a post with a camera head for every
bearing in the map's meta.json; the server is the video's own machine
(the CPU and GPU boards, at rest) at the city's centre.

Every part is its own mobject, so a scene fades them in one by one:
plate, map, lookouts (one group each, in border order), drones, server
parts, links, pulses.
"""
from __future__ import annotations

import json
import os

import numpy as np
from manim import Dot, Line, VGroup
from PIL import Image

from scenes.chain import die as dz
from scenes.chain import iso
from scenes.chain import machine as mc
from scenes.chain.iso import Box, Placement
from scenes.style import ASSETS, GRID, INK, TEAL

MAP = ASSETS / os.environ.get("CITY_MAP", "city_map_osm")     # city_map_osm (Indianapolis) or city_map (made up)
SLAB = 0.15
SKY = 2.0                   # the drones fly under this height
POST_W, POST_H = 0.07, 0.42
HEAD, REACH = 0.11, 0.12    # a camera head's size, and how far it sits from its post
PLATE = "#10161c"           # the machine's board colour: one material for every plate
POST = "#7d8792"
HEAD_COL = "#d7dee6"
SERVER_SHARE = 0.26         # of the site's box
PULSE_HZ = 0.7              # trips per second from a lookout to the server
N_DRONES = 16
Z_PLATE, Z_MAP, Z_FAR, Z_LINK, Z_SERVER, Z_NEAR, Z_SKY = 20.0, 21.0, 24.0, 30.0, 100.0, 320.0, 330.0


class Site:
    def __init__(self, centre, size, seed: int = 7):
        self.meta = meta = json.loads((MAP / "meta.json").read_text(encoding="utf-8"))
        wpx, hpx = meta["size_px"]
        self.W, self.D = W, D = wpx / 100.0, hpx / 100.0
        P = iso.proj()
        self.pl = pl = Placement.fit(P, (0, 0, -SLAB), (W, D, SKY), centre, size)

        def faces(boxes, z: float) -> VGroup:
            g = iso.draw(boxes, pl)
            for m in g:
                m.set_z_index(z)
            return g

        self.plate = faces([Box(0, 0, -SLAB, W, D, SLAB, PLATE, stroke=GRID, stroke_width=1.5)], Z_PLATE)
        raster = np.asarray(Image.open(MAP / "map.png").convert("RGBA"))
        self.map = mc.plane_image(raster, pl, dz.R(0.0, 0.0, W, D), 0.0, ("city_map", meta["seed"]))
        self.map.set_z_index(Z_MAP)

        # the lookouts: a post, and a camera head for each bearing
        self.spots = [(q["px"][0] / 100.0, (hpx - q["px"][1]) / 100.0) for q in meta["lookouts"]]
        mid = P.depth((W / 2, D / 2, 0.0))
        self.lookouts = []
        for (x, y), q in zip(self.spots, meta["lookouts"]):
            z = Z_NEAR if P.depth((x, y, 0.0)) < mid else Z_FAR       # the near side draws over the server
            boxes = [Box(x - POST_W / 2, y - POST_W / 2, 0, POST_W, POST_W, POST_H, POST)]
            for b in np.radians(q["bearings"]):                        # 0 = north (+y), clockwise
                hx, hy = x + REACH * np.sin(b), y + REACH * np.cos(b)
                boxes.append(Box(hx - HEAD / 2, hy - HEAD / 2, POST_H - HEAD / 2, HEAD, HEAD, HEAD, HEAD_COL))
            self.lookouts.append(faces(boxes, z))

        # the server: the video's machine at rest, small, at the city's centre
        c = pl.to_frame([[W / 2, D / 2, 0.0]])[0]
        self.server = mc.build(mc.Spec(), mc.placement(P, c, (size[0] * SERVER_SHARE, size[1] * SERVER_SHARE)),
                               z0=Z_SERVER)

        # every lookout's frames run to the server: a faint line and a pulse
        # on it (the pulse dives under the boards: it arrives)
        self.p0 = pl.to_frame([[x, y, POST_H] for x, y in self.spots])
        self.p1 = c + np.array([0.0, 0.12 * size[1] * SERVER_SHARE, 0.0])
        self.links = VGroup(*[Line(p, self.p1, stroke_color=TEAL, stroke_width=1.2) for p in self.p0])
        self.links.set_stroke(opacity=0.22)
        self.pulses = VGroup(*[Dot(p, radius=0.04, color=TEAL) for p in self.p0])
        for m in (*self.links, *self.pulses):
            m.set_z_index(Z_LINK)
        rng = np.random.default_rng(seed)
        self.phase = rng.random(len(self.spots))
        self.t = 0.0
        self.streaming = False

        # the nearest pair of neighbours on screen, for a "3 km" mark
        km = meta["km_per_px"] * 100.0
        n = len(self.spots)
        i = min(range(n), key=lambda j: self.p0[j][1] + self.p0[(j + 1) % n][1])
        a, b = np.array(self.spots[i]), np.array(self.spots[(i + 1) % n])
        self.gap_km = float(np.linalg.norm(a - b)) * km
        self.gap_ends = pl.to_frame([[*a, 0.02], [*b, 0.02]])

        # a few drones over the city, drifting
        self.base = np.column_stack([rng.uniform(2.5, W - 2.5, N_DRONES), rng.uniform(1.5, D - 1.5, N_DRONES),
                                     rng.uniform(1.1, SKY - 0.2, N_DRONES)])
        self.spin = rng.uniform(0.5, 1.1, N_DRONES) * rng.choice([-1.0, 1.0], N_DRONES)
        self.turn = rng.uniform(0.0, 2 * np.pi, N_DRONES)
        self.drones = VGroup(*[Dot(p, radius=0.028, color=INK) for p in self._drone_points()])
        for m in self.drones:
            m.set_z_index(Z_SKY)

    # ---- motion (updaters on the groups themselves)
    def _drone_points(self) -> np.ndarray:
        ang = self.turn + self.spin * self.t
        pts = self.base + 0.35 * np.column_stack([np.cos(ang), np.sin(ang), 0.2 * np.sin(1.7 * ang)])
        return self.pl.to_frame(pts)

    def _tick_pulses(self, m, dt: float) -> None:
        self.t += dt
        s = (self.t * PULSE_HZ + self.phase) % 1.0
        for d, a, k in zip(m, self.p0, s):
            d.move_to(a + (self.p1 - a) * k)

    def _tick_drones(self, m, dt: float) -> None:
        if not self.streaming:              # the pulses' updater owns the clock once it runs
            self.t += dt
        for d, p in zip(m, self._drone_points()):
            d.move_to(p)

    def fly(self) -> None:
        self.drones.add_updater(self._tick_drones)

    def stream(self) -> None:
        self.streaming = True
        self.pulses.add_updater(self._tick_pulses)

    def stop(self) -> None:
        self.drones.clear_updaters()
        self.pulses.clear_updaters()
