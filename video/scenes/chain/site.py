"""The intro's camera network: a fenced site, cameras on its fence, a
server in the middle, and their frames streaming to it (i1_compare).

An illustration: no such network was filmed. What is measured is the
frame the cameras make together (ch09's `cameras_80`); the scene draws
that as a wall beside the site.

World (x right, y away from the viewer, z up), drawn through `iso` like
every other part of the cut: the ground plate is [0, W] x [0, D] at
z = 0, the fence runs INSET inside its edge, the cameras stand on the
fence, evenly spaced, and the server is the video's own machine (the CPU
and GPU boards, at rest) at the plate's centre.

Every part is its own mobject, so a scene fades them in one by one:
plate, fence, cameras (one group each, in fence order), drones, server
parts, links, pulses.
"""
from __future__ import annotations

import numpy as np
from manim import Dot, Line, VGroup

from scenes.chain import iso
from scenes.chain import machine as mc
from scenes.chain.iso import Box, Placement
from scenes.style import GRID, INK, INK_SOFT, TEAL

W, D = 14.0, 6.0            # the ground plate (wide and shallow: it fills a landscape box)
INSET = 0.7                 # the fence, from the plate's edge
SLAB = 0.15
SKY = 2.4                   # the drones fly under this height
POST_H, HEAD_W, HEAD_H = 0.5, 0.18, 0.13
PLATE = "#10161c"           # the machine's board colour: one material for every plate
FENCE = "#3a4652"
POST = "#6b7580"
HEAD = "#c9d1d9"
SERVER_SHARE = 0.36         # of the site's box
PULSE_HZ = 0.7              # trips per second from a camera to the server
N_DRONES = 14
Z_PLATE, Z_FAR, Z_LINK, Z_SERVER, Z_NEAR, Z_SKY = 20.0, 24.0, 30.0, 100.0, 320.0, 330.0


def camera_spots(n: int) -> list[tuple[float, float]]:
    """n points evenly along the fence: from the front-left corner to the
    right, up the right side, back along the far side, down the left."""
    x0, y0, x1, y1 = INSET, INSET, W - INSET, D - INSET
    a, b = x1 - x0, y1 - y0
    out = []
    for i in range(n):
        s = (i + 0.5) * 2 * (a + b) / n
        if s < a:
            out.append((x0 + s, y0))
        elif s < a + b:
            out.append((x1, y0 + s - a))
        elif s < 2 * a + b:
            out.append((x1 - (s - a - b), y1))
        else:
            out.append((x0, y1 - (s - 2 * a - b)))
    return out


class Site:
    def __init__(self, centre, size, n: int, seed: int = 7):
        P = iso.proj()
        self.pl = pl = Placement.fit(P, (0, 0, -SLAB), (W, D, SKY), centre, size)

        def faces(boxes, z: float) -> VGroup:
            g = iso.draw(boxes, pl)
            for m in g:
                m.set_z_index(z)
            return g

        self.plate = faces([Box(0, 0, -SLAB, W, D, SLAB, PLATE, stroke=GRID, stroke_width=1.5)], Z_PLATE)
        x0, y0, x1, y1 = INSET, INSET, W - INSET, D - INSET
        t, h = 0.05, 0.14
        self.fence = faces([Box(x0, y0, 0, x1 - x0, t, h, FENCE), Box(x0, y1 - t, 0, x1 - x0, t, h, FENCE),
                            Box(x0, y0, 0, t, y1 - y0, h, FENCE), Box(x1 - t, y0, 0, t, y1 - y0, h, FENCE)],
                           Z_PLATE + 1)

        # the cameras: a post and a head each, and a short sight line up and
        # inwards (they watch the sky over the site)
        self.spots = camera_spots(n)
        mid = P.depth((W / 2, D / 2, 0.0))
        self.cameras = []
        for x, y in self.spots:
            z = Z_NEAR if P.depth((x, y, 0.0)) < mid else Z_FAR       # the near side draws over the server
            g = faces([Box(x - 0.03, y - 0.03, 0, 0.06, 0.06, POST_H, POST),
                       Box(x - HEAD_W / 2, y - HEAD_W / 2, POST_H, HEAD_W, HEAD_W, HEAD_H, HEAD)], z)
            v = np.array([W / 2 - x, D / 2 - y])
            v = 0.45 * v / np.linalg.norm(v)
            top = POST_H + HEAD_H
            a, b = pl.to_frame([[x, y, top], [x + v[0], y + v[1], top + 0.75]])
            sight = Line(a, b, stroke_color=INK_SOFT, stroke_width=1.2)
            sight.set_stroke(opacity=0.3)
            sight.set_z_index(z)
            g.add(sight)
            self.cameras.append(g)

        # the server: the video's machine at rest, small, at the centre
        c = pl.to_frame([[W / 2, D / 2, 0.0]])[0]
        self.server = mc.build(mc.Spec(), mc.placement(P, c, (size[0] * SERVER_SHARE, size[1] * SERVER_SHARE)),
                               z0=Z_SERVER)

        # every camera's frames run to the server: a faint line and a pulse
        # on it (the pulse dives under the boards: it arrives)
        self.p0 = pl.to_frame([[x, y, POST_H + HEAD_H / 2] for x, y in self.spots])
        self.p1 = c + np.array([0.0, 0.12 * size[1] * SERVER_SHARE, 0.0])
        self.links = VGroup(*[Line(p, self.p1, stroke_color=TEAL, stroke_width=1.0) for p in self.p0])
        self.links.set_stroke(opacity=0.16)
        self.pulses = VGroup(*[Dot(p, radius=0.03, color=TEAL) for p in self.p0])
        for m in (*self.links, *self.pulses):
            m.set_z_index(Z_LINK)
        rng = np.random.default_rng(seed)
        self.phase = rng.random(n)
        self.t = 0.0
        self.streaming = False

        # a few drones over the site, drifting
        self.base = np.column_stack([rng.uniform(2.0, W - 2.0, N_DRONES), rng.uniform(1.2, D - 1.2, N_DRONES),
                                     rng.uniform(1.5, SKY - 0.2, N_DRONES)])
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

    def mobs(self) -> list:
        return [self.plate, self.fence, *self.cameras, self.drones, *self.server.mobs(), self.links, self.pulses]
