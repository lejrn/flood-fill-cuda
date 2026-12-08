"""The chain cut's intro clip: beats i0_problem and i1_compare in one clip (v5).

i0: four panels of the drone footage (`scenes/s_intro.py`'s grid): the
camera, the filter, then at "Count them all, every frame" the GPU
labelling every frame (ch08's first version, `assets/drones_labels`; a
blob counter under it), and at "thirty-three" the chain's goal meter
("budget 33 ms"), which stays for the whole cut. The footage starts at
frame START, so its one loop (frame 239 to 0) lands in the quiet between
the meter and the drone card.
i1: a drone frame is easy for the compiled CPU code: a measured card
with the CPU's bar (labels only, `drone_cpu_ms`) against the 33 ms line
and the GPU as "?" (v5: no kernel-time GPU win on small frames before
r02's "the CPU still wins"). "Now guard a whole site" takes the footage
away and builds a camera network in the 3D look (`site.Site`, an
illustration): a fenced site, 80 cameras on the fence, the video's CPU
and GPU boards as the server, a pulse from every camera to it.
"Together" opens the wall: the measured frame of those 80 cameras
(`assets/cameras_wall`, ch09's `cameras_80`), filling as the frames
arrive, "80 x 1080p = 166 Mpx". At "All sixteen CPU threads" a bar runs
past the 33 ms line to the measured 38.7 ms and turns red. "Our test
frame is half that size" swaps the wall for the 81 Mpx test frame's
card (transposed, as every frame floor from r07 on); the one-core
stopwatch runs in real time past 33 ms to the CPU's labels-only time
(`njit_ms`, 225 ms) beside "GPU ?", stopping as "two hundred
twenty-five" starts, where the card's budget label pulses red; a small
line says what 16 threads need on that frame (21 ms, inside the
budget); then the bar's end flies onto
the meter as the grey CPU tick. "Two places" clears the stage
and brings the scoreboard strip's two open pills; the clip ends on
exactly `chain_state(2)` (goal meter + strip), the first picture of
r00_zoom, after a BREATH. The assembly places the i1 wav at len(i0) +
0.4 s.

Text: no title and no sub-labels; one short label per panel; the drone
card keeps its honesty note and the 81 Mpx card says it is a test frame.
Every number comes from `scenes.chain.numbers` (or the assets).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from manim import (DOWN, DR, LEFT, RIGHT, UP, UR, DashedLine, FadeIn, FadeOut, GrowFromEdge, Indicate, LaggedStart,
                   Line, Rectangle, ReplacementTransform, RoundedRectangle, VGroup, config)

from narration.common import read_words
from scenes.chain import geo
from scenes.chain import numbers as nb
from scenes.chain import overlays as ov
from scenes.chain.base import BREATH
from scenes.chain.site import Site
from scenes.chain.state import chain_state, nums, picture
from scenes.panes.geometry import Box
from scenes.panes.middle_strip import load_image
from scenes.s_intro import CAP_FONT, FPS_CAMERA, PH, PW, BlobCounter
from scenes.s_intro import CENTRES as CENTRES_V
from scenes.stage import EPS, Replay, fr
from scenes.style import (ASSETS, BG, GREY, GRID, INK, INK_SOFT, OUT, RED_PX, TEAL, BeatScene, beat_seconds,
                          is_vertical, voice)

GAP = 0.4               # silence between the two beats inside this clip (assembly)
DIM_TO = 0.4            # the site's brightness once the test frame's card has the stage
START = 18              # the footage's first frame: its loop then falls at about 8.5 s, not at "On"
VALUE_SIZE = 16         # the cards' values (the names stay at 13)
CAMERA, FILTER, COUNT, CARD = 0, 1, 2, 3     # panel slots, in reading order
WALL = 4                                     # the camera wall and the test frame's card (i1's second half)
RUN16_S = 0.8           # the 16-thread bar's run to its measured time, seconds (38.7 ms is one frame)

if is_vertical():
    # s_intro's 2 x 2 grid fits under the goal meter as it is
    # the site takes the top row, the wall the middle of the bottom row
    CENTRES = (*CENTRES_V, (0.0, CENTRES_V[2][1]))
    SITE_C, SITE_WH = (0.0, CENTRES_V[0][1] + 0.15), (7.4, 4.7)
else:
    # s_intro's 1 x 4 row, lowered so its top clears the goal meter (top right)
    # with a visible gap; the site takes the first three slots, the wall the last
    CENTRES = (*((x, 0.0) for x in (-5.1, -1.7, 1.7, 5.1)), (5.1, 0.0))
    SITE_C, SITE_WH = (-1.8, 0.1), (9.6, 5.6)


def ms_text(ms: float) -> str:
    return ov.fmt_ms(ms)


class Counter(BlobCounter):
    """s_intro's blob counter with its line cut to the number."""

    def fmt(self, i: int) -> str:
        return f"{int(self.counts[i]):,} blobs"


class Readout(VGroup):
    """A mono number swapped in place from an updater (s_intro's LiveText,
    aligned on the right edge and with a colour per value)."""

    def __init__(self, text: str, size: int, color: str, anchor: np.ndarray):
        super().__init__()
        self.size, self.anchor = size, anchor
        self.value = self._make(text, color)
        self.key = (text, color)
        self.add(self.value)

    def _make(self, text: str, color: str):
        return ov.lbl(text, self.size, color, mono=True).move_to(self.anchor, aligned_edge=RIGHT)

    def set(self, text: str, color: str) -> None:
        if (text, color) == self.key:
            return
        new = self._make(text, color)
        old = self.value
        self.remove(old)
        self.value = new
        self.key = (text, color)
        self.add(new)
        for m in old.get_family():
            m.points[:] = 0


class MsCard(VGroup):
    """A small card of horizontal time bars on a linear axis 0 .. max_ms,
    with the 33 ms budget as a dashed teal line. rows: (name, ms or None);
    None draws no bar and a "?" value."""

    BAR_H = 0.13

    def __init__(self, centre: np.ndarray, width: float, max_ms: float, rows: list, budget_ms: float,
                 value_size: int = VALUE_SIZE):
        super().__init__()
        h = 0.56 + 0.48 * len(rows)
        self.box = RoundedRectangle(corner_radius=0.08, width=width, height=h, stroke_color=GRID, stroke_width=1.5,
                                    fill_color=BG, fill_opacity=0.94).move_to(centre)
        self.x0 = self.box.get_left()[0] + 0.14
        self.x1 = self.box.get_right()[0] - 0.14
        self.max_ms = max_ms
        top = self.box.get_top()[1]
        xb = self.x(budget_ms)
        y_rows = [top - 0.2 - 0.48 * i for i in range(len(rows))]
        # the budget line crosses only the bar strips, never the row names;
        # its label sits under the last bar
        self.budget = VGroup(*[
            DashedLine([xb, y - 0.14, 0], [xb, y - 0.30, 0], dash_length=0.04, stroke_color=TEAL, stroke_width=2)
            for y in y_rows],
            ov.lbl(f"{budget_ms:.0f} ms", 12, TEAL, mono=True))
        lab = self.budget[-1]
        lab.move_to([xb, y_rows[-1] - 0.46, 0])
        # keep the label inside the card (the line may sit near an edge)
        if lab.get_left()[0] < self.x0:
            lab.shift(RIGHT * (self.x0 - lab.get_left()[0]))
        if lab.get_right()[0] > self.x1:
            lab.shift(LEFT * (lab.get_right()[0] - self.x1))
        self.names, self.values, self.bars = VGroup(), [], []
        for (name, ms), y in zip(rows, y_rows):
            nm = ov.lbl(name, 13, INK_SOFT).move_to([self.x0, y, 0], aligned_edge=LEFT)
            val = Readout("?" if ms is None else ms_text(ms), value_size, INK_SOFT if ms is None else INK,
                          np.array([self.x1, y, 0]))
            self.names.add(nm)
            self.values.append(val)
            yb = y - 0.22
            bar = Rectangle(width=max(self.x(ms) - self.x0, 0.01) if ms is not None else 0.01, height=self.BAR_H,
                            stroke_width=0, fill_color=GREY, fill_opacity=1 if ms else 0)
            bar.move_to([self.x0 + bar.width / 2, yb, 0])
            self.bars.append(bar)
        self.add(self.box, *self.bars, self.budget, self.names, *self.values)

    def x(self, ms: float) -> float:
        return self.x0 + (self.x1 - self.x0) * min(max(ms / self.max_ms, 0.0), 1.0)

    def set_bar(self, i: int, ms: float, color: str) -> None:
        bar = self.bars[i]
        w = max(self.x(ms) - self.x0, 0.01)
        y = bar.get_center()[1]
        bar.stretch_to_fit_width(w)
        bar.move_to([self.x0 + w / 2, y, 0])
        bar.set_fill(color, opacity=1 if ms > 0 else 0)


class Intro(BeatScene):
    beat = "i0_problem"

    def setup(self) -> None:
        super().setup()
        self.words = read_words(OUT / voice())
        self.t_b = beat_seconds("i0_problem", 8.0) + GAP        # start of i1 in this clip
        self.num = nums()
        self.der = nb.derived()
        self.G = geo.frame()

    def target_seconds(self) -> float:
        # v3: like every chain beat, the clip ends on a breath of silence
        return beat_seconds("i0_problem", 8.0) + GAP + beat_seconds("i1_compare", 12.5) + BREATH

    # ---- time
    def cue(self, beat: str, word: str, n: int = 1, end: bool = False) -> float:
        """Clip time of the n-th `word` of `beat` (i1 is offset by len(i0) + 0.4 s)."""
        off = 0.0 if beat == "i0_problem" else self.t_b
        norm = lambda w: "".join(ch for ch in w.lower() if ch.isalnum() or ch in "'-")
        hits = [w for w in self.words.get(beat, []) if norm(w[0]) == norm(word)]
        if len(hits) < n:
            raise ValueError(f"{beat}: no occurrence {n} of {word!r}")
        return off + float(hits[n - 1][2] if end else hits[n - 1][1])

    def until(self, t: float) -> None:
        """Live wait (replays tick) to `t` seconds, whole frames."""
        fps = config.frame_rate
        n = round((t - self.elapsed()) * fps)
        if n >= 1:
            self.wait(n / fps - EPS, frozen_frame=False)

    # ---- pieces
    def centre(self, col: int) -> np.ndarray:
        return np.array([*CENTRES[col], 0.0])

    def panel(self, name: str, col: int, loop: bool = True) -> Replay:
        c = self.centre(col)
        box = Box(c[0] - PW / 2, c[0] + PW / 2, c[1] - PH / 2, c[1] + PH / 2)
        return Replay(name, box, fit_wh=(PW, PH), center=c, loop=loop)

    def frame_box(self, col: int) -> Rectangle:
        return Rectangle(width=PW + 0.04, height=PH + 0.04, stroke_width=1.5, stroke_color=GRID,
                         fill_opacity=0).move_to(self.centre(col))

    def caption(self, text: str, col: int, sub: str | None = None, color=INK_SOFT) -> VGroup:
        """A panel's label under it, and a small honesty note under that."""
        x, y = CENTRES[col][0], CENTRES[col][1] - PH / 2 - 0.2
        g = VGroup(ov.lbl(text, CAP_FONT, color).move_to([x, y, 0]))
        if sub:
            g.add(ov.lbl(sub, CAP_FONT - 3, INK_SOFT).move_to([x, y - 0.24, 0]))
        for m in g:
            if m.width > PW:
                m.scale_to_fit_width(PW)
        return g

    def dimmer(self, col: int) -> Rectangle:
        """A BG veil over a panel and its label: what shows through is DIM_TO bright."""
        c = self.centre(col)
        r = Rectangle(width=PW + 0.2, height=PH + 0.75, stroke_width=0, fill_color=BG, fill_opacity=1 - DIM_TO)
        return r.move_to(c + np.array([0, -0.3, 0]))

    def card_centre(self, col: int, rows: int) -> np.ndarray:
        h = 0.56 + 0.48 * rows
        c = self.centre(col)
        return c + np.array([0, -PH / 2 + 0.1 + h / 2, 0])

    def write_snap_time(self) -> None:
        """<clip>.snap.json: build/chain_snapcheck.py then compares the frame
        before the swap to chain_state(2) with the frame after it."""
        fw = getattr(self.renderer, "file_writer", None)
        path = getattr(fw, "movie_file_path", None)
        if path:
            Path(str(path) + ".snap.json").write_text(json.dumps({"snap_s": self.elapsed()}), encoding="utf-8")

    # ---- the clip
    def construct(self) -> None:
        n, d = self.num, self.der
        budget = d["budget_ms"]
        cue = self.cue

        # ================= i0: camera, filter =================
        sky = self.panel("drones_sky", CAMERA)
        sky.show(START)                     # fades in on the frame it starts from
        box0 = self.frame_box(CAMERA)
        cap0 = self.caption(f"camera, {FPS_CAMERA} fps", CAMERA)
        self.play(FadeIn(box0), FadeIn(sky), FadeIn(cap0), run_time=fr(9))
        sky.start(FPS_CAMERA)
        sky.t = START / FPS_CAMERA          # the panels synced to it and the counter follow
        sky.show(START)

        self.until(cue("i0_problem", "filter"))
        mask = self.panel("drones_mask", FILTER)
        mask.sync_to(sky)
        box1 = self.frame_box(FILTER)
        cap1 = self.caption("filter", FILTER)
        self.play(FadeIn(box1), FadeIn(mask), FadeIn(cap1), run_time=fr(9))
        mask.t = sky.t          # a play suspends the panel's clock: back in step with the camera

        # ================= "Count them all, every frame": the GPU labels them =================
        self.until(cue("i0_problem", "Count"))
        gpu = self.panel("drones_labels", COUNT)
        gpu.sync_to(sky)
        box2 = self.frame_box(COUNT)
        cap2 = self.caption("count", COUNT, color=TEAL)
        meta = json.loads((ASSETS / "drones_labels" / "meta.json").read_text(encoding="utf-8"))
        counter = Counter(gpu, meta["blobs_per_frame"],
                          self.centre(COUNT) + np.array([0, -PH / 2 + 0.62, 0]), PW - 0.16)
        # hold the counter still while it fades in (s_intro: FadeIn pairs glyphs
        # once); it comes with its panel, one text change
        counter.suspend_updating()
        self.play(FadeIn(box2), FadeIn(gpu), FadeIn(cap2), FadeIn(counter), run_time=fr(9))
        gpu.t = sky.t
        counter.resume_updating()

        # ================= "thirty-three milliseconds": the goal meter =================
        # the chain's meter from here on; its CPU tick comes from the stopwatch
        self.until(cue("i0_problem", "thirty-three"))
        meter = ov.goal_meter(self.G, ov.GoalSpec(cpu_tick=False), n)
        full = ov.goal_meter(self.G, ov.GoalSpec(cpu_tick=True), n)
        tick = VGroup(*full.submobjects[len(meter.submobjects):])      # the grey line, "CPU"
        self.play(FadeIn(meter, shift=DOWN * 0.15), run_time=fr(7))

        # ================= i1: the drone frame card =================
        self.until(cue("i1_compare", "A"))
        drone_img = load_image(ASSETS / "drones_mask" / "frame_000.png")
        drone_img.scale(min(PW / drone_img.width, PH / drone_img.height)).move_to(self.centre(CARD))
        box3 = self.frame_box(CARD)
        fh, fw = gpu.frame(0).shape[:2]
        cap3 = self.caption(f"{fh * fw / 1e6:.2f} Mpx", CARD, sub=f"{int(n['drone_frames'])} frames, one session")
        # v5: the CPU (labels only) against the budget, the GPU a "?" as on
        # the 81 Mpx card; no GPU drone time is shown anywhere in the cut
        dcard = MsCard(self.card_centre(CARD, 2), PW - 0.12, budget * 1.2,
                       [("CPU", n["drone_cpu_ms"]), ("GPU", None)], budget)
        cpu_bar, cpu_ms = dcard.bars[0], dcard.values[0]
        dcard.remove(cpu_bar, cpu_ms)              # the CPU's bar and value arrive at "CPU"
        self.play(FadeIn(box3), FadeIn(drone_img), FadeIn(cap3), FadeIn(dcard), run_time=fr(9))

        self.until(cue("i1_compare", "CPU"))
        cpu_bar.set_fill(GREY, 1)
        dcard.add(cpu_bar, cpu_ms)
        self.play(GrowFromEdge(cpu_bar, LEFT), FadeIn(cpu_ms), run_time=fr(8))

        # ================= "But now guard a whole city": the footage gives way to the city =================
        self.until(cue("i1_compare", "Now"))
        for r in (sky, mask, gpu):
            r.stop()
        counter.clear_updaters()
        old = [sky, mask, gpu, counter, box0, box1, box2, box3, cap0, cap1, cap2, drone_img, cap3, dcard]
        self.play(*[FadeOut(m) for m in old], run_time=fr(5))
        self.remove(*old)
        cams = int(n["cam_n"])
        site = Site(np.array([*SITE_C, 0.0]), SITE_WH)
        self.play(FadeIn(site.plate), FadeIn(site.map), run_time=fr(5))

        # ================= "Lookout points ring it, three kilometres apart" =================
        self.until(cue("i1_compare", "Lookout"))
        frames = max(6, int((cue("i1_compare", "three") - self.elapsed() - 0.1) * 15))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in site.lookouts], lag_ratio=0.08),
                  FadeIn(site.drones), run_time=fr(frames))
        site.fly()
        # two neighbours and what lies between them
        self.until(cue("i1_compare", "three"))
        ga, gb = site.gap_ends
        gap = VGroup(Line(ga, gb, stroke_color=TEAL, stroke_width=3),
                     ov.lbl(f"{site.gap_km:.1f} km", CAP_FONT, TEAL))
        gap[1].next_to(gap[0], DOWN, buff=0.12)
        for m in gap.get_family():
            m.set_z_index(ov.Z_OVER - 30)
        self.play(FadeIn(gap), run_time=fr(5))

        # ================= "eighty full HD cameras" =================
        self.until(cue("i1_compare", "eighty"))
        y_cap = SITE_C[1] - SITE_WH[1] / 2 - 0.22
        sm = site.meta
        cap_site = VGroup(ov.lbl(f"{sm['points']} lookout points, {sm['least_gap_km']:.0f} km apart: "
                                 f"{sm['cameras']} full HD cameras", CAP_FONT, INK_SOFT)
                          .move_to([SITE_C[0], y_cap, 0]),
                          ov.lbl(sm["note"], CAP_FONT - 3, INK_SOFT).move_to([SITE_C[0], y_cap - 0.24, 0]))
        self.play(FadeIn(cap_site), FadeOut(gap), run_time=fr(6))
        self.remove(gap)

        # ================= "all streaming to one server" =================
        self.until(cue("i1_compare", "all"))
        self.play(*[FadeIn(m) for m in site.server.mobs()], run_time=fr(5))
        self.until(cue("i1_compare", "streaming"))
        self.play(FadeIn(site.links), FadeIn(site.pulses), run_time=fr(4))
        site.stream()

        # ================= "So every thirty-three milliseconds, eighty frames arrive together" =================
        self.until(cue("i1_compare", "So"))
        cw = self.centre(WALL)
        wall = Replay("cameras_wall", Box(cw[0] - PW / 2, cw[0] + PW / 2, cw[1] - PH / 2, cw[1] + PH / 2),
                      fit_wh=(PW - 0.08, PH - 1.28), loop=False)
        wall.image.move_to(cw + np.array([0, PH / 2 - wall.image.height / 2, 0]))
        wbox = Rectangle(width=wall.image.width + 0.04, height=wall.image.height + 0.04, stroke_width=1.5,
                         stroke_color=GRID, fill_opacity=0).move_to(wall.image)
        self.play(FadeIn(wbox), FadeIn(wall), run_time=fr(4))
        # the budget: one round of frames every 33 ms
        self.until(cue("i1_compare", "thirty-three"))
        self.play(Indicate(meter[1], color=TEAL, scale_factor=1.12), run_time=fr(9))
        # the cameras' frames land on the wall from "eighty frames" on: all
        # of them are in by the end of "megapixels"
        self.until(cue("i1_compare", "eighty", 2))
        t0, t1 = self.elapsed(), cue("i1_compare", "megapixels", end=True)

        def fill(m, dt, scene=self, t0=t0, t1=t1, cams=cams):
            m.show(int(round(cams * min(max((scene.elapsed() - t0) / (t1 - t0), 0.0), 1.0))))

        wall.add_updater(fill)
        self.until(t1)
        wall.clear_updaters()
        wall.show(cams)
        capw = self.caption(f"{cams} x 1080p = {n['cam_px'] / 1e6:.0f} Mpx", WALL, sub="the frame that was measured")
        self.play(FadeIn(capw), run_time=fr(5))

        # ================= "All sixteen CPU threads need thirty-nine milliseconds" =================
        self.until(cue("i1_compare", "All", 2))
        cam16 = n["cam_cpu16_ms"]
        tcard = MsCard(self.card_centre(WALL, 1), PW - 0.12, cam16 * 1.15, [("CPU, 16 threads", 0.0)], budget,
                       value_size=14)
        tval = tcard.values[0]
        tcard.remove(tval)
        self.play(FadeIn(tcard), run_time=fr(5))
        # the bar runs to the measured time as the number is said (slowed:
        # in real time 38.7 ms is one frame); it turns red past the budget
        t_stop = cue("i1_compare", "thirty-nine")
        t_go = max(self.elapsed() + 0.1, t_stop - RUN16_S)

        def run16(m, dt, scene=self, card=tcard, t_go=t_go, t_stop=t_stop):
            ms = cam16 * min(max((scene.elapsed() - t_go) / (t_stop - t_go), 0.0), 1.0)
            col = RED_PX if ms > budget else INK
            card.values[0].set(f"{int(ms * 10) / 10:.1f} ms", col)     # one decimal all the way, as it ends
            card.set_bar(0, ms, col)

        self.until(t_go - fr(2))
        tval.set("0.0 ms", INK)
        tcard.add(tval)
        self.play(FadeIn(tval), run_time=fr(2))
        tval.add_updater(run16)
        self.until(t_stop)
        tval.clear_updaters()
        tcard.values[0].set(ms_text(cam16), RED_PX)
        tcard.set_bar(0, cam16, RED_PX)
        self.play(Indicate(tcard.budget[-1], color=RED_PX, scale_factor=1.2), run_time=fr(6))

        # ================= "Too slow: the next eighty frames are already waiting" =================
        # the rounds that arrived meanwhile pile up behind the wall
        self.until(cue("i1_compare", "next"))
        pile = [wbox.copy().set_stroke(RED_PX, width=2, opacity=0.9 - 0.2 * k)
                .shift(np.array([0.09, 0.05, 0]) * k) for k in (1, 2, 3)]
        for m in pile:
            m.set_z_index(wbox.z_index - 1)
        frames = max(6, int((cue("i1_compare", "waiting", end=True) - self.elapsed()) * 15))
        self.play(LaggedStart(*[FadeIn(m, shift=np.array([0.09, 0.05, 0])) for m in pile], lag_ratio=0.5),
                  run_time=fr(frames))
        # "can no longer keep thirty frames a second": what it can keep
        self.until(cue("i1_compare", "thirty"))
        # (it takes the wall caption's place: out, then in)
        fps = ov.lbl(f"at most {int(1000 / cam16)} frames a second, not {FPS_CAMERA}", CAP_FONT - 1, RED_PX)
        fps.move_to(capw.get_center())
        if fps.width > PW + 0.6:
            fps.scale_to_fit_width(PW + 0.6)
        self.play(FadeOut(capw), run_time=fr(3))
        self.remove(capw)
        self.play(FadeIn(fps), run_time=fr(4))

        # ================= "Our test frame is half that size": the test frame's card =================
        self.until(cue("i1_compare", "Our"))
        veil = Rectangle(width=SITE_WH[0] + 0.3, height=SITE_WH[1] + 1.0, stroke_width=0, fill_color=BG,
                         fill_opacity=1 - DIM_TO).move_to([SITE_C[0], SITE_C[1] - 0.25, 0])
        veil.set_z_index(ov.Z_OVER - 20)
        self.play(FadeOut(wall), FadeOut(wbox), FadeOut(tcard), FadeOut(fps),
                  *[FadeOut(m) for m in pile], FadeIn(veil), run_time=fr(5))
        self.remove(wall, wbox, tcard, fps, *pile)
        # the 900 px frame transposed (state.picture): the orientation of
        # every frame floor from r07 on
        red = load_image(picture("red"))
        red.scale_to_fit_width(PW)
        red.move_to(cw + np.array([0, PH / 2 - PW / 2, 0]))
        cap3b = self.caption(f"{n['n_pixels'] / 1e6:.0f} Mpx", WALL, sub=f"test frame, {int(n['n_blobs']):,} blobs")
        # every core on this frame is inside the budget: said in small type
        note = ov.lbl(f"CPU, 16 threads: {n['frame_cpu16_ms']:.0f} ms", CAP_FONT - 3, INK_SOFT)
        note.move_to(cap3b[-1].get_center() + DOWN * 0.24)
        njit = n["njit_ms"]
        bcard = MsCard(self.card_centre(WALL, 2), PW - 0.12, njit * 1.1,
                       [("CPU, one core", 0.0), ("GPU", None)], budget)
        # the CPU value stays hidden until its stopwatch starts (a static
        # "0.00 ms" would read like a measured result)
        cpu_val = bcard.values[0]
        bcard.remove(cpu_val)
        self.play(FadeIn(red), FadeIn(cap3b), FadeIn(note), FadeIn(bcard), run_time=fr(6))

        # ================= the one-core stopwatch, real time, to the CPU's labels-only time =================
        # it stops as the number starts ("one core needs two hundred twenty-five": 225 ms)
        t_stop = cue("i1_compare", "two")
        t_go = max(self.elapsed() + 0.1, t_stop - njit / 1000)

        def watch(m, dt, scene=self, card=bcard, t_go=t_go):
            ms = min(max((scene.elapsed() - t_go) * 1000.0, 0.0), njit)
            col = RED_PX if ms > budget else INK
            card.values[0].set(ms_text(ms), col)
            card.set_bar(0, ms, col)

        # the clock appears at zero just before it starts; it turns red as
        # it passes 33 ms
        self.until(t_go - fr(2))
        bcard.add(cpu_val)
        self.play(FadeIn(cpu_val), run_time=fr(2))
        cpu_val.add_updater(watch)
        # it stops at "two hundred": the budget label pulses red, over budget
        self.until(t_stop)
        cpu_val.clear_updaters()
        # the last reading is the measured time, even when the whole-frame
        # wait lands a little before the cue
        end_col = RED_PX if njit > budget else INK
        bcard.values[0].set(ms_text(njit), end_col)
        bcard.set_bar(0, njit, end_col)
        self.play(Indicate(bcard.budget[-1], color=RED_PX, scale_factor=1.2), run_time=fr(6))
        # the bar's end flies up onto the meter and becomes the grey CPU tick
        bar = bcard.bars[0]
        mark = Line(bar.get_corner(UR) + UP * 0.05, bar.get_corner(DR) + DOWN * 0.05,
                    stroke_color=RED_PX, stroke_width=7)
        mark.set_z_index(ov.Z_OVER)
        self.play(ReplacementTransform(mark, tick[0]), run_time=fr(10))
        self.play(FadeIn(tick[1]), run_time=fr(4))

        # ================= "Where does the GPU win?" =================
        self.until(cue("i1_compare", "GPU"))
        # each pulses around its own centre, so both stay inside the card
        self.play(Indicate(bcard.names[1], color=TEAL, scale_factor=1.15),
                  Indicate(bcard.values[1], color=TEAL, scale_factor=1.3), run_time=fr(9))

        # ================= "Two places": clear the stage, then the two open pills =================
        # ("two" is also the first word of the CPU's time, so the cue is "Two", second time)
        self.until(cue("i1_compare", "Two", 2))
        site.stop()
        keep = {id(meter), id(tick[0]), id(tick[1])}
        gone = [m for m in self.mobjects if id(m) not in keep]
        self.play(*[FadeOut(m) for m in gone], run_time=fr(6))
        for m in gone:
            self.remove(m)
        # both pills come in together (one text change); each pulses on its word
        pills = ov.score_strip(self.G, (None, "?", "?")).submobjects
        self.play(*[FadeIn(p, shift=DOWN * 0.1) for p in pills], run_time=fr(6))
        # ("size" is also said of the test frame, "count" of the frames: second occurrences)
        for p, word, k in zip(pills, ("size", "count"), (2, 2)):
            self.until(cue("i1_compare", word, k))
            self.play(Indicate(p[1], color=INK, scale_factor=1.15), run_time=fr(8))

        # ================= the seam: exactly chain_state(2) =================
        self.wait(1 / config.frame_rate + EPS, frozen_frame=True)
        if os.environ.get("CHAIN_DEBUG"):
            print(f"[intro] beat done at {self.elapsed():.2f} s, slot {self.target_seconds() + 0.4:.2f} s")
        self.write_snap_time()
        for m in list(self.mobjects):
            self.remove(m)
        self.add(*chain_state(2).mobs())
        self.finish(tail=0.4, fade=0)
