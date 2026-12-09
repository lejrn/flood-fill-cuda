"""The short cut's first clip: the chain intro without the city.

The same four panels (`scenes/chain/intro.py`): the camera, the filter,
the GPU's labels with their blob counter, then the goal meter at
"thirty-three". At "A small frame is easy" the drone card: the CPU's
0.679 ms against the budget, the GPU a "?". At "But our test frame" the
card's slot turns to the 81 Mpx test frame: the one-core stopwatch runs
in real time past 33 ms and stops at 225 ms as the number starts, with
"CPU, 16 threads: 21 ms" in small type under it, and the bar's end flies
onto the meter as the grey CPU tick. The stage then clears to chain
state 2 (the meter alone: the short cut's pill comes with the seeds
clip).

"A camera films a drone show, and a filter turns each drone into a
white blob. The job is to count them all, in every frame: thirty-three
milliseconds a frame. A small frame is easy for the CPU. But our test
frame has eighty-one megapixels, and there one core needs two hundred
twenty-five milliseconds."
"""
from __future__ import annotations

import json

import numpy as np
from manim import (DOWN, DR, LEFT, UP, UR, FadeIn, FadeOut, GrowFromEdge, Indicate, Line, ReplacementTransform,
                   VGroup, config)

from scenes.chain import overlays as ov
from scenes.chain.base import BREATH, _norm
from scenes.chain.intro import CAMERA, CAP_FONT, CARD, COUNT, FILTER, START, Counter, Intro, MsCard, ms_text
from scenes.chain.state import SHORT, chain_state, picture
from scenes.panes.middle_strip import load_image
from scenes.s_intro import FPS_CAMERA, PH, PW
from scenes.stage import EPS, fr
from scenes.style import ASSETS, GREY, INK, INK_SOFT, RED_PX, TEAL, beat_seconds

BEAT = "s0_hook"


class Hook(Intro):
    def setup(self) -> None:
        if not SHORT:
            raise SystemExit("the short cut's scenes need CHAIN_CUT=short (build/assemble.py --cut short)")
        super().setup()
        self.real = self.words.get(BEAT, [])

    def target_seconds(self) -> float:
        return beat_seconds(BEAT, 16.0) + BREATH

    def w(self, word: str, n: int = 1, end: bool = False) -> float:
        hits = [x for x in self.real if _norm(x[0]) == _norm(word)]
        if len(hits) < n:
            raise ValueError(f"{BEAT}: no occurrence {n} of {word!r}")
        return float(hits[n - 1][2] if end else hits[n - 1][1])

    def construct(self) -> None:
        n, d = self.num, self.der
        budget = d["budget_ms"]
        w = self.w

        # ================= camera, filter =================
        sky = self.panel("drones_sky", CAMERA)
        sky.show(START)
        box0 = self.frame_box(CAMERA)
        cap0 = self.caption(f"camera, {FPS_CAMERA} fps", CAMERA)
        self.play(FadeIn(box0), FadeIn(sky), FadeIn(cap0), run_time=fr(9))
        sky.start(FPS_CAMERA)
        sky.t = START / FPS_CAMERA
        sky.show(START)
        self.until(w("filter"))
        mask = self.panel("drones_mask", FILTER)
        mask.sync_to(sky)
        box1 = self.frame_box(FILTER)
        cap1 = self.caption("filter", FILTER)
        self.play(FadeIn(box1), FadeIn(mask), FadeIn(cap1), run_time=fr(9))
        mask.t = sky.t

        # ================= "count them all": the GPU labels them =================
        self.until(w("count"))
        gpu = self.panel("drones_labels", COUNT)
        gpu.sync_to(sky)
        box2 = self.frame_box(COUNT)
        cap2 = self.caption("count", COUNT, color=TEAL)
        meta = json.loads((ASSETS / "drones_labels" / "meta.json").read_text(encoding="utf-8"))
        counter = Counter(gpu, meta["blobs_per_frame"],
                          self.centre(COUNT) + np.array([0, -PH / 2 + 0.62, 0]), PW - 0.16)
        counter.suspend_updating()
        self.play(FadeIn(box2), FadeIn(gpu), FadeIn(cap2), FadeIn(counter), run_time=fr(9))
        gpu.t = sky.t
        counter.resume_updating()

        # ================= "thirty-three milliseconds": the goal meter =================
        self.until(w("thirty-three"))
        meter = ov.goal_meter(self.G, ov.GoalSpec(cpu_tick=False), n)
        full = ov.goal_meter(self.G, ov.GoalSpec(cpu_tick=True), n)
        tick = VGroup(*full.submobjects[len(meter.submobjects):])      # the grey line, "CPU"
        self.play(FadeIn(meter, shift=DOWN * 0.15), run_time=fr(7))

        # ================= "A small frame is easy for the CPU": the drone card =================
        self.until(w("small") - 0.15)
        drone_img = load_image(ASSETS / "drones_mask" / "frame_000.png")
        drone_img.scale(min(PW / drone_img.width, PH / drone_img.height)).move_to(self.centre(CARD))
        box3 = self.frame_box(CARD)
        fh, fw = gpu.frame(0).shape[:2]
        cap3 = self.caption(f"{fh * fw / 1e6:.2f} Mpx", CARD, sub=f"{int(n['drone_frames'])} frames, one session")
        dcard = MsCard(self.card_centre(CARD, 2), PW - 0.12, budget * 1.2,
                       [("CPU", n["drone_cpu_ms"]), ("GPU", None)], budget)
        cpu_bar, cpu_ms = dcard.bars[0], dcard.values[0]
        dcard.remove(cpu_bar, cpu_ms)              # the CPU's bar and value arrive at "easy"
        self.play(FadeIn(box3), FadeIn(drone_img), FadeIn(cap3), FadeIn(dcard), run_time=fr(9))
        self.until(w("easy"))
        cpu_bar.set_fill(GREY, 1)
        dcard.add(cpu_bar, cpu_ms)
        self.play(GrowFromEdge(cpu_bar, LEFT), FadeIn(cpu_ms), run_time=fr(8))

        # ================= "But our test frame": the card's slot turns to the 81 Mpx frame =================
        self.until(w("But"))
        self.play(FadeOut(drone_img), FadeOut(cap3), FadeOut(dcard), run_time=fr(4))
        self.remove(drone_img, cap3, dcard)
        red = load_image(picture("red"))
        red.scale_to_fit_width(PW)
        red.move_to(self.centre(CARD) + np.array([0, PH / 2 - PW / 2, 0]))
        cap3b = self.caption(f"{n['n_pixels'] / 1e6:.0f} Mpx", CARD, sub=f"test frame, {int(n['n_blobs']):,} blobs")
        note = ov.lbl(f"CPU, 16 threads: {n['frame_cpu16_ms']:.0f} ms", CAP_FONT - 3, INK_SOFT)
        note.move_to(cap3b[-1].get_center() + DOWN * 0.24)
        njit = n["njit_ms"]
        bcard = MsCard(self.card_centre(CARD, 2), PW - 0.12, njit * 1.1,
                       [("CPU, one core", 0.0), ("GPU", None)], budget)
        cpu_val = bcard.values[0]
        bcard.remove(cpu_val)                      # hidden until its stopwatch starts
        self.play(FadeIn(red), FadeIn(cap3b), FadeIn(note), FadeIn(bcard), run_time=fr(6))

        # ================= the one-core stopwatch, real time, to 225 ms =================
        t_stop = w("two")
        t_go = max(self.elapsed() + 0.1, t_stop - njit / 1000)

        def watch(m, dt, scene=self, card=bcard, t_go=t_go):
            ms = min(max((scene.elapsed() - t_go) * 1000.0, 0.0), njit)
            col = RED_PX if ms > budget else INK
            card.values[0].set(ms_text(ms), col)
            card.set_bar(0, ms, col)

        self.until(t_go - fr(2))
        bcard.add(cpu_val)
        self.play(FadeIn(cpu_val), run_time=fr(2))
        cpu_val.add_updater(watch)
        self.until(t_stop)
        cpu_val.clear_updaters()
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

        # ================= the stage clears: the meter and its CPU tick stay =================
        self.until(max(float(self.real[-1][2]) + 0.15, self.elapsed()))
        for r in (sky, mask, gpu):
            r.stop()
        counter.clear_updaters()
        keep = {id(meter), id(tick[0]), id(tick[1])}
        gone = [m for m in self.mobjects if id(m) not in keep]
        self.play(*[FadeOut(m) for m in gone], run_time=fr(6))
        for m in gone:
            self.remove(m)

        # ================= the seam: exactly chain_state(2) =================
        self.wait(1 / config.frame_rate + EPS, frozen_frame=True)
        self.write_snap_time()
        for m in list(self.mobjects):
            self.remove(m)
        self.add(*chain_state(2).mobs())
        self.finish(tail=0.4, fade=0)
