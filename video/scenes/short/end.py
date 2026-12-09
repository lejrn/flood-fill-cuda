"""The short cut's last clip: the labelled frame gives way to the live
drones, and the title card closes. Chain state 18, then the fade.

The chain cut's r14 opens the scoreboard card first; the short cut has
one pill and goes straight to r14's ending: the drones on the floor,
the caption "every drone frame" with the GPU's worst frame time, copies
included (a time, not a win: the CPU is faster on the drones), and the
needle parked, since 2.21 ms is the big frame's time.

"Every drone, in every frame."
"""
from __future__ import annotations

import numpy as np
from manim import FadeIn

from scenes.chain import overlays as ov
from scenes.chain import r14_reveal
from scenes.chain.base import MIN_DWELL, fr
from scenes.chain.state import floor_raster
from scenes.short.base import ShortScene


class End(ShortScene, r14_reveal.Reveal):
    short_beat = "s6_end"
    k, next_k = 18, None
    hold = 5.0

    def beat_anim(self) -> None:
        cap3 = self.captions()[2]
        end = self.target_seconds() + 0.4 - 0.5          # the clip fades out over its last 0.5 s
        self.until(self.w("Every"))
        t0 = self.elapsed()
        rpx = self.floor.rpx
        start = floor_raster("frame_labels", rpx).astype(np.float32)
        blend_n = 6
        seconds = fr(round((end - t0) * 15) - 1)

        def key(p: float):
            t = p * seconds
            return int(t * r14_reveal.DRONE_FPS) % r14_reveal.N_FRAMES, min(blend_n, int(t * 15))

        def render(k):
            i, b = k
            r = r14_reveal.drone_raster(i, rpx)
            if b >= blend_n:
                return r
            a = b / blend_n
            return (start + (r.astype(np.float32) - start) * a).astype(np.uint8)

        self.floor_play(key, render, seconds)
        # the carried "2.21 ms" has been up since r13: its dwell is long over
        self._cap_t = -MIN_DWELL
        self.say(*cap3, frames=6, extra=self.over_anims("goal", self.goal(ov.GoalSpec(cpu_tick=True))))
        self.until(max(self.speech_end(), self._cap_t + MIN_DWELL))
        self.play(FadeIn(self.title_card(), scale=1.04), run_time=fr(8))
