"""The short cut's seeds clip: the fill moves onto the GPU, then r09 (the
GPU finds its own seeds, about 50 ms, still over budget).

Starts on chain state 4 (the drone the CPU filled, "24 SMs") and ends on
chain state 14. The chain cut gets from 4 to 13 in nine beats; here the
lead-in does it under "So move the fill onto the GPU": the 48 blocks
come up on every SM, the inset and the tag change to the frame's, and
the "many blobs" pill comes in open. No needle yet: the GPU has no time
on this frame until r09 gives it one, so the needle fades in at 53.9 ms
where the chain cut slides it there.

"So move the fill onto the GPU. It finds starting pixels, called seeds,
in every blob, and fills them all in one launch: about fifty
milliseconds. That is faster than the CPU, but still over budget,
because every red pixel rides the queue."
"""
from __future__ import annotations

from dataclasses import replace

from manim import FadeIn

from scenes.chain import machine as mc
from scenes.chain import overlays as ov
from scenes.chain import r09_seeds
from scenes.chain.base import fr
from scenes.chain.state import ALL_LIT, boundary, floor_raster
from scenes.short.base import ShortScene
from scenes.style import RED_PX


class Seeds(ShortScene, r09_seeds.Seeds):
    short_beat = "s2_seeds"
    k, next_k = 4, 14

    def floor_blend(self, a, b, frames: int = 8, floor=None) -> None:
        # r09's first blend starts from r08's two blobs; here the floor still
        # shows the drone
        if self._from_drone:
            a, self._from_drone = floor_raster("drone_cpu", (floor or self.floor).rpx), False
        super().floor_blend(a, b, frames=frames, floor=floor)

    def needle_slide(self, spec: ov.GoalSpec, frames: int = 6):
        """The needle's first value: it fades in where the chain cut slides
        it to. Returns (meter, value label not yet shown), as r09's does."""
        old = self.over["goal"]
        new = self.goal(spec)
        tri, val = new[-2], new[-1]
        new.remove(tri, val)
        self.remove(old)
        self.add(new)
        self.play(FadeIn(tri), run_time=fr(frames))
        self.remove(tri)
        new.add(tri)
        self.over["goal"] = new
        return new, val

    def beat_anim(self) -> None:
        w = self.w
        self._from_drone = True
        b13 = boundary(13)
        # ---- "So move the fill onto the GPU": the frame's overlays, then the blocks
        self.until(w("So"))
        self.over_to(inset=ov.inset(self.G, b13.inset), tag=ov.act_tag(self.G, *b13.tag),
                     strip=self.strip(b13.rows), frames=6)
        full = mc.Spec(rooms=ALL_LIT, teams=(2,) * 24, queue=True, gate="rest")
        self.until(max(w("onto"), self.elapsed()))
        self.machine_to(replace(full, tokens=(RED_PX,) * 6), frames=10)
        # ---- r09 on the short cut's words
        self.k = 13
        self.retime(("find", w("finds")), ("seeds", w("seeds")), ("every", w("fills")), ("fifty", w("fifty")),
                    ("Faster", w("faster")), ("budget", w("budget")), ("pixel", w("pixel")),
                    ("rides", w("rides")), ("queue", w("queue")))
        r09_seeds.Seeds.beat_anim(self)
