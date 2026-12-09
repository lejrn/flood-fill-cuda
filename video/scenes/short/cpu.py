"""The short cut's CPU clip: r00's zoom into one drone, then r01's walk,
one pixel per step, in one clip (chain states 2 -> 3 -> 4).

"Freeze, and zoom into one drone. One CPU core paints a pixel, queues
its red neighbours, and repeats: one pixel per step, while the GPU's
twenty-four processing units sit idle."
"""
from __future__ import annotations

from scenes.chain import r00_zoom, r01_cpu
from scenes.short.base import ShortScene


class Cpu(ShortScene, r01_cpu.Cpu):
    short_beat = "s1_cpu"
    k, next_k = 2, 4

    def beat_anim(self) -> None:
        w = self.w
        # r00: the pulse at once, the push-in on "zoom", the toy and its
        # pixel count as the sentence ends
        t_drone = w("drone", end=True)
        self.retime(("Freeze", 0.0), ("Zoom", w("zoom")), ("show", t_drone), ("pixels", t_drone + 0.01))
        r00_zoom.Zoom.beat_anim(self)
        self.settle()
        self.enter(3)
        # r01: the boards at "CPU", the walk from "paints" to "while", its
        # caption before "one pixel per step", the SMs at "twenty-four"
        self.retime(("CPU", w("CPU")), ("paint", w("paints")), ("One", w("one", 3)), ("Meanwhile", w("while")),
                    ("twenty-four", w("twenty-four")), ("SMs", w("processing")),
                    ("idle", w("idle"), w("idle", end=True)))
        r01_cpu.Cpu.beat_anim(self)
