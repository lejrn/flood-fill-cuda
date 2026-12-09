"""The short cut's frame clip: r13, word for word (the whole frame in
six rounds, 2.21 ms once it is on the card, inside the budget). Chain
states 17 -> 18. The beat's text is the chain cut's, so its own words
are the cues.
"""
from __future__ import annotations

from scenes.chain import r13_frame
from scenes.short.base import ShortScene


class BigFrame(ShortScene, r13_frame.BigFrame):
    short_beat = "s5_frame"
    k, next_k = 17, 18
    hold = 1.8              # base.HOLD's r13_frame

    def beat_anim(self) -> None:
        self.words = [list(x) for x in self.real]
        r13_frame.BigFrame.beat_anim(self)
