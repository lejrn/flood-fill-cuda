"""The short cut's tiles clip: r10 (the queue carries tiles, one warp
closes a tile in its registers), then a pull back to the frame.

Starts on chain state 14, ends on chain state 16. r10 ends on state 15,
the tile context; the chain cut's r11 then shows the rounds and the
giant square and pulls back to the frame with one blob blue. Here the
tail does only the pull back, and the caption r10 lands on is already
r11's last one, "1 blob" / "from 1 seed" (state.SHORT).

The three sweeps of the first trip land on "rows", "diagonals" and
"columns"; the other three trips run through "until nothing changes" and
a little past it, never closer than r10's FAST_MIN. The warp card stays
up through "But a bit cannot tell blobs apart" (its caption says "1 bit
per pixel"); r10's fold, which the chain cut starts at "changes", starts
here at "this", and the pull back follows it.

"So the queue carries tiles instead of pixels: squares of thirty-two by
thirty-two. One warp, thirty-two threads in step, takes a tile, and each
thread holds one row of it in its registers: its own memory. Together
they fill along the rows, the diagonals and the columns, until nothing
changes. But a bit cannot tell blobs apart: this fills one blob, from
one seed."
"""
from __future__ import annotations

from scenes.chain import r10_tiles
from scenes.chain import state as st
from scenes.chain.base import fr
from scenes.short.base import ShortScene


class Tiles(ShortScene, r10_tiles.Tiles):
    short_beat = "s3_tiles"
    k, next_k = 14, 16
    hold = 1.2

    def pulse(self, *rings, seconds: float) -> None:
        # r10 outlines the shared-memory strip at "closer than shared
        # memory"; the short cut never names shared memory
        if len(rings) == 1 and abs(seconds - fr(16)) < 1e-6:
            return
        super().pulse(*rings, seconds=seconds)

    def beat_anim(self) -> None:
        w = self.w
        t_reg = w("registers")
        t3 = w("columns")
        t_and = max(w("until"), t3 + 0.3)
        t_until = max(w("nothing"), t_and + 3 * r10_tiles.FAST_MIN + 0.05)
        t_none = max(w("changes"), t_until + 0.45)
        self.retime(("So", w("So")), ("tiles", w("tiles")), ("thirty-two", w("thirty-two")), ("One", w("One")),
                    ("thirty-two", w("thirty-two", 3)), ("run", w("step")), ("Each", w("each")), ("row", w("row")),
                    ("pixel", w("it")), ("registers", t_reg, w("registers", end=True)), ("closer", w("own")),
                    ("shared", w("memory")), ("along", w("rows")), ("step", w("diagonals")), ("fill", t3),
                    ("and", t_and), ("until", t_until), ("nothing", t_none), ("changes", max(w("this"), t_none + 1.2)))
        r10_tiles.Tiles.beat_anim(self)
        # ---- the tail: back to the whole frame, the closed blob blue among the red ones
        self.settle()
        rpx = self.floor.rpx
        self.floor_blend(st.floor_raster("tile_ctx", rpx), st.floor_raster("frame_one_blob", rpx), frames=10)
