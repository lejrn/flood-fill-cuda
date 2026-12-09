"""The short cut's pieces clip: r12 (every tile finds its pieces, seeds
send waves from piece to piece, each blob keeps its smallest label).
Chain states 16 -> 17.

r12's timeline has floors the short sentences do not always leave: six
rounds between "wave" and "meet", the ticks before the marks fade, the
fade before the blobs take one hue. Each cue is its word's time or the
floor, whichever is later.

"So every tile finds the pieces of blobs inside it. Some pieces are
seeds, and each seed sends a wave from piece to piece, round by round.
Where two waves meet, the blob keeps the smallest label."
"""
from __future__ import annotations

from scenes.chain import r12_pieces
from scenes.short.base import ShortScene


class Pieces(ShortScene, r12_pieces.Pieces):
    short_beat = "s4_pieces"
    k, next_k = 16, 17
    hold = 2.2

    def beat_anim(self) -> None:
        w = self.w
        t_wave = w("wave")
        t_meet = max(w("meet"), t_wave + 6 * r12_pieces.GAP + r12_pieces.CLAIM_LEAD + 0.2)
        t_end = max(w("keeps"), t_meet + 1.15)
        t_small = max(w("smallest"), t_end + 0.4)
        t_label = max(w("label"), t_small + 0.2)
        self.retime(("pieces", w("pieces")), ("Some", w("Some")), ("seeds", w("seeds"), w("seeds", end=True)),
                    ("each", w("each")), ("wave", t_wave), ("meet", t_meet), ("end", t_end),
                    ("smallest", t_small), ("label", t_label))
        r12_pieces.Pieces.beat_anim(self)
