"""ShortScene: one clip of the short cut (narration/script_short.md).

The short cut tells the chain cut's story in two minutes. A clip plays a
scene of the chain cut, its `beat_anim` unchanged, on the short cut's
words: the chain scene asks for its cue words (`cue("seeds")`), and
`retime()` answers with the times of the short narration's own words.
So the pictures, the numbers and the states are the chain cut's, and a
change there reaches both cuts.

- A clip starts on chain state `k` and ends on chain state `next_k`,
  the state the next clip starts on (states under CHAIN_CUT=short: one
  scoreboard pill, see state.SHORT). Where the chain cut has beats in
  between, the clip itself bridges them (seeds.py's lead-in, tiles.py's
  tail).
- `w(word)` is a word time of the short narration; `retime()` builds
  the word list the chain scene reads; `enter(k)` hands over to the next
  chain state inside a clip (cpu.py plays two chain scenes).
- `hold` is the clip's silent tail, as base.HOLD is the chain cut's.

Render through `build/assemble.py --cut short` (it sets CHAIN_CUT and
VOICE).
"""
from __future__ import annotations

from manim import FadeOut

from narration.common import read_words
from scenes.chain.base import BREATH, ChainScene, _norm, fr
from scenes.chain.state import BEATS, SHORT, chain_state
from scenes.style import OUT, beat_seconds, voice


class ShortScene(ChainScene):
    short_beat: str = ""
    k: int = 2                  # the chain state this clip starts on
    next_k: int | None = None   # the chain state the next clip starts on (None: the last clip)
    hold: float = BREATH

    def setup(self) -> None:
        if not SHORT:
            raise SystemExit("the short cut's scenes need CHAIN_CUT=short (build/assemble.py --cut short)")
        super().setup()
        self.real = read_words(OUT / voice()).get(self.short_beat, [])
        self.words = []

    def target_seconds(self) -> float:
        return beat_seconds(self.short_beat, 8.0) + self.hold

    # ---- words
    def w(self, word: str, n: int = 1, end: bool = False) -> float:
        """Start (or end) of the n-th `word` of this clip's own narration."""
        hits = [x for x in self.real if _norm(x[0]) == _norm(word)]
        if len(hits) < n:
            if not self.real:
                return min(self.elapsed() + 0.5, self.target_seconds())
            raise ValueError(f"{self.short_beat}: no occurrence {n} of {word!r}")
        return float(hits[n - 1][2] if end else hits[n - 1][1])

    def retime(self, *rows) -> None:
        """The words the chain scene will ask for, in its own order:
        (cue word, start) or (cue word, start, end)."""
        out = []
        for r in rows:
            word, a = r[0], float(r[1])
            out.append([word, a, float(r[2]) if len(r) > 2 else a + 0.3])
        if any(b[1] < a[1] for a, b in zip(out, out[1:])):
            raise ValueError(f"{self.short_beat}: cue times out of order: {out}")
        self.words = out

    def speech_end(self) -> float:
        return float(self.real[-1][2]) if self.real else beat_seconds(self.short_beat, 8.0)

    # ---- states
    def enter(self, k: int) -> None:
        """Inside a clip: the picture is chain state k now (the chain scene
        that just ran ended on it), and the next chain scene starts from it."""
        self._hooks = []
        if self._clock is not None:
            self._clock.remove_updater(self._tick_fn)
        for m in list(self.mobjects):
            self.remove(m)
        self.k, self.beat = k, BEATS[k]
        self.state = chain_state(k, self.Lay)
        self.add(*self.state.mobs())
        self.floors = list(self.state.floors)
        self.machine = self.state.machine
        self.over = dict(self.state.over)
        self.cap = self.state.cap
        self.extras = []
        self._clock = None
        self._attach_clock()

    def construct(self) -> None:
        self.beat_anim()
        self.settle()
        if self.next_k is None:
            self.finish(fade=0.5)
            return
        if self.extras:
            self.play(*[FadeOut(m) for m in self.extras], run_time=fr(3))
        self.write_snap_time()
        self.k = self.next_k - 1            # snap() goes to chain_state(self.k + 1)
        self.snap()
        self.finish(fade=0)
