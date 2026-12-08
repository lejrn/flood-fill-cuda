"""Join per-sentence takes into beat audio, keeping the voice's own word times.

Usage (from video/):
    uv run narration/import_parts.py --src out/adam_v5_chain_raw --out adam_unpaced_chain \
        --script script_chain.md --voice "elevenlabs:Adam (bfGb7JTLUnZebZRiFYyq) eleven_v3"

For a voice whose tool takes at most a couple of hundred characters a
call (the ElevenLabs "Compare Voices" app: 200), so a long beat is voiced
as two or three takes cut at sentence ends. The source folder holds, per
beat and part k = 0, 1, ...:

    <beat>.<k>.mp3          the take
    <beat>.<k>.words.json   {"text": ..., "words": [[word, start, end], ...]}

The parts' texts, joined by a space, must equal the beat's text in the
script, and each part's words must be that part's text. Every part is
trimmed like the other voices, brought to one loudness (the takes are
separate generations), and joined with --join seconds of silence; the
word times move with their part.

Two things about such takes, both found by looking at the audio:

- The voice's word times are contiguous and loose near a pause: the pause
  belongs to the word before or after it, so a sentence's first word can
  "start" most of a second before it is heard. Each word is pulled in to
  the speech inside its own span (`snap_words`), and every punctuation
  mark is then put on the pause the voice made for it (`pin_pauses`), so
  pace.py stretches that pause and not a stop consonant inside a word.
- A take starts on its first sound and stops on its last, with no air
  round it: the last 50 ms are still speech. The edges are ramped
  (`fade_edges`) so the cut is not heard.

Writes out/<out>/<beat>.wav,
narration.wav, timing.json and words.json, so pace.py and
`assemble.py --voice <out>` read it like any other narration.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from align import HOP, energy, pauses, quiet_mask
from common import HERE, load_beats, script_path, trim_bounds, write_timing, write_words


def speech_rms(audio: np.ndarray, sr: int) -> float:
    """RMS over the frames that carry speech (within 30 dB of the loudest)."""
    e = energy(audio, sr)
    loud = e[e > e.max() * 10 ** (-30 / 20)]
    return float(np.sqrt((loud ** 2).mean())) if loud.size else 0.0


def snap_words(rows: list, audio: np.ndarray, sr: int, min_gap: float = 0.1) -> list:
    """Pull each word's start and end in to the speech inside its span,
    where the span begins or ends with at least min_gap seconds of quiet."""
    quiet = quiet_mask(audio, sr)
    out, silent = [], []
    for w, a, b in rows:
        i0, i1 = int(round(a / HOP)), min(len(quiet), int(round(b / HOP)))
        loud = np.flatnonzero(~quiet[i0:i1])
        if loud.size:
            first, last = (i0 + loud[0]) * HOP, (i0 + loud[-1] + 1) * HOP
            if first - a >= min_gap:
                a = first
            if b - last >= min_gap:
                b = last
        elif b - a >= min_gap:
            silent.append(len(out))
        out.append([w, round(a, 3), round(b, 3)])
    # A span with no speech in it: the voice put a short word ("But", "The")
    # wholly inside the pause before it. It is spoken at the head of the next
    # word's speech, so it is moved there.
    for k in silent:
        if k + 1 < len(out):
            nxt = out[k + 1][1]
            out[k][1], out[k][2] = round(max(out[k][1], nxt - 0.12), 3), nxt
    return out


PAUSE_DB = -30.0   # this voice breathes in its pauses: a pause is this far under the take's loudest frame
MARK = re.compile(r"[.?!:;,]+$")
LETTER = 0.04      # seconds a letter takes at least, to keep a moved word from collapsing
FAR = 1.5          # what a pause loses, in seconds of length, per second from the voice's own gap


def _least(word: str) -> float:
    return LETTER * max(2, len(re.sub(r"[^A-Za-z0-9]", "", word)))


def pin_pauses(rows: list, audio: np.ndarray, sr: int, min_len: float = 0.08) -> tuple[list, int, int]:
    """Put each punctuation mark on the pause the voice made for it.

    For a word that ends a clause, the clause's pause is looked for between
    the word's middle and the end of the next word: the longest one, less
    FAR seconds for each second it lies from the gap the voice's times
    give. The word ends where the pause starts and the next word starts
    where it ends. Words pushed by
    that keep their order and a least length. Returns (rows, marks pinned,
    marks with no pause: the voice ran on)."""
    runs = pauses(audio, sr, min_len=min_len, rel_db=PAUSE_DB)
    out = [[w, float(a), float(b)] for w, a, b in rows]
    pinned = missed = 0
    for i in range(len(rows) - 1):
        if not MARK.search(rows[i][0].rstrip("\"')")):
            continue
        lo = (rows[i][1] + rows[i][2]) / 2
        hi = rows[i + 1][2] - 0.03
        gap0, gap1 = rows[i][2], rows[i + 1][1]
        # the longer the pause and the nearer the gap the voice's times give, the better:
        # a stop consonant in the gap loses to the real pause just after it, and
        # the next clause's pause, further off, loses to this one
        near = [((b - a) - FAR * max(0.0, a - gap1, gap0 - b), a, b) for a, b in runs if b > lo and a < hi]
        if not near:
            missed += 1
            continue
        _, a, b = max(near)
        pinned += 1
        out[i][2] = a
        for k in range(i, -1, -1):                 # words before the pause: end by it, in order
            if k < i:
                out[k][2] = min(out[k][2], out[k + 1][1])
            out[k][1] = min(out[k][1], max(0.0, out[k][2] - _least(out[k][0])))
            if k and out[k - 1][2] <= out[k][1]:
                break
        out[i + 1][1] = b
        for k in range(i + 1, len(out)):           # words after it: start after it, in order
            if k > i + 1:
                if out[k][1] >= out[k - 1][2]:
                    break
                out[k][1] = out[k - 1][2]
            out[k][2] = max(out[k][2], out[k][1] + _least(out[k][0]))
    return [[w, round(a, 3), round(b, 3)] for w, a, b in out], pinned, missed


def fade_edges(audio: np.ndarray, sr: int, head: float = 0.008, tail: float = 0.05) -> np.ndarray:
    """Ramp a take's first and last milliseconds, so a take that starts or
    stops inside its sound is not heard as a cut."""
    audio = audio.copy()
    n0, n1 = min(len(audio), int(sr * head)), min(len(audio), int(sr * tail))
    audio[:n0] *= np.linspace(0.0, 1.0, n0, dtype=np.float32)
    audio[len(audio) - n1:] *= np.linspace(1.0, 0.0, n1, dtype=np.float32) ** 2
    return audio


def load_part(mp3: Path) -> tuple[np.ndarray, int, list, str, tuple[int, int]]:
    audio, sr = sf.read(str(mp3), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    meta = json.loads(mp3.with_suffix(".words.json").read_text(encoding="utf-8"))
    said = [w for w, _, _ in meta["words"]]
    if said != meta["text"].split():
        raise SystemExit(f"{mp3.name}: the take's words are not its text")
    lo, hi = trim_bounds(audio, sr)
    shift = lo / sr
    rows = snap_words(meta["words"], audio, sr)
    rows, pinned, missed = pin_pauses(rows, audio, sr)
    rows = [[w, round(max(0.0, a - shift), 3), round(b - shift, 3)] for w, a, b in rows]
    return fade_edges(audio[lo:hi], sr), sr, rows, meta["text"], (pinned, missed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="folder with <beat>.<k>.mp3 and .words.json")
    ap.add_argument("--out", required=True, help="folder under out/ (the VOICE the scenes read)")
    ap.add_argument("--voice", required=True, help="free text recorded in timing.json")
    ap.add_argument("--gap", type=float, default=0.4, help="silence between beats, seconds")
    ap.add_argument("--join", type=float, default=0.15, help="silence between two parts of a beat, seconds")
    ap.add_argument("--script", default=None, help="narration file under narration/ (default script.md)")
    args = ap.parse_args()

    src = args.src if args.src.is_absolute() else HERE.parent / args.src
    out = HERE.parent / "out" / args.out
    out.mkdir(parents=True, exist_ok=True)

    beats = load_beats(script_path(args.script))
    parts: dict[str, list] = {}
    sr = None
    for beat in beats:
        files = sorted(src.glob(f"{beat.name}.[0-9]*.mp3"), key=lambda p: int(p.name.split(".")[-2]))
        if not files:
            raise SystemExit(f"missing {src}/{beat.name}.0.mp3")
        loaded = [load_part(p) for p in files]
        if " ".join(part[3] for part in loaded) != beat.text:
            raise SystemExit(f"{beat.name}: the parts' texts do not add up to the script's text")
        for _, part_sr, *_ in loaded:
            if sr is not None and part_sr != sr:
                raise SystemExit(f"{beat.name}: {part_sr} Hz, the others are {sr} Hz")
            sr = part_sr
        parts[beat.name] = loaded

    levels = [speech_rms(a, sr) for loaded in parts.values() for a, *_ in loaded]
    target = float(np.median(levels))

    durations: dict[str, float] = {}
    words: dict[str, list] = {}
    joined: list[np.ndarray] = []
    for beat in beats:
        pieces, rows, t, gains = [], [], 0.0, []
        for k, (audio, _, part_rows, *_) in enumerate(parts[beat.name]):
            if k:
                pieces.append(np.zeros(int(sr * args.join), dtype=np.float32))
                t += int(sr * args.join) / sr
            gain = float(np.clip(target / (speech_rms(audio, sr) or target), 0.5, 2.0))
            gain = min(gain, 0.98 / (float(np.abs(audio).max()) or 1.0))
            gains.append(20 * np.log10(gain))
            pieces.append(audio * gain)
            rows += [[w, round(a + t, 3), round(b + t, 3)] for w, a, b in part_rows]
            t += len(audio) / sr
        audio = np.concatenate(pieces).astype(np.float32)
        sf.write(out / f"{beat.name}.wav", audio, sr)
        durations[beat.name] = len(audio) / sr
        words[beat.name] = rows
        joined += [audio, np.zeros(int(sr * args.gap), dtype=np.float32)]
        marks = [part[4] for part in parts[beat.name]]
        ran_on = sum(m for _, m in marks)
        print(f"{beat.name:18s} {durations[beat.name]:6.2f} s  {len(gains)} part(s)  gain "
              + " ".join(f"{g:+.1f}" for g in gains) + f" dB  pauses pinned {sum(p for p, _ in marks)}"
              + (f", {ran_on} mark(s) with no pause" if ran_on else ""))

    track = np.concatenate(joined[:-1])
    sf.write(out / "narration.wav", track, sr)
    timing = write_timing(out, args.voice, durations, args.gap)
    write_words(out, words, "the voice's own word times, snapped to the speech and pinned on its pauses (import_parts.py)")
    print(f"total {len(track) / sr:.2f} s  ->  {out / 'narration.wav'}\n{timing}")


if __name__ == "__main__":
    main()
