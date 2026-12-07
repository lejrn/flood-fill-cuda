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
word times move with their part. The voice's word times are contiguous:
a pause belongs to the word before or after it, so a sentence's first
word can "start" most of a second before it is heard. Each word is
therefore pulled in to the speech inside its own span (`snap_words`).
Writes out/<out>/<beat>.wav,
narration.wav, timing.json and words.json, so pace.py and
`assemble.py --voice <out>` read it like any other narration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from align import HOP, energy, quiet_mask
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


def load_part(mp3: Path) -> tuple[np.ndarray, int, list, str]:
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
    rows = [[w, round(max(0.0, a - shift), 3), round(b - shift, 3)] for w, a, b in rows]
    return audio[lo:hi], sr, rows, meta["text"]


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
        if " ".join(t for *_, t in loaded) != beat.text:
            raise SystemExit(f"{beat.name}: the parts' texts do not add up to the script's text")
        for _, part_sr, _, _ in loaded:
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
        for k, (audio, _, part_rows, _) in enumerate(parts[beat.name]):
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
        print(f"{beat.name:18s} {durations[beat.name]:6.2f} s  {len(gains)} part(s)  gain "
              + " ".join(f"{g:+.1f}" for g in gains) + " dB")

    track = np.concatenate(joined[:-1])
    sf.write(out / "narration.wav", track, sr)
    timing = write_timing(out, args.voice, durations, args.gap)
    write_words(out, words, "the voice's own word times, snapped to the speech (import_parts.py)")
    print(f"total {len(track) / sr:.2f} s  ->  {out / 'narration.wav'}\n{timing}")


if __name__ == "__main__":
    main()
