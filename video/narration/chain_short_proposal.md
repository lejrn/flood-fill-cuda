# A short cut of the chain: proposal

Status: rejected, 2026-12-09. A 1:47 cut was built from this (seven
clips that replayed the chain cut's scenes on a shorter narration,
Kokoro voice, commit 1475d6e) and the user did not like it: "I did not
like the shortened version. It can be discarded." The commit is
reverted and its renders are deleted. The chain cut stays the video.

## Why

The user, 2026-12-09: "create another version, one that is really
shorter". The chain cut follows the Infinite Desk Shorts
(`reference/infinite-desk/README.md`), which run 36 to 94 s with 3 to 8
rungs. Ours is 400 s with 19 beats.

## The idea

The same story with five rungs, each one "But" and one "So":

| rung | So | But |
|---|---|---|
| 1 | one CPU core, a pixel per step | 225 ms on the 81 Mpx frame |
| 2 | 48 GPU blocks, a ring at once | a launch per blob: slower than the CPU |
| 3 | the GPU finds its seeds, one launch | about 50 ms: every pixel rides the queue |
| 4 | the queue carries tiles, a warp per tile | (none: it leads into the next) |
| 5 | pieces and waves, six rounds | 2.2 ms, inside the budget |

What goes: the city and its 80 cameras, shared memory and the spill,
the second block, the sweep, the snake and the gate, diagonal steps,
the tags, the giant square, the scoreboard and the small blob's two
sides. What stays honest: "A small frame is easy" for the CPU is said
aloud, and the last number keeps "once the frame is on the card".

Every number is one the long cut already checks (`numbers.py`): 33 ms,
81 Mpx, 225 ms, 48 blocks, about 2,500 blobs, about 50 ms, 32 x 32, 32
threads, 6 rounds, 2.2 ms.

## The text

7 beats, 1,199 characters: about 94 s of paced narration at
Adam's rate in the long cut, so a cut of about 103 s.

### k0_hook (158 characters)

Picture: the drone show, the filter, the 33 ms meter (the intro's first 13 s).

```text
A camera films a drone show, and a filter turns each drone into a white blob. The job is to count them all, in every frame: thirty-three milliseconds a frame.
```

### k1_cpu (207 characters)

Picture: the zoom into one drone and the CPU's walk (r00, r01), then the 81 Mpx card: the stopwatch runs to 225 ms (i1's end).

```text
Start with one CPU core. It paints a pixel, queues its red neighbours, and repeats: one pixel per step. A small frame is easy. But a frame of eighty-one megapixels takes two hundred twenty-five milliseconds.
```

### k2_blocks (196 characters)

Picture: the 48 blocks on the square, a colour per block (r05), then the frame's launches and the needle at ~1,462 ms (r07).

```text
So move the fill onto the GPU: forty-eight blocks of threads paint a whole ring at once. But every blob needs its own launch, and this frame holds twenty-five hundred. That is slower than the CPU.
```

### k3_seeds (204 characters)

Picture: the seeds spark on the frame, one launch, the needle at 53.9 ms, the queue counter (r09).

```text
So let the GPU find a starting pixel, a seed, in every blob, and fill them all in one launch: about fifty milliseconds. Faster than the CPU, but still over budget, because every red pixel rides the queue.
```

### k4_tiles (191 characters)

Picture: the tile grid lands on a blob, the warp card and its sweeps (r10).

```text
So the queue carries tiles instead of pixels: squares of thirty-two by thirty-two. One warp, thirty-two threads that run in step, fills a whole tile in its registers: the threads' own memory.
```

### k5_waves (196 characters)

Picture: the crop's pieces and waves (r12), then the whole frame and the needle at 2.21 ms (r13).

```text
Then every tile finds the pieces of blobs inside it, and the seeds send waves from piece to piece. Six rounds, and every blob is counted: two point two milliseconds, once the frame is on the card.
```

### k6_end (47 characters)

Picture: the live drones, then the title card (r14's end).

```text
Inside the budget. Every drone, in every frame.
```

## What it costs

- Voice: 1,199 credits (one a character), in 9 takes: a take holds at
  most 200 characters, and two of the seven beats are just over that.
- Build: a new cut ("short") beside the chain cut. Each beat reuses an
  existing scene's pictures on a new, shorter timeline, so every one of
  the seven needs its cues written again; the claims get their own
  list.
- The long cut stays as it is.

## Open

1. The length: about a minute and a half. A one-minute cut would drop
   rung 2 or merge rungs 4 and 5.
2. The city: it is out, because its numbers (166 Mpx, 16 threads, 39
   ms) are not the test frame's (81 Mpx, one core, 225 ms), and the
   short cut has no room to say both. One sentence could bring it back
   at the cost of about 8 s.
