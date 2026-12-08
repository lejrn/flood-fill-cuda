# Chain cut v5: a camera network in the intro (proposal)

Status: built, 2026-12-08. The user picked variant B (80 cameras), and
it is in the cut (video 0.13.0; HANDOFF section 13). Against the shots
below: the frames do not fly into the wall, the wall's cells fill as
the pulses arrive; the beat grew by 12.4 s, not 9.

## Why

The user, 2026-12-08: one ordinary camera (1080p, at most 4K) is no
problem for the CPU, so where does an 81 Mpx frame come from? Their
idea: many cameras that stream to one server with a GPU.

39 cameras of 1080p are 80.9 Mpx every 33 ms. The intro should show
that network, in the video's 3D look, so the big frame has a reason.

## What was measured

Session `ch09_20261208T171311Z` (ch09's README, "39 cameras in one
frame"): 39 drone masks, each scaled to 1080 x 1920, in one frame of
81.0 Mpx with 34,019 blobs.

| who | ms | against the 33 ms budget |
|---|---:|---|
| one CPU core, labels only | 120.6 | 3.6x over |
| 16 CPU threads (tiles) | 21.28 | inside, every core busy |
| GPU, on the card | 1.952 | 6% of it |
| GPU with the copies | 52.33 | over |

## The decision this proposal makes

Only the intro changes. The stopwatch stays on the 81 Mpx test frame
and still reads 225 ms.

Why not the cameras' own 121 ms: the grey CPU tick on the goal meter
stays on screen for the whole cut, and r13's "GPU 100x" is 225 against
2.21 ms. A 121 ms tick would mean rendering every clip again, and the
tick and the ratio would no longer agree.

So the network explains the size, and the test frame of that size is
what the rest of the video works on, as it does today.

## Narration

`i0_problem` is unchanged (text, takes and picture):

```text
A camera films a drone show; a filter turns each drone into a white blob. Count them all, every frame: thirty-three milliseconds.
```

`i1_compare`, proposed (sentences 2 to 4 are new):

```text
A frame this small is easy for the CPU: under one millisecond. Now guard a whole site: thirty-nine full HD cameras around it, all streaming to one server. Together: eighty-one megapixels, every thirty-three milliseconds. On a frame that size, one CPU core needs two hundred twenty-five. Where does the GPU win? Two places: size and count.
```

Today's `i1_compare`, for comparison:

```text
A frame this small is easy for the CPU: under one millisecond. Now make the frame much bigger: eighty-one megapixels. The budget stays thirty-three milliseconds, but the CPU needs two hundred twenty-five. Where does the GPU win? Two places: size and count.
```

- "one CPU core" is now said: the 225 ms is one core.
- All 16 threads meet the budget (21 ms). The card says so in small
  type; it is not spoken.
- About 330 characters: three takes, about 330 credits. The beat grows
  by about 6 s, the cut to about 5:48.

## Shots (the intro clip, i0 + i1)

| # | at the words | picture |
|---|---|---|
| 1 | i0, all of it | as today: camera, filter, count, the budget meter |
| 2 | "A frame this small ..." | as today: the drone card, 0.59 Mpx, the CPU's bar at 0.679 ms |
| 3 | "Now guard a whole site" | the four panels dim. A ground plate rises in the 3D look, a fenced site on it. 39 camera posts appear along the fence, one after another, each with a faint cone to the sky. A few drone dots drift above |
| 4 | "all streaming to one server" | the video's CPU and GPU boards stand in the middle as the server. A thumbnail of its mask opens over every camera, and pulses run along lines from the cameras to the server |
| 5 | "Together: eighty-one megapixels, every thirty-three milliseconds" | the 39 thumbnails fly into a wall of 13 x 3 over the server: the measured frame itself, scaled down. Caption "39 x 1080p = 81 Mpx". The meter's "33 ms" pulses |
| 6 | "On a frame that size, one CPU core needs two hundred twenty-five" | the wall gives way to the test frame's card, as today ("81 Mpx", "test frame, 2,522 blobs"). The stopwatch runs past 33 ms to 225 ms and turns red. The row is named "CPU, one core"; under it, small: "16 threads: 21 ms" |
| 7 | "Where does the GPU win? Two places: size and count." | as today: the GPU's "?" pulses, the stage clears, the two pills |

The clip still ends on `chain_state(2)`, so r00_zoom and every later
clip stay as rendered.

## What is true on screen

- The network is an illustration: no 39 cameras were filmed. The wall
  is the measured frame (the video's drone masks, scaled to 1080p).
- "39 x 1080p = 81 Mpx": 39 x 2.0736 = 80.9.
- 225 ms is the test frame's, one core (V5). 21 ms is all 16 threads
  on the same frame (ch09, 21.06 ms).
- The cameras' own times (121, 21, 2 ms) are in ch09's README, not in
  the video.

## Variant B: 80 cameras, where the whole CPU misses the budget

The user, the same day: with 39 cameras all 16 threads still make it
(21 ms). Take more cameras, so the CPU as a whole is too slow.

Measured (ch09's README, sessions `ch09_20261208T174428Z` and
`ch09_20261208T175349Z`):

| cameras | frame | one core | 16 threads | GPU, on the card |
|---:|---:|---:|---:|---:|
| 39 | 81.0 Mpx | 120.1 | 20.22 | 1.959 |
| 50 | 103.8 Mpx | 158.4 | 25.40 | 2.521 |
| 64 | 132.9 Mpx | 209.1 | 32.00 | 3.231 |
| 80 | 166.1 Mpx | 257.1 | **38.73** | 4.025 |

50 cameras are not enough. 64 are on the line. 80 miss in every round
(37.8 to 41.4 ms).

`i1_compare` for 80 cameras:

```text
A frame this small is easy for the CPU: under one millisecond. Now guard a whole site: eighty full HD cameras around it, all streaming to one server. Together: a hundred sixty-six megapixels, every thirty-three milliseconds. All sixteen CPU threads together need thirty-nine. Our test frame is half that size, and one core needs two hundred twenty-five. Where does the GPU win? Two places: size and count.
```

What changes against the shots above:

- Shot 3: 80 cameras on the fence. Shot 5: a wall of 10 x 8, caption
  "80 x 1080p = 166 Mpx".
- A new moment at "All sixteen CPU threads together need thirty-nine":
  under the wall a bar "CPU, 16 threads" runs past the 33 ms line to
  38.7 ms and turns red.
- Shot 6 at "Our test frame is half that size ...": the wall shrinks
  into the test frame's card, and the one-core stopwatch runs to
  225 ms, as today. The meter's CPU tick stays at 225 ms.
- The small note "16 threads: 21 ms" stays on the test frame's card.

About 400 characters: three takes, about 400 credits. The beat grows
by about 9 s.

True on screen: 80 x 2.0736 = 165.9 Mpx; 81 / 166 = 0.49, "half that
size"; 38.73 ms said as "thirty-nine". The GPU's 4.0 ms is with the
frame on the card: with the copies it misses the budget too (169 ms).

## Work

1. Voice `i1_compare` (three takes, Adam, about 330 credits).
2. `scenes/chain/intro.py`: shots 3 to 6; new claim checks in
   `numbers.py` (39 cameras, 80.9 Mpx, 16 threads 21 ms).
3. A small asset: the 39 thumbnails and the wall, from the masks.
4. Render the intro in both layouts, assemble, check the seams.
5. Page video, captions, transcript, poster frame.

## Open

- A line-scan inspection line (glass, steel) as a second tangible
  example: the user liked it and wants it visualised. Not in this
  proposal; a candidate for the page or a later cut.
