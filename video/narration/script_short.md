# Narration script: the short cut ("from pixels to tiles" in two minutes)

Status 2026-12-09: a second cut beside the chain cut
(`script_chain.md`), which stays as it is. Built first with Kokoro, the
free local voice; Adam is recorded once the user has seen it.

The user, 2026-12-09: "create another version, one that is really
shorter", then "make a short version *in addition*. Do not delete the
last version." The first sketch is `chain_short_proposal.md`.

## The idea

The Infinite Desk shape (`reference/infinite-desk/README.md`) with four
rungs instead of the chain cut's nineteen beats:

| rung | So | But |
|---|---|---|
| 1 | one CPU core, a pixel per step | 225 ms on the 81 Mpx frame |
| 2 | the GPU finds its seeds, one launch | about 50 ms: every pixel rides the queue |
| 3 | the queue carries tiles, a warp per tile | a bit cannot tell blobs apart: one blob, from one seed |
| 4 | pieces and waves, six rounds | 2.2 ms, inside the budget |

Every clip plays a scene of the chain cut on the short cut's words
(`scenes/short/`): the pictures, the numbers and the claim checks are
the chain cut's. What is gone: the city, shared memory and the spill,
the block counts, the snake and the gate, diagonal steps, the launches
per blob, the tags, the giant square and the finale's card. The
scoreboard keeps one pill, "many blobs".

The proposal's rung "48 blocks, but a launch per blob" went: its
pictures sit in the middle of the size act, and the cut is shorter
without it. Its "A small frame is easy" moved into the hook, where the
drone card shows it.

7 beats, 1,469 characters.

## beat s0_hook

```text
A camera films a drone show, and a filter turns each drone into a white blob. The job is to count them all, in every frame: thirty-three milliseconds a frame. A small frame is easy for the CPU. But our test frame has eighty-one megapixels, and there one core needs two hundred twenty-five milliseconds.
```

- The long cut's intro without the city: camera, filter, count, the 33 ms meter; the drone card (CPU 0.679 ms); then the 81 Mpx test card, whose one-core stopwatch runs to 225 ms and leaves the CPU tick on the meter.

## beat s1_cpu

```text
Freeze, and zoom into one drone. One CPU core paints a pixel, queues its red neighbours, and repeats: one pixel per step, while the GPU's twenty-four processing units sit idle.
```

- r00's zoom, then r01's walk and its two captions, in one clip.

## beat s2_seeds

```text
So move the fill onto the GPU. It finds starting pixels, called seeds, in every blob, and fills them all in one launch: about fifty milliseconds. That is faster than the CPU, but still over budget, because every red pixel rides the queue.
```

- The GPU lights up (48 blocks), then r09: the seeds spark, the waves, the frame, the needle at 53.9 ms, the queue counter.

## beat s3_tiles

```text
So the queue carries tiles instead of pixels: squares of thirty-two by thirty-two. One warp, thirty-two threads in step, takes a tile, and each thread holds one row of it in its registers: its own memory. Together they fill along the rows, the diagonals and the columns, until nothing changes. But a bit cannot tell blobs apart: this fills one blob, from one seed.
```

- r10: the tile grid, the warp card, the sweeps. The card stays through "a bit cannot tell blobs apart"; at "this" it folds away and the picture pulls back to the frame: one blob blue, "1 blob" / "from 1 seed".

## beat s4_pieces

```text
So every tile finds the pieces of blobs inside it. Some pieces are seeds, and each seed sends a wave from piece to piece, round by round. Where two waves meet, the blob keeps the smallest label.
```

- r12: the crop's pieces, the seeds, six rounds of waves, the smallest label.

## beat s5_frame

```text
On the big frame, that is over eleven thousand seeds, six rounds, and every blob counted: two point two milliseconds, once the frame is on the card. Inside the budget.
```

- r13, word for word the long cut's beat: the whole frame, the needle at 2.21 ms, "many blobs: GPU 100x".

## beat s6_end

```text
Every drone, in every frame.
```

- The live drones on the floor, then the title card.

