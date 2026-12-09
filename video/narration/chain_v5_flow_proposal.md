# Chain cut v5: a pass for flow over the whole narration (proposal)

Status: taken in full. The intro (i0 and i1) was voiced and built on
2026-12-08; the other 16 changed beats on 2026-12-09 (video 0.15.0),
when the intro's city also became Indianapolis (OpenStreetMap data).

## Why

The user, 2026-12-08, after the camera-network intro:

1. Rework the narration so it flows better: go over the whole
   transcript.
2. The site should be a map of a big city with towns, lookout points on
   its border at least 3 km apart, two to four cameras on each point.
3. Say why 80 cameras are a problem: 80 frames arrive at once, and the
   CPU cannot finish them in 33 ms, so the video cannot stay at 30
   frames a second.

## What the pass does

- Full sentences where the script had fragments, and a joining word
  where two sentences belong together.
- Each term is named once in plain words when it first appears (SM,
  gate, warp, registers).
- The intro says where 33 ms comes from (30 frames a second) and what
  "too slow" means (the next frames are already waiting).
- The order of ideas, every number and every claim stay as they are, so
  each scene keeps its pictures. Most cue words stay; a scene whose cue
  word moved gets its cue edited.
- "Freeze.", "Why?" and "Size is won." stay short on purpose.

## What it costs

| | now | proposed |
|---|---:|---:|
| characters | 3,911 | 4,737 |
| narration, about | 327 s | 396 s |
| beats that change | | 18 of 19 |

Voicing all 18 changed beats is about 4,687 credits
(one a character). Every changed beat's scene is rendered again in both
layouts, and its cues are checked.

The intro alone (i0 and i1: points 2 and 3 above) is
850 credits and one clip.

## The city (point 2)

A draft is built on branch `video-intro-city`: `assets/make_city_map.py`
draws a made-up metropolitan area (40 x 25 km: a coast, a river, a
centre, seven towns, street grids, ring roads) and puts 26 lookout
points on its 85 km border, 3.1 km apart at the least, with 2, 3 or 4
cameras each: 80 in all, the measured frame's count. `scenes/chain/
site.py` lays the map on a plate in the 3D look, a post with a camera
head for each bearing, the server at the centre.

The city is invented, so no real place is shown as guarded and no map
data is anyone else's. A real city is possible (OpenStreetMap data,
with its credit line on screen and in the notices): the user's call.

## Beat by beat

### i0_problem (129 -> 197 characters)

Now:

```text
A camera films a drone show; a filter turns each drone into a white blob. Count them all, every frame: thirty-three milliseconds.
```

Proposed:

```text
A camera films a drone show. A filter turns each drone into a white blob, and the job is to count them all, in every frame. At thirty frames a second, that leaves thirty-three milliseconds a frame.
```

### i1_compare (405 -> 653 characters)

Now:

```text
A frame this small is easy for the CPU: under one millisecond. Now guard a whole site: eighty full HD cameras around it, all streaming to one server. Together: a hundred sixty-six megapixels, every thirty-three milliseconds. All sixteen CPU threads together need thirty-nine. Our test frame is half that size, and one core needs two hundred twenty-five. Where does the GPU win? Two places: size and count.
```

Proposed:

```text
A frame this small is easy for the CPU: under one millisecond. But now guard a whole city. Lookout points ring it, three kilometres apart, with a few cameras on each: eighty full HD cameras, all streaming to one server. So every thirty-three milliseconds, eighty frames arrive together: a hundred sixty-six megapixels. All sixteen CPU threads need thirty-nine milliseconds to count them. Too slow: the next eighty frames are already waiting, and the video can no longer keep thirty frames a second. Our test frame is half that size, and one core needs two hundred twenty-five milliseconds for it. So where can the GPU win? In two places: size and count.
```

### r00_zoom (unchanged)

```text
Freeze. Zoom into one drone until its pixels show.
```

### r01_cpu (129 -> 181 characters)

Now:

```text
On the CPU: paint a pixel, queue its red neighbours, repeat. One pixel per step, on one core, while twenty-four GPU SMs sit idle.
```

Proposed:

```text
The CPU fills it like this: paint a pixel, queue its red neighbours, repeat. One pixel per step, on one core. Meanwhile the GPU's twenty-four processing units, called SMs, sit idle.
```

### r02_one_block (208 -> 235 characters)

Now:

```text
So move it onto one SM, its queue in the SM's shared memory: two hundred fifty-six workers, called threads, in one block, paint a whole ring at once. But on one small blob, the CPU still wins. So: size first.
```

Proposed:

```text
So move the work onto one SM. Its queue lives in the SM's own shared memory, and two hundred fifty-six workers, called threads, form one block that paints a whole ring at once. But on one small blob, the CPU still wins. So: size first.
```

### r03_giant (204 -> 212 characters)

Now:

```text
On one giant blob, that queue overflows: a block gets only forty-eight kilobytes of shared memory, and this queue needs over a hundred. So the overflow spills to global memory: the card's eight gigabytes.
```

Proposed:

```text
Make the blob giant, and that queue overflows: a block gets only forty-eight kilobytes of shared memory, and this queue needs over a hundred. So the overflow spills into global memory: the card's eight gigabytes.
```

### r03b_one_sm (80 -> 94 characters)

Now:

```text
Now one block is a little faster than the CPU. But that's one SM of twenty-four.
```

Proposed:

```text
Now one block is a little faster than the CPU. But it is using only one SM out of twenty-four.
```

### r04_two_blocks (336 -> 397 characters)

Now:

```text
So add a second block on a second SM. Squeezed onto one SM, two blocks ran one point seven times slower. But shared memory is private to its block. So the whole queue moves to global memory: every new pixel's address is written there. On big blobs, measured, that's no slower. Two blocks are twice as fast. But twenty-two SMs stay dark.
```

Proposed:

```text
So add a second block, on a second SM: squeezed onto one SM, two blocks ran one point seven times slower. But shared memory is private to its block, so two blocks cannot share a queue there. The whole queue moves to global memory, where every new pixel's address is written. On big blobs, we measured, that is no slower. Now two blocks are twice as fast as one. But twenty-two SMs still stay dark.
```

### r05_all_blocks (344 -> 392 characters)

Now:

```text
So use every SM: forty-eight blocks, two on each. Eight and a half times the CPU. Each colour is one block: they share one queue, so their pixels mix, and small rings keep only a few busy. We also tried other threads per block and block counts: on a smaller square, the best gained fifteen percent. We kept forty-eight by two hundred fifty-six.
```

Proposed:

```text
So use every SM: forty-eight blocks, two on each. That is eight and a half times faster than the CPU. Each colour here is one block. They share one queue, so their pixels mix, and a small ring keeps only a few of them busy. We also tried other block counts and other threads per block: on a smaller square, the best gained fifteen percent. We kept forty-eight blocks of two hundred fifty-six.
```

### r05b_snake (124 -> 182 characters)

Now:

```text
But on a thin snake, forty-eight blocks lose to one. Why? Every ring, the chip stops twice at a gate, two microseconds each.
```

Proposed:

```text
But on a thin snake, forty-eight blocks lose to one. Why? After every ring the whole chip stops twice at a gate, where all the blocks wait for each other: two microseconds each time.
```

### r06_diagonals (86 -> 115 characters)

Now:

```text
So pass fewer gates: step diagonally too. On a square, half the rings, half the gates.
```

Proposed:

```text
So pass fewer gates: let the fill step diagonally too. On a square, that halves the rings, and the gates with them.
```

### r07_real_frame (135 -> 168 characters)

Now:

```text
Size is won. Now count: twenty-five hundred blobs in the big frame, one launch each. Slower than the CPU: we built for size, not count.
```

Proposed:

```text
Size is won. Now count. The big frame holds twenty-five hundred blobs, and each one needs its own launch. That is slower than the CPU: we built for size, not for count.
```

### r08_tags (283 -> 332 characters)

Now:

```text
So tag each queue entry with its blob: one spare bit of the entry's word, in global memory. Each new pixel inherits the tag, and the tag picks its colour: its label. One bit tells two blobs apart: two per launch, faster. But still slower than the CPU: only two seeds, each handed in.
```

Proposed:

```text
So tag every queue entry with its blob, in one spare bit of the entry's word in global memory. Each new pixel inherits the tag, and the tag picks its colour: its label. One bit tells two blobs apart, so one launch fills two blobs, and that is faster. But it is still slower than the CPU: only two seeds a launch, each one handed in.
```

### r09_seeds (165 -> 202 characters)

Now:

```text
So the GPU finds its own seeds: every blob in one fill launch, about fifty milliseconds. Faster than the CPU. But over budget: every red pixel still rides the queue.
```

Proposed:

```text
So let the GPU find its own seeds, and fill every blob in one launch: about fifty milliseconds. Now it is faster than the CPU. But it is still over budget, because every red pixel still rides the queue.
```

### r10_tiles (367 -> 398 characters)

Now:

```text
So the queue carries tiles, not pixels: squares of thirty-two by thirty-two. One warp, thirty-two threads that run in step, takes a tile. Each thread holds one row, one bit per pixel. The row sits in registers: the thread's own memory, closer than shared memory. Fill along every row at once, step diagonally, fill along the columns, and repeat until nothing changes.
```

Proposed:

```text
So the queue carries tiles instead of pixels: squares of thirty-two by thirty-two. One tile goes to one warp: thirty-two threads that run in step. Each thread holds one row of the tile, one bit per pixel, in its registers: the thread's own memory, closer even than shared memory. Together they fill along every row at once, step diagonally, fill along the columns, and repeat until nothing changes.
```

### r11_rounds (291 -> 317 characters)

Now:

```text
Only the tile's border bits go out, into the tiles around it, and those join the next round's queue. One gate per round, not two per ring. On the giant square, four thousand rings become a hundred twenty-seven rounds: from a hundred milliseconds to three. But that's one blob, from one seed.
```

Proposed:

```text
Only the tile's border bits leave it, into the tiles around it, and those tiles join the next round's queue. That is one gate per round, not two per ring. On the giant square, four thousand rings become a hundred twenty-seven rounds, and a hundred milliseconds become three. But that is still one blob, from one seed.
```

### r12_pieces (263 -> 281 characters)

Now:

```text
So first, every tile finds the blob pieces inside it, in registers, all at once. Some pieces are seeds: each seed sends a wave from piece to piece, one round at a time. Where two waves meet, the meeting is noted, and at the end each blob keeps its smallest label.
```

Proposed:

```text
So first, every tile finds the pieces of blobs inside it, in its registers, all tiles at once. Some pieces are seeds, and each seed sends a wave from piece to piece, one round at a time. Where two waves meet, the meeting is noted, and at the end each blob keeps its smallest label.
```

### r13_frame (155 -> 167 characters)

Now:

```text
On the big frame: over eleven thousand seeds, six rounds, every blob counted. Two point two milliseconds, once the frame is on the card: inside the budget.
```

Proposed:

```text
On the big frame, that is over eleven thousand seeds, six rounds, and every blob counted: two point two milliseconds, once the frame is on the card. Inside the budget.
```

### r14_reveal (157 -> 164 characters)

Now:

```text
One huge blob, or many at once: the GPU. And one small blob? In kernel time, the GPU now; with the copy to the card, still the CPU. Every drone, every frame.
```

Proposed:

```text
So, one huge blob, or many at once: the GPU. And one small blob? In kernel time, the GPU now; with the copy to the card, still the CPU. Every drone, in every frame.
```
