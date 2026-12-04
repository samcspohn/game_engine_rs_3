# Physics: a million awake bodies at 30 fps (proposal)

Nothing here is built yet. This is a plan for making a step of 1M awake
rigid bodies fit in 33 ms on this machine, and the reasons behind it. The
current engines are in [physics](physics.md).

## Where the step goes now

A settled million-box bench (`--bodies 1000000 --piles 1024`) already steps in
about 31 ms, because most boxes sleep. The hard case is the first 100 steps,
when nearly every box is awake. `avbd` takes 207 ms a step there:

| Phase | ms |
|---|---|
| Awake and resting trees | 12 |
| Pair search and contacts | 18 (+ 4 other contact work) |
| Prepare constraints | 38 |
| Coloring | 14 |
| Body pass, 6 iterations | 74 |
| Team edge, dual update, finish | 19 |
| Sleep, moved list, tree order, warm cache | 16 |
| **Step** | **207** |

So the goal is about 6× on the awake case. The settled case is already there.

## The machine

Two EPYC 7713 sockets with 64 cores each, so 128 cores. Memory has four
levels of distance, not two.

- **Core.** 512 KB of L2 each.
- **CCX.** 8 cores share 32 MB of L3. There are 16, so 512 MB of L3 in all.
  Another CCX's cache is reached through the I/O die, which is slow.
- **Socket.** 8 DDR4 channels, about 150 GB/s in practice.
- **The other socket.** Reached over xGMI, with about twice the latency and
  much less bandwidth than local memory.

`avbd`'s teams ([one solver per socket](physics.md#one-solver-per-socket))
only see the socket level.

## Why it is memory, not math

- A `Constraint` is about 320 bytes, because it always holds 4 points of
  60 bytes. 2.67M of them is about 850 MB. The 272-byte contacts they are
  built from are another 730 MB.
- Each body reads about 5.3 constraints an iteration, about 1.7 KB. Six
  iterations over 1M bodies is about 10 GB a step. Over 74 ms that is about
  135 GB/s, half of what both sockets deliver. Some of it hits L3, so check it
  with counters first (see [Experiments](#experiments-before-building)).
- The math is small. A body's Newton step is a few hundred flops, so 6M of
  them is about 1 ms of the machine's AVX2 peak.
- A step makes about 15 full passes over a working set of about 1.6 GB, three
  times the whole L3. So every pass goes back to DRAM.
- A step also runs about 108 dispatches, and the body pass waits at a barrier
  after every color of every iteration. Each barrier spans both sockets.

The fix is to read DRAM once a step and do the rest in cache, with barriers
only between cores that share an L3.

## Proposal: cache-sized work units on one core

The CPU's strengths are big private caches, cheap branches and work
stealing. The plan leans on those, as PhysX and Jolt do on the CPU, rather
than on the global coloring a GPU needs.

1. **Islands from the broadphase.** Join the bodies of every overlapping box
   pair with the existing lock-free union-find, before the narrowphase. An
   island found this way is a little larger than one found from contacts.
   But it is known before any contact exists, so everything after it can run
   per island.
2. **One island on one core.** A 1,000-box pile is about 1,000 bodies and
   2,600 pairs, under 1 MB once compact. That fits in the core's L2 and L3
   share. The core runs the narrowphase, prepare, 6 iterations, the dual
   update and the integration for the island, and nothing else touches it.
   It needs no coloring and no barrier.
3. **Gauss-Seidel order is free.** One core solves the island's bodies in any
   order it likes. Sweeping from the supports upward, as shock propagation
   (Guendelman, Bridson and Fedkiw 2003) does, makes stacks converge in fewer
   iterations. Coloring cannot choose its order.
4. **Iterations per island.** An island stops once its largest error is under
   a bound, so a calm pile takes 2 iterations while one being hit takes 8.
   Uneven work like this suits work stealing and does not suit a GPU.
5. **Islands stay on their core.** An island keeps its smallest body serial as
   its key, and the same key goes to the same core next step. Its constraint
   buffer then sits on that core's node from step to step. The pool's
   splitter already gives share `k` to the same worker
   ([thread-pool](thread-pool.md#split)).
6. **Scheduling.** Islands are sorted largest first and handed out from a
   stealing queue, so one big island does not leave 127 cores waiting.

### Islands too big for one core

A heap of 100k connected boxes is one island, so it is cut into blocks by its
curve order.

- **Blocks.** A block holds about 15k bodies so that it fits in one CCX's
  L3. The CCX's 8 cores solve it, coloring inside the block only. Their
  barriers share an L3 line and take well under a microsecond.
- **Seams by mass splitting** (Tonge, Benevolenski and Voroshilov 2012). A
  body on a seam gets one copy in each block that touches it, each with its
  share of the mass. Blocks solve their copies on their own. After each
  iteration the copies are averaged. A block waits only for the blocks
  beside it, by a flag each one sets, so no barrier ever spans the machine.
- **Determinism.** Blocks are cut by space and body count, not by thread
  count, so two runs on any number of threads still match.
- Mass splitting was built for impulse solvers. Averaging the copies' AVBD
  positions is the same idea, but it is untested.

### Smaller data

- A constraint holds only the points it has. Spheres and capsules have 1 or 2.
- A constraint stays in its island's buffer from step to step, keyed by its
  pair, and keeps its own forces. That removes the 272-byte contact copy, the
  warm cache lookup, and most of `finish`.
- One stiffness per point for both tangents, and shared frames per pair.

### Estimated budget

These are guesses to test, not measurements.

| Phase | Now | Proposed |
|---|---|---|
| Trees and pair search, before narrowphase | 30 | 10–15 |
| Islands from pairs | (in sleep) | 2–3 |
| Narrowphase and prepare, per island | 38 + part of 18 | 10–15 |
| Coloring | 14 | 0 (big islands only) |
| Solve, dual and finish | 88 | 10–15 |
| Sleep and the rest | 37 | 5–8 |
| **Step** | **207** | **about 35–55** |

On 1,024 piles of 1,000 this lands near 33 ms. A single huge island will cost
more, because of the seams.

## Alternative: the GPU

AVBD was designed for GPUs. The 7900 XTX has 960 GB/s and 96 MB of
Infinity Cache, so even 10 GB a step is about 10 ms, and a full step might
take 15–25 ms.

- Poses would already be in VRAM. Physics would write the render transforms
  itself, so no physics body goes through staging and SDMA each frame.
- Gameplay would read poses one frame late, about 28 MB over PCIe, near
  1 ms. The pinned buffer belongs on the GPU's node.
- Contacts must be made where they are solved. A CPU narrowphase feeding a
  GPU solve would send about 200 MB a step over PCIe.
- The cost is porting the narrowphase and the mesh trees to shaders, sharing
  the GPU with rendering, and leaving the cores idle.

## Solver families considered for the CPU

| Family | Fit for the CPU | Why |
|---|---|---|
| Island Gauss-Seidel, AVBD per body | **best** | Cache-sized, no sync, any order, any iteration count |
| Mass splitting across blocks | good, for big islands | Independent blocks, sync only with neighbours |
| Colored solve, as now | fair | A barrier per color per iteration across the machine |
| Box2D v3 style SIMD batches | fair | 8 contacts a lane group, but needs coloring |
| Jacobi or PBD particles | poor | Needs many more iterations, and streams memory |
| Krylov or direct solves | poor | Global sums are global barriers |
| Half-rate stepping of far islands | a game-level option | Islands don't touch, so it is exact between them |

## Experiments before building

1. Count L3, local DRAM and remote DRAM fills in the body pass with Zen 3's
   `ls_dmnd_fills_from_sys.*` events.
2. Store only a constraint's real points and time the body pass. If it falls
   with the bytes, memory is the limit.
3. Time the 1M bench at 1 iteration and at 6. If each extra iteration costs
   as much as the first, the passes stream from DRAM.
4. Count island sizes on the bench and on `--terrain` while the piles fall.
   The plan assumes most islands are under 15k bodies.
5. Optionally, set NPS4 or "L3 as NUMA" in the BIOS, so `mbind` and pinning
   see the CCX level without new code.

## Open questions

- Should awake bodies be counted all at once, or as an active share of 1M with
  the rest asleep?
- Must results match on every thread count? If not, seams could read stale
  copies and skip even the neighbour flags.
- Should this be a new backend beside `avbd`, so the bench can time them side
  by side, as `avbd` was built beside `native`?
