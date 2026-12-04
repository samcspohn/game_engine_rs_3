# Physics: a million awake bodies at 30 fps

A plan for making a step of 1M awake rigid bodies fit in 33 ms on this
machine, and the reasons behind it. Its solver is built as the `islands` and
`islands-async` backends, see [What is built](#what-is-built). The rest of the
plan is not built yet. The other engines are in [physics](physics.md).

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

A heap of 100k connected boxes is one island, so it is cut into blocks of a
few hundred bodies along its curve order. Two blocks that share a contact
meet at a seam. There are two ways to handle a seam, and both are built.

- **Block colors (`islands`).** Blocks that touch get different colors, and a
  color's blocks run while the others wait. Each block still solves its own
  bodies in order, so this is exactly a Gauss-Seidel solve, and the result is
  the same on any thread count.
- **No waiting (`islands-async`).** Every block runs all its iterations at
  once, and reads the bodies across its seams as they are at that moment.
  It never waits, but the result depends on timing.
- **Mass splitting was dropped.** It gives a seam body a copy per block and
  averages them, which an impulse solver needs (Tonge, Benevolenski and
  Voroshilov 2012). AVBD already moves one body at a time with its
  neighbours held still, so coloring the blocks gives an exact solve with no
  copies to average.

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

## What is built

`islands` and `islands-async` are `avbd`'s solve run block by block, in
`native/islands.rs`. The trees, contacts, warm start and sleep are `avbd`'s.

- **Islands** come from this step's contacts, with the union-find sleep
  uses, not from the broadphase yet. A stable radix sort on (island, tree
  index) lists each island's bodies in tree order, the same on any thread
  count.
- **Blocks.** An island of up to 4 pieces stays whole, in a block with the
  islands after it in tree order. A bigger island is cut every
  `ENGINE_ISLAND_BLOCK` bodies, 512 by default. Teams take whole blocks, so a
  block's bodies and constraints sit on one node.
- **A contact on a seam has a copy in both blocks.** Each block reads and
  updates only its own copies, so blocks never write each other's
  constraints. The copy in the first solved body's block gives the forces
  back to the contact. A body's position is the only thing read across a
  seam, and it is stored as atomics so a read never tears.
- **A block that touches no other** runs all its iterations at once in both
  modes, while its data is in cache. Only blocks with seams take turns by
  color in `islands`.
- **A block's dual update** runs right after its own body sweep, not after
  every block's. So a later block in the same iteration sees the new forces.

At 1M boxes over the first 100 steps, nearly all awake, in ms per step:

| | `avbd` | `islands` | `islands-async` |
|---|---|---|---|
| 1,024 piles, mean step | 154 | 106 | 109 |
| 1,024 piles, last quarter | 249 | 162 | 169 |
| 1,024 piles, p95 / max | 254 / 264 | 164 / 170 | 174 / 179 |
| 1,024 piles, solve | 70 | 26 | 26 |
| one pile, mean step | 193 | 126 | 112 |
| one pile, last quarter | 441 | 256 | 223 |
| one pile, p95 / max | 477 / 574 | 283 / 323 | 248 / 287 |
| one pile, solve | 103 | 44 | 27 |

`avbd`'s solve here is its coloring, body pass, team edge and dual update.
`islands`' solve is its body sweeps and dual updates, and it needs no coloring
of bodies.

- **Separate piles cost nothing to keep exact.** No pile is cut, so no block
  has a seam, and the two modes give the same result to the bit.
- **One huge pile costs 1.6× in the solve to keep exact**, 17 ms a step, or
  about a ninth of the step. Each iteration runs one phase per block color,
  and a phase lasts as long as its slowest block. Async has no phases. The
  gap was 2.2× before [prepare](#prepare) shrank the constraints, because
  exact mode reads them back from memory once per phase.
- **Async drives boxes through the floor when seams are dense.** With blocks
  of 128 bodies, 1,836 of the one pile's boxes fell through by step 100. At
  512, 0 to 2 fall through, varying run to run. Exact mode lost none at any
  size.

Before prepare shrank the constraints, on one pile:

| Block size | `islands` solve | `islands-async` solve | async below the floor |
|---|---|---|---|
| 2048 | 161 ms | 31 ms | 0 |
| 512 | 61 ms | 28 ms | 1 |
| 128 | 51 ms | 32 ms | 1,836 |

- **Piles fall asleep sooner.** At step 200 of the 1,024-pile bench, 250k
  boxes were awake against 687k in `avbd`. So the settled quarter of a
  300-step run took 41 ms against `avbd`'s 93. A block's bodies are solved
  in order, so each sweep reaches further than one color's pass. The piles
  stand about 2% lower, with 509k boxes above 1.2 m against 520k.

### Prepare

Prepare is everything between the contacts and the first sweep. It took 40 ms
on the 1,024 piles and 57 ms on one pile, and now takes 31 and 43.

| ms per step, piles / one pile | Before | After |
|---|---|---|
| Islands and blocks | 7.0 / 6.7 | 9.3 / 8.7 |
| Movers and poses | 7.5 / 7.8 | 3.1 / 3.4 |
| Seam entries and their sort | 8.6 / 6.5 | 7.1 / 5.5 |
| Constraints, points and edges | 16.7 / 35.5 | 11.5 / 25.4 |

- **Each body is read once.** A `Body` is about 190 bytes at a random place,
  and prepare read each awake one four times: whether it is solved, its
  mover, its pose, and its position for each of its constraints. One pass now
  copies what the step needs into an array in tree order. Movers, poses and
  positions are filled from it in block order, where the constraints read
  them.
- **Only real points are stored.** A constraint used to hold 4 points, 336
  bytes in all. On the one pile 88% of constraints have one point, and on the
  piles 42% do. So the header (76 bytes) and the points (56 bytes each, now
  with one float of starting error, since the tangents' was always zero) sit
  in separate arrays. That took the one pile's solve from 61 to 44 ms too,
  because the sweeps read less. `avbd` keeps 4 places a constraint, so its
  results and speed are unchanged.
- **One pass per block.** A seam entry carries its contact's point count and
  how many of its ends are in its block. So each block's share of points and
  edges is known before anything is built, and each block then writes its
  constraints, points, edges and offsets in one go, on its team's node.
  `Placed::write_all` sizes the parts and hands out their room unwritten, so
  nothing is written twice.
- **Tried and dropped.** Keeping each contact's two slots in contact order,
  and finding contacts from a cursor rather than a binary search, changed
  nothing.
- **What is left.** Building still reads each 272-byte contact, and most of
  its time is the first touch of each one. The rest is about a dozen passes
  of 1 to 3 ms each. Making the narrowphase write constraints itself, per
  island, would remove the contact read and most of those passes.

### Stutters

The slowest step used to be about twice p95: 570–620 ms against 313–333 on
the one pile. A per-step trace of the phases found two causes.

- **Growing a buffer.** `Vec::reserve` copied the whole old part on one
  thread, then the new pages faulted in one 4 kB page at a time. A 273 to 546
  MB points part took 130 ms to reserve, and the steps that grew took up to
  340 ms to build. A part now takes a new empty allocation when it grows,
  since its old items are thrown away anyway, with huge pages asked for. Its
  team writes it in parallel. The step that grows now costs about 25 ms
  more, not 300.
- **NUMA balancing.** About once a run, the scatter pass of the island sort
  took 80–95 ms instead of 1. The kernel's balancer had unmapped the sort's
  buffer to sample who reads it, so every page faulted. `numactl
  --localalloc` made it go away, and so does the pinned pool now, see
  [thread-pool](thread-pool.md#pinning).

The means dropped too, so part of the old mean was these stalls.

## Experiments before building

1. Count L3, local DRAM and remote DRAM fills in the body pass with Zen 3's
   `ls_dmnd_fills_from_sys.*` events.
2. Done for `islands`, see [prepare](#prepare). The one pile's solve fell
   from 61 to 44 ms with the bytes in exact mode, and not at all in async
   mode, whose blocks stay in cache.
3. Time the 1M bench at 1 iteration and at 6. If each extra iteration costs
   as much as the first, the passes stream from DRAM.
4. Count island sizes on the bench and on `--terrain` while the piles fall.
   The plan assumes most islands are under 15k bodies.
5. Optionally, set NPS4 or "L3 as NUMA" in the BIOS, so `mbind` and pinning
   see the CCX level without new code.

## Open questions

- Should awake bodies be counted all at once, or as an active share of 1M with
  the rest asleep?
- Exact mode on one huge pile waits once per block color per iteration.
  Fewer colors, or blocks shaped so each color has more of them, would cut
  that wait.
