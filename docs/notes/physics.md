# Physics: one seam, several engines

`engine-physics` puts rigid bodies behind a `PhysicsBackend` trait so rapier,
an engine of our own and PhysX can run the same scene and be timed against
each other. Rapier and `native`, the engine's own, are built today.

## The pieces

- **Components** a scene authors: `RigidBody`, and `BoxCollider`,
  `SphereCollider`, `CapsuleCollider`, each with a nested `Surface`
  (friction, restitution, density). A collider with no `RigidBody` is a fixed
  body, the same rule Unity uses. That rule exists because the value model
  has no enums yet. A body kind would otherwise be an enum field.
- **`Physics`**, a `System` on each simulating world that has a body. It owns
  one `Box<dyn PhysicsBackend>` and steps it after every component's
  `update` ([frame-loop](frame-loop.md#adding-a-step)).
- **The backend list** in `backend.rs`. Built-in engines come first, then any
  a crate adds with `physics::register(name, make)`. `ENGINE_PHYSICS=<name>`
  picks one for every world made after it is read. An unknown name prints
  the list and uses the first.

## Why the trait is batch-shaped

A backend sees `insert`, `remove`, `set_kinematic_pose`, `step` and `moved`,
keyed by the entity's slot. There is no per-body handle object and no
per-body virtual call inside a step. So one dynamic dispatch covers a whole
step, and a comparison measures the engines rather than the seam. That is
also the shape a GPU or SIMD engine of our own would want: it gets the whole
world and keeps its own layout.

`moved` reports only what the last step could have moved. Rapier answers it
from its active islands, so sleeping bodies cost nothing to write back.

## How bodies stay in step with components

Every physics component's `init` and `deinit` queues one `sync(entity)` to
the frame boundary. `sync` rebuilds that entity's body from whatever
components it has *then*, or removes it if it has none. Attach, detach,
destroy, duplicate and a slot reused in the same boundary all take that one
path, and it is idempotent, so a box spawned with two components is built
twice and comes out the same.

The first `sync` that finds a body adds the `Physics` system, found again
through `World::system_mut`. A world with no physics component never gets
one. An edit-mode document never syncs at all, because `INIT_IN_EDIT` is
false and `sync` skips a world that isn't simulating.

Poses go in as the entity's global pose, with its global scale folded into
the shape sizes. They come back as a local pose when the entity has a parent.

## Time

The backend steps at a fixed `STEP` of 1/60 s, as many times as the frame's
`dt` covers, and at most 4 per frame. A frame slower than that loses
simulated time rather than spiralling. Nothing interpolates between steps
yet.

## Comparing backends

- `cargo run -r -p engine-physics --example bench -- --bodies 10000` builds a
  block of boxes over a ground slab in each registered backend and prints
  insert time, then the mean, p50, p95 and max step, and the `moved`
  write-back cost. It drives the trait directly, with no world, so the input
  is identical for every engine.
- `ENGINE_PHYSICS_TRACE=1` prints the step and write-back time per world
  every 2 s in a running game.
- `cargo run -r -p test-game -- --physics 1000` is the same scene on screen.

`rapier-parallel` is on by default. `ENGINE_PHYSICS_THREADS=N` sizes rapier's
thread pool, and it defaults to 32. It also caps how many engine pool
threads `native` takes, as covered under Threads below.
`ENGINE_PHYSICS_THREADS=1` runs as fast as the serial build. The bench builds
serial with `--no-default-features --features rapier`.
That pool is rapier's own, shared by every world, and separate from the
engine's pool. Without one, rapier would use rayon's global pool of every
core, which measured 3× *slower* than serial here.

A step gets about 10× slower as the boxes go from falling to a settled pile.
With 10,000 boxes, a serial step takes about 4 ms in the first 50 steps and
40–45 ms from step 250 on. So a short bench run mostly measures the fall.
The in-game trace measures the pile, so it reads about 50 ms. Keep `--steps`
at 600 or more when comparing backends.

Measured on this 256-thread machine, 10,000 boxes for 600 steps:

| Build | Mean step | p50 | p95 |
|---|---|---|---|
| `rapier` | 27.4 ms | 30.1 ms | 42.9 ms |
| `rapier-parallel`, 1 thread | 27.4 ms | 29.8 ms | 42.4 ms |
| `rapier-parallel`, 4 threads | 13.0 ms | 11.6 ms | 22.9 ms |
| `rapier-parallel`, 8 threads | 9.4 ms | 8.7 ms | 15.5 ms |
| `rapier-parallel`, 32 threads | 14.0 ms | 15.1 ms | 16.5 ms |

The bench mean is mostly the fall, where fewer threads do best. The settled
pile is the worst case for a frame, and there more threads win. This is the
in-game trace once the 10,000 boxes have settled:

| Threads | Step | Lowest FPS reading |
|---|---|---|
| 4 | 20 ms | 10 |
| 8 | 11 ms | 939 |
| 16 | 8–9.6 ms | 1477 |
| 32 | 7.2–8.1 ms | 1685 |
| 64 | 7.6–9.1 ms | 1576 |

32 is the default because it was the fastest here. 64 gained nothing.

Writing poses back to engine transforms costs about 0.6 ms a frame for 10,000
moving bodies, on either backend. See Threads below.

## The native backend

`native` lives in `src/native/` and needs no dependency. It follows Box2D v3,
moved to 3D.

- **Broadphase.** Two bounding volume trees. One holds the awake bodies and
  is rebuilt every step. The other holds fixed and sleeping bodies and is
  rebuilt only when that set changes. A settled scene costs nothing to
  query.
- **Contacts.** Each shape pair has its own test. Box against box tries the
  15 separating axes, then clips a face to up to 4 points or meets two edges
  at one. Faces win near-ties so a resting box keeps the same contact from
  step to step. A capsule against a box takes the closest points, and clips
  to the face when it lies flat.
- **Speculative contacts.** A point is kept while its gap is under 4 × slop
  plus how far the two bodies can travel in one step. The solver lets the
  gap close but never pass zero, so a fast box stops at a surface instead of
  tunnelling into it.
- **Solver.** Soft contacts over 4 substeps, each a solve with push-out and a
  relax without it, then one restitution pass. Overlap of up to `SLOP`
  (5 mm) is allowed at rest, which stops resting contacts flickering. Each
  contact sinks by about that much, more under more weight.
- **Warm starting.** Each step starts from last step's impulses. Points are
  matched by their anchor in the first body's frame. Pairs are keyed by a
  body serial rather than its slot, so a reused slot never inherits old
  impulses.
- **Sleep.** Islands are rebuilt every step by joining awake bodies that
  touch. An island whose bodies have all been under 0.05 m/s for 0.5 s goes
  to sleep and keeps its impulses for when it wakes. A body touching a
  sleeper wakes its island. Removing a body or adding a fixed one wakes the
  sleepers around it.

### Threads

`native` runs on the engine's own pool, not a pool of its own. It uses the
pool's own splitter, so each thread gets one contiguous share of a dispatch
and steals only once it runs out ([thread-pool](thread-pool.md#split)).

- **Contacts.** Each thread queries both trees for its share of the awake
  tree items and builds the contacts. The shares are joined in order, so
  the contact list is the same on any number of threads.
- **Solver.** Contacts are colored first, so that no two of one color share
  a moving body. A color's contacts are then solved in parallel with no
  locks. A fixed or kinematic end is never written, so many contacts can
  share it. Contacts that don't fit in 64 colors run on one thread. The
  order is fixed by the coloring, so results don't depend on the thread
  count, and a test checks two runs match.
- **The rest.** The tree build splits its two halves across threads, and
  the warm-start cache is split into 64 shards that rebuild in parallel.
  Islands are joined with a lock-free union-find that always links the
  larger root under the smaller. So each island's root is its smallest
  body, on any number of threads. Coloring is still on one thread.

The solver numbers its bodies in the awake tree's order, and contacts come
out of the tree in that order too. So share `k` of every color and share
`k` of the body passes cover about the same bodies. The pool gives share
`k` to the same worker on back-to-back dispatches, so those bodies stay in
that worker's cache for all 12 solver passes of a step.

A dispatch recruits one thread per chunk of work, so a small loop uses a
few threads and a big one uses many. A chunk is 32 constraints, 256 bodies
or 32 tree leaves. A loop of one chunk or less runs on the calling thread.
Smaller chunks were no faster, and every larger chunk tried was slower at
every pile size. The pool's default grain of 256 was too coarse to steal
from, so a thread steals 8 constraints, 64 bodies or 16 leaves at a time.

`ENGINE_PHYSICS_THREADS` caps the recruits. It defaults to one thread per
core, so 64 on this machine, because a core's second thread made every pile
slower. In the bench on one node, the settled pile takes this long:

| Bodies | 16 threads | 32 | 64 | 96 | 127 |
|---|---|---|---|---|---|
| 10,000 | 9.7 ms | 7.9 ms | 7.3 ms | 8.1 ms | 8.3 ms |
| 20,000 | 19.3 ms | 14.4 ms | 13.3 ms | 14.0 ms | 14.5 ms |
| 40,000 | 45.0 ms | 33.7 ms | 31.0 ms | 32.4 ms | 43.5 ms |
| 80,000 | 81.3 ms | 58.7 ms | 51.9 ms | 54.1 ms | 68.4 ms |

So the best thread count doesn't grow with the pile. 64 is best at every
size, and 32 is within 15% of it. The step grows about linearly with the
pile, and adding threads past 32 barely helps, for two reasons.

- **Memory.** A constraint is about 900 bytes, because it always holds 4
  points of 3 rows each. At 80,000 bodies that is about 160 MB, read 13
  times a step. The solver passes stop speeding up at about 32 threads.
- **One-thread phases.** Coloring, the top splits of the tree build, the
  awake list and the island assignment still run on one thread. At 80,000
  bodies they are about 7 ms of a 52 ms step.

Three fixes found while testing scaling. Each step used to unmap the
constraint buffer and fault it back in, about 5 ms at 40,000 bodies, so the
constraints and contacts now keep their buffers between steps. Joining
islands on one thread took 3 ms at 40,000 bodies. And the wake scan and
the moved list are parallel now.

The write-back to engine transforms runs in parallel too. It uses the same
split of slots as the engine's component sweep, so each pose is written by
the thread that sweeps that entity. Each task reads a parent's global pose
once, because every box under one parent would otherwise queue on that
parent's lock. It runs every frame, so with no moved bodies it
returns at once, and under 1,024 poses it stays on one thread. A dispatch
over every task of a 1M-entity world cost the frame more than that.

In the game, once 10,000 boxes have settled:

| Backend | Step | Write-back | Lowest FPS reading |
|---|---|---|---|
| `native`, blocks from a shared counter | 12.2 ms | 0.94 ms | 744 |
| `native`, the pool's splitter | 10.5 ms | 0.94 ms | 1169 |
| `native`, bodies in tree order | 10.1 ms | 1.43 ms | 1171 |
| `native`, parallel write-back | 10.1 ms | 0.56 ms | 1304 |
| `rapier` | 6.2 ms | 0.60 ms | 2421 |

All rows use 32 threads. The write-back rose with tree order because the
poses then came out of slot order, until the write-back grouped them by
slot.

### Stalls on all 128 threads

At first, all 128 threads made a step take 45–190 ms, with frames near
1 FPS. Two things caused it, and both are fixed.

- **Late workers.** A dispatch waited for every worker it claimed. With
  128 workers on 128 CPUs, the desktop's other processes kept one of them
  off its CPU for about 3 ms, and every dispatch paid that. The pool now
  takes back a claimed worker that hasn't started
  ([thread-pool](thread-pool.md#late-workers)).
- **A lock in `collect`.** Each chunk pushed its output under one mutex,
  and at 128 threads every worker slept on it 6–12 times a step. Chunks now
  claim a slot with an atomic counter.

In the game at 10,000 boxes, 128 threads still gives frames near 10 FPS at
worst, while 64 gives a step of 8–9 ms and FPS readings above 1,500.

The bench isn't confined to one socket the way the engine is, and memory
shared across the two sockets made it scale badly. Run it under `numactl
--cpunodebind=0 --membind=0` to compare. Its `settled` column is the mean of
the last quarter of the steps, once the pile has landed and contacts peak.

Rapier's pile falls asleep after about 30 s in the game. The native pile
doesn't. By step 800, about 300 of its boxes are still sliding and tumbling
at the edges of one connected pile, and that keeps the whole island awake.

## Adding a backend

Implement `PhysicsBackend`, and either add an entry to `BUILTIN` behind a
cargo feature (as `rapier` is) or call `physics::register` before the first
world simulates. A backend must use `GRAVITY` and treat `key` as an opaque
`u32`, so the bench compares like with like.

`engine-physics` is an rlib, not a dylib like the other engine crates. Its
copy lives inside `engine.so`, so the editor and a script dylib still share
one backend list. As a dylib it would also have its own copy of `log` and
`arrayvec`, which `engine-render.so` already carries, and rustc refuses to
link that.

- [frame-loop](frame-loop.md)
- [scripts](scripts.md)
