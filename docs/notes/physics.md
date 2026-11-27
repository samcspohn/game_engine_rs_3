# Physics: one seam, several engines

`engine-physics` puts rigid bodies behind a `PhysicsBackend` trait so rapier,
an engine of our own and PhysX can run the same scene and be timed against
each other. Rapier is the only backend built today.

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
thread pool, and it defaults to 16.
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

16 is the default because it is within about 1 ms of 32 and leaves more cores
for the engine on smaller machines.

Writing poses back to engine transforms costs about 1 ms a frame for 10,000
moving bodies, and reading them out of rapier is under 0.1 ms of that.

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
