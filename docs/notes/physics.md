# Physics: one seam, several engines

`engine-physics` puts rigid bodies behind a `PhysicsBackend` trait so rapier,
an engine of our own and PhysX can run the same scene and be timed against
each other. Rapier, `native` (the engine's own), `avbd` (`native` with another
solver), and `islands` and `islands-async` (`avbd`'s solve run block by block,
see [physics-million-awake](physics-million-awake.md)) are built today.

## The pieces

- **Components** a scene authors: `RigidBody`, and `BoxCollider`,
  `SphereCollider`, `CapsuleCollider` and `MeshCollider` (see [Triangle
  meshes](#triangle-meshes)), each with a nested `Surface` (friction,
  restitution, density, rolling resistance). A collider with no `RigidBody` is
  a fixed body, the same rule Unity uses. That rule exists because the value
  model has no enums yet. A body kind would otherwise be an enum field.
- **`Physics`**, a `System` on each simulating world that has a body. It owns
  one `Box<dyn PhysicsBackend>` and steps it in a background task, started
  after every component's `update`
  ([frame-loop](frame-loop.md#adding-a-step)). Before each step it runs
  every component's `physics_update` ([pushes](#pushes-and-physics_update)).
- **The backend list** in `backend.rs`. Built-in engines come first, then any
  a crate adds with `physics::register(name, make)`. The first,
  `islands-async`, is the default, ahead of `avbd`, `native`, `islands` and
  rapier.
  `ENGINE_PHYSICS=<name>` picks another for every world made after it is read.
  An unknown name panics with the list. It never runs some other backend in
  its place.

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

Each physics component's `ON_CHANGE` hook gets every slot it was added to or
removed from since the last boundary ([spawn-many](spawn-many.md)). The hook
adds them to the `Physics` system's dirty list and queues one `sync` when the
list was empty. `sync` sorts and deduplicates the list, describes each body
from whatever components it has *then* on the pool, and records an insert,
or a remove if it has none. The changes wait for the next physics job, which
makes them before it steps. Attach, detach, destroy, a copy and a slot reused
in the same boundary all take that one path. A box spawned with two
components is built once, and 33k bodies from one batch are one `sync`. A
`MeshCollider` whose mesh finishes loading goes back on the same list.

- **Edits.** An inspector edit or its undo goes through
  `World::set_property`, which runs the hook too
  ([spawn-many](spawn-many.md#change-hooks)). A script that writes a
  collider's fields calls `World::changed::<T>(entity)`.
- **Rebuilt bodies keep their motion.** A backend's `insert` over a body it
  already has keeps that body's velocity and spin, so growing a falling ball
  doesn't stop it. `sync` keeps the slot generation each body was built for,
  and removes the old body first when the slot now holds another entity.
- **Teleports.** Writing a dynamic body's transform doesn't move its body,
  and the next results overwrite it. `physics::set_pose` writes the
  transform at the boundary and rebuilds the body there, keeping its
  velocity. Spotting script writes instead would need a bit per transform
  write that physics owns, because physics' own write-back sets the
  renderer's dirty bits and only staging clears them.
- **A rebuilt body drops its old poses.** Every key `sync` rebuilds goes in
  `gone`, so the running job's and the next job's results for it are
  dropped. They still come from the old body and would undo a teleport.
- **Fixed and kinematic bodies follow their transform.** Each job start reads
  their global transforms in parallel. A kinematic body sends its pose as its
  target. A fixed body that moved, or either kind rescaled, goes back on the
  dirty list and is rebuilt, which wakes the sleepers around both places.

The first hook in a simulating world adds the `Physics` system, found again
through `World::system_mut`. A world with no physics component never gets
one. An edit-mode document never syncs at all, because the hook skips a
world that isn't simulating.

Poses go in as the entity's global pose, with its global scale folded into
the shape sizes. They come back as a local pose when the entity has a parent.

## Time

The backend steps in a background task on the engine's pool, so a frame never
waits for it. Each frame adds its `dt` to the time owed, up to two steps, so
the part of a frame past a step carries to the next. Capped at one step,
frames at 40 fps owed a step only every second frame, so physics ran 20 steps
a second at 0.67× speed with nothing to simulate. Once the last job is done
and a step is owed, the frame starts a job that makes the body changes queued
since and takes one step. While a job runs, frames go on.

The step is 1/30 s. A project sets its own with `physics_step` (in seconds)
in `project.json`, and code with `physics::set_step_size`, which wins over
the project and applies from the next job. A `physics_step` that isn't a
positive number is reported, and the step stays 1/30 s. One step covers
every world.

A job never takes more than one step, and time owed past two steps is
dropped. So when a step takes longer than the time it covers, the world runs
in slow motion instead of falling behind, and the frame rate doesn't drop
with it.

A step that grew toward the time a job took, smoothed and capped at 1/12 s,
was tried and taken out. On 32 dropped 1,000-box piles, both backends were
clean up to a 1/12 step, but at 1/8 `avbd` let boxes through the floor and
piles stopped falling asleep. At 1M boxes a 1/12 step cost 1.65× a 1/24 one
while the piles fell, so the landing ran no closer to real time, about 0.26×
against 0.23×. Only settling sped up, to about 1.0× against 0.25×.

Letting a job take several steps to catch up could make the step count
swing between 1 and 4, so results would come at uneven times. That was one
suspect for a stutter seen in the game, not a measured cause. Before the
background job, an 80,000-body pile ran all 4 steps every frame, at 3 fps
on rapier and 7 fps on `avbd`.

The job and the frame split the pool while a step runs. Physics recruits only
from the top 7/8 of its threads, and every other dispatch recruits only below
them. Between steps the frame gets the whole pool, so a scene without physics
is untouched. Before the split, the frame's transform staging recruited every
idle worker about 800 times a second. With 1M boxes in 1,000 piles on a
128-thread pool, a step took 400 to 550 ms in the game against 200 ms in the
bench, and staging took 288 µs a frame with spikes to 27 ms. With the split, a
step takes 200 to 290 ms, staging takes about 90 µs with spikes under 9 ms,
and the frame rate goes from about 760 to 790. A 256-thread pool now matches
the 128-thread one, where it used to take 400 to 850 ms a step. The frame can
no longer wake the SMT siblings during a step, so they park instead of
spinning on physics' cores.

Frame shares of 1/16 and 1/4 of the threads both did worse. At 1/16, staging
took 122 µs, and at 1/4 the step took about 235 ms. The bench builds its teams
the same way, so it measures physics without the frame's share. That made a
1M-body step about 230 ms there, against 200 ms with every thread.

Each frame writes every moving body's pose blended between its last two
finished steps, by the time since the newest came. They blend over the time
the steps cover, or over the time the job took when that was longer, so slow
motion stays smooth too. That shows each body one job late. A body that drops
out of the results, because it fell asleep, is written where it was headed and
then left alone. Once the blend reaches the newest poses, frames stop writing
until the next results come. `ENGINE_PHYSICS_INTERPOLATE=0` writes each
finished step once instead, as it comes, so motion moves in steps when the
frame rate is above the physics rate. It was the default while a stutter was
traced, and the stutter turned out to be the pool sharing described above.

A body changed or removed while its results blend gets no more writes from
them, because its slot may already hold another entity. Its next results
start it from their own pose, so a new body in a reused slot doesn't blend
in from the old one. A body removed while a job runs has its pose in that
job's results dropped. The job shares the pool with the frame, so the
workers each `avbd` team gets depend on what the frame is using at the
time.

## Queries

`physics::raycast(world, origin, direction, max)` returns the nearest body
the ray hits, with the point, the normal and the distance. It reads a
snapshot the job hands out when it finishes, so a query never waits for a
step and any number of `update`s can cast at once. Only `native` and `avbd`
make snapshots. On rapier a cast finds nothing and warns once.

- **What a ray sees.** The newest finished step, which is ahead of the
  blended poses on screen, the same as Unity's queries. A body spawned since
  that step isn't in it yet. A body changed or removed since is left out
  until a snapshot made after the change, so a hit never names an entity
  that took over a destroyed body's slot. A ray passes through a shape it
  starts inside, so a body can cast from its own center.
- **The trees are the broadphase.** At the end of each job, after the step,
  the job builds the awake tree and the two resting trees for its *next*
  step. Queries walk those same trees, so a snapshot builds no tree of its
  own. The next job steps on them before it builds new ones. Each tree is
  behind an `Arc` with a spare, so a tree a query still holds is never
  rebuilt in place.
- **Changes lag one step.** Because the next step's trees are built before
  the frame's inserts, removals and kinematic moves reach the job, the job
  applies them after its step. A change clears the prepared trees, so that
  step prepares again and stays correct. A body spawned this frame starts
  moving one step later than it did before queries. A removed body still moves
  in the step of the job that removes it, so its pose is dropped from that
  job's results too. Otherwise a new entity in its slot takes that pose.
- **Two pose buffers, by key.** Keys are stable, so the buffers never
  reorder. Queries read the front one. The job writes each awake body's pose
  into the back one in the same pass that lists the moved bodies. When it
  hands out a snapshot, any pose written for the last snapshot but not this
  one is copied in from the front, then the buffers swap. A body that falls
  asleep is written twice and then never again, so sleeping bodies cost
  nothing. Each body's shapes live in a table beside the job and change only
  when the body does.
- **What it costs.** At 1M boxes in 1,024 piles, the hand-out is 0.2 to
  0.3 ms. The pose writes add about 1.5 ms to `moved` while everything falls
  and nothing once it settles. Whole steps showed no difference beyond noise.
  Two runs of the same build differ by up to 8% while falling, which is more
  than turning off the pose writes or building the trees at the start of the
  step changed.
- **A lock each thread reads alone.** What queries read sits behind
  `ReadMostly` (`read_mostly.rs`), where each thread counts its reads on a
  cache line of its own. Under `parking_lot`'s `RwLock` every cast wrote the
  one reader count, and a cast took 3.2 µs at 128 threads, 1.6 µs at 32 and
  270 ns at 8, against 6 bodies. With `ReadMostly` it takes 75 ns at any
  thread count. A write waits for every thread's count to drain, so only a
  snapshot's hand-out and `clear` write. Forgetting a changed body sets a
  per-key stale flag under a read, because spawning 1M bodies forgets 1M
  times.
- **Timing casts.** `cargo run -r -p test-game -- --fountain 2000` loads
  `scenes/fountain.scene` and launches 2,000 cubes a second. Each casts from
  where it is to where it will be next frame, and bounces off what it meets
  (`crates/test-game/scripts/src/fountain.rs`). Once a second it prints how
  many are alive, the rays and hits, the ns per ray, and how many it launched.
  Each frame's launches are one `spawn_many` batch, and the FPS line's
  `boundary` times building them ([spawn-many](spawn-many.md)).
- **Only 1 projectile slot in 64 times its ray.** Two clock reads per ray cost
  about as much as the cast, and timing every ray held `--fountain 1000000` to
  85 fps. Sampled, it runs at 114 fps with 680M rays/s, and with
  `--untimed-rays` at 123 to 132 fps with 700 to 735M rays/s. The ns per ray
  still includes about one clock read, so it overstates the cast.
- **What was tried first.** A separate query scene with its own two trees
  cost 6 to 9 ms with one tree and 2 to 3 ms with two, once settled. Pose
  buffers with a copy of every changed pose cost 2 to 4 ms while falling.
  Cloning every body's shapes into each scene cost 20 to 30 ms, most of it
  dropping the old clones on one thread.

## Pushes and `physics_update`

`Component::physics_update(dt, &Transform, &World)` runs once before each
step, with the step as `dt`, for each type with `HAS_PHYSICS_UPDATE`. It
runs on the frame that starts the job, after the last job's results and
snapshot are taken. So queries in it read the state the step starts from,
the same as Unity's `FixedUpdate`. Running it on the job instead would have
it race the frame's spawns, removals and `update`s for the same components.

- **Pushes.** `add_force`, `add_torque`, `add_impulse` and `set_velocity`
  go into a list kept by each thread for each world, so parallel callers
  never wait on one another. A thread's list is behind a lock only the step
  that drains it contends. The step sorts every thread's pushes by body,
  keeping each thread's order, and merges them into one `Pushed` per body.
  A force becomes an impulse of force times the step. A `set_velocity`
  replaces what came before it.
- **Forces add up until the step.** One added every frame from `update`
  is counted every frame, so it grows with the frame rate, as in Unity.
  Multiply by the frame's `dt` and use `add_impulse` for a push spread over
  frames.
- **They act in the next step.** Unlike body changes, which lag a step, the
  job applies pushes before it steps. A push that wakes a body, or speeds one
  up by more than gravity does in a step, outgrows the trees prepared for that
  step, so `native` prepares the step again. `prepare` only reads the last
  step's awake list, the bodies woken since and the kinematic targets, and the
  step uses them up, so a dropped prepare loses nothing. A smaller one is
  inside the slack gravity already needs. A body the job inserts gets its
  pushes after its insert, so a body spawned and pushed in one frame keeps its
  push, and a body it replaces gets none.
- **Stale entities.** A push keeps the slot generation it was made with,
  like `World::destroy`, and the step drops it once the slot holds someone
  else. A push for a dead slot is dropped when it's made, and one for a
  body removed in an earlier step is ignored by the backend.
- **Reading.** `physics::body(world, entity)` returns the pose, velocity,
  spin and mass in the last snapshot, with the same rules as `raycast`.
  Snapshot entries hold velocity and spin beside the pose, which cost
  nothing measurable at 1M bodies. Mass comes from the shapes queries
  already keep.
- **Example.** test-game's physics scene drags a body with the left button
  (`crates/test-game/src/grab.rs`). A critically damped spring, scaled by
  mass and carrying the body's weight, pulls the grabbed point to the
  cursor's ray with a force and a torque.

## Bounce

`native` bounces in its own solver, after Box2D. `avbd` and the `islands`
backends solve positions, so a bounce is set on the velocities after.

- **Before the solve,** each point of a contact with restitution that closes
  faster than 1 m/s is kept with the speed it closes at, from the step's
  starting velocities.
- **After the solve,** each kept point whose contact pushed gets an impulse
  along the normal that sends the two bodies apart at restitution × that
  speed, in one pass in order, as Box2D does.
- **Why not in the solve.** A position solve stops a body at the surface,
  because a contact only forbids overlap and resting there is the least
  motion. Asking it instead to move the bodies apart by restitution × speed
  × dt mixes in the gap closed before the hit, so a ball meeting the floor
  halfway through a step at restitution 1 leaves with almost no speed.
  XPBD sets its bounce after the position solve too.
- **Groups.** Bounces that share a moving body are joined with `native`'s
  union-find, and each group runs in order on one thread while groups run
  side by side. Fixed, kinematic and sleeping ends are only read, so the
  result matches one pass in order. On 1M balls in 1,024 piles at
  restitution 0.5 (`--restitution 0.5` on the bench), the pass took 276 ms a
  step on one thread while the piles fell, and takes 7.9 ms.
- **Cost.** The backend counts bodies with a bouncy shape, and without any
  it skips both passes.
- A ball dropped 5 m at restitution 0.8 rebounds 2.8 m in `avbd` and 3.1 m in
  `native`, against the exact 3.2 m. A step loses about v·dt/2 of height
  on the way up, and `native`'s substeps lose less.

## Rolling resistance

Friction stops a ball sliding but not rolling, so before this a ball pile
rolled apart until angular damping stopped it, and at 1M almost none slept.
It follows Box2D v3.

- **The limit.** A contact resists its bodies turning against each other
  about its two tangents, up to rolling resistance × radius × normal force.
  Only balls and capsules have a radius here. A box tips over its edge
  instead, so it isn't slowed. A pair takes the larger of its two shapes'
  limits.
- **`native`** solves two angular rows after friction, with their combined
  impulse kept inside that limit, and carries the impulse to the next step.
- **`avbd`** adds two angular penalty rows to each constraint on the turn
  since the step began. They are bounded the same way, and their stiffness
  grows only while they hold, like friction's. The force and stiffness both
  carry to the next step, so a ball resting on a slope doesn't creep.
- **Default 0.05.** A ball then slows at about 0.35 m/s², and from 3 m/s
  rolls about 12 m before it sleeps in either solver. A test checks this.
- **Rapier** has no rolling resistance on its colliders, so it ignores the
  setting.

## Triangle meshes

A `MeshCollider` collides with a mesh asset's triangles. It holds the same
`MeshId` a `MeshRenderer` draws, so a body collides with what it shows.
test-game's `--terrain` builds its hills in code, registers them with
`AssetRegistry::request` on a made-up path and `resolve`, and gives that one
id to both components.

- **Fixed or kinematic only.** A mesh is a hollow surface with no mass. A
  `MeshCollider` on a dynamic body is reported and left out, and a backend's
  `insert` panics on one.
- **A mesh still loading.** The body is built without it, and `Physics`
  builds the body again once the mesh resolves. A mesh that failed to load
  is reported.
- **Scale** is applied to the vertices, so a non-uniform scale is exact.
- **Both sides** of a triangle collide, so a mesh needs no winding.
- **`native`** gives the whole mesh one leaf in the resting tree. A pair with
  it walks the mesh's own tree of triangles with the other shape's box,
  turned into the mesh's frame. Each triangle it meets is tested on its
  own and makes its own contact, keyed by its index so the warm start
  matches it next step.
  - A ball takes the closest point on the triangle.
  - A capsule takes the closest points of its segment and the triangle, and
    clips its segment to the triangle when it lies flat, for two points.
  - A box tries 13 separating axes: the triangle's face, the box's 3 faces
    and 9 edge pairs. It then clips the box's face to the triangle, the
    triangle to the box's face, or meets two edges, with the same tie rules
    as two boxes.
- **Shared edges.** Each triangle tests alone, so near a seam it can find a
  normal that points sideways out of its edge, toward a body that sits on
  the neighbour. On a flat or gently bending surface that normal is a wall
  that isn't there. A sliding box hopped 0.4 m and stopped after half its
  slide, and a sliding capsule after 40% of it.
  - `Mesh::new` joins vertices at the same spot and records, for each edge,
    the far corner of the one triangle across it. An edge on the rim, or
    one shared by 3 or more, has none. That takes 147 ms for the 820k
    triangles of the 1M bench's terrain.
  - A normal within 1° of the face is always kept. One that leans over an
    edge is kept only if the edge is on the rim, or the surface bends away
    there as seen from the body's side and the normal leans no further than
    the neighbour's face. This is the cone of normals the edge really has,
    as Bullet and rapier's `FIX_INTERNAL_EDGES` use.
  - Any other normal is replaced by the face's alone, and only the part of
    the shape over the triangle touches it. The neighbour makes the contact
    for the rest. `shapes_slide_and_roll_over_a_mesh_without_catching_on_its_seams`
    checks a box, capsule and ball crossing a grid diagonally.
- **Rapier** builds a `trimesh` collider with
  `FIX_INTERNAL_EDGES_TWO_SIDED`, its own fix for the same catch. A mesh it
  rejects is reported and left out.

## Comparing backends

- `cargo run -r -p engine-physics --example bench -- --bodies 10000` builds a
  block of boxes over a ground slab in each registered backend and prints
  insert time, then the mean, p50, p95 and max step, and the `moved`
  write-back cost. It drives the trait directly, with no world, so the input
  is identical for every engine.
- `ENGINE_PHYSICS_TRACE=1` prints the step time, steps per frame and
  write-back time per world every 2 s in a running game.
- `steps_per_second()` counts the steps written back over the last second,
  and `speed()` sums the time they simulated, so 1 is real time. test-game's
  overlay shows them as "physics fps at 0.50x speed" beside the frame rate.
  Both sum every world, so they mean one world's rate only when one world
  has physics.
- Both print each phase's time per step, the bench every 100 steps and the
  trace every 2 s. `native` and `avbd` time their phases, and rapier reports
  none.
- `cargo run -r -p test-game -- --physics 1000` is the same scene on screen.
  Left-drag a body to pull it around, and left-drag elsewhere to orbit.
- `--piles N` on either splits the boxes into N separate piles on a square
  grid, two pile widths apart so they land as separate islands.
  `--bodies 1000000 --piles 1024` is the million-body bench.
- `--shape ball|capsule|mixed` on the bench, or `--physics-shape` on
  test-game, swaps the boxes, and mixed takes the three in turn. The ground
  is walled in so balls can't roll off it. test-game's capsules use
  `assets/capsule/capsule.obj`, which fits `CapsuleCollider`'s default.
- The bench prints how many bodies end above 1.2 m, the highest, and how many
  fell below the floor, so a faster backend can't hide a worse pile.
- `--restitution R` on either gives every body and the ground that
  restitution, so the piles bounce as they land.
- `--terrain` on either drops the bodies on generated hills, a triangle mesh
  of 820k triangles at 1M bodies, instead of the flat ground.

At 1M bodies over 300 steps, in ms per step for each 100 steps with `avbd`:

| Shape | Step | Pair search | Awake at 100 / 200 / 300 |
|---|---|---|---|
| box | 177, 148, 79 | 17.7, 16.9, 8.8 | 970k, 293k, 139k |
| ball | 162, 241, 109 | 13.2, 17.7, 14.4 | 1000k, 703k, 349k |
| capsule | 185, 173, 83 | 16.7, 17.4, 10.3 | 999k, 571k, 140k |
| mixed | 212, 175, 73 | 19.5, 19.7, 10.1 | 994k, 439k, 165k |

- On `--terrain`, box is 224, 168, 75 with pair search 30, 26, 10, and
  mixed 229, 204, 113 with pair search 30, 34, 19. Pair search costs about
  12 ms more than on flat ground, because each body near the ground walks
  the mesh's triangle tree.
- Balls and capsules settle because of [rolling
  resistance](#rolling-resistance). Without it nearly every ball was still
  awake at step 300, and the body pass took 94–111 ms the whole run.
- A ball is set 0.15 m off centre in the bench and in test-game. On an exact
  grid the tilt that topples boxes does nothing to a ball, so each pile
  stood as columns of balls and slept at once.
- Mixed piles cost more than boxes while falling. Their body pass takes
  90 ms against 65 ms for boxes, and the team edge pass 9.5 ms against 1.9.

The million-body bench's first 100 steps, with nearly every box awake, on the
default pool at a 1/24 step, in ms per step:

| Phase | `avbd` | `native` |
|---|---|---|
| contacts | 34 (awake tree 5.9, resting trees 6.1, pair search 17.9, sleepers hit 1.8) | 44.2 |
| solve | 152 (prepare 38, color 14, bodies 74, team edge 5.3, dual 3.9, finish 10.2) | 314.9 |
| sleep | 8.2 | 9.8 |
| moved, awake list, tree order, warm cache | 7.4 | 7.8 |
| step | 207 | 376.7 |

As piles settle, sleep grows to about 28 ms and the warm cache to 10 ms, from
rebuilding the trees of resting bodies.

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
  query. A tree is built bottom-up over its boxes sorted along a Z-order
  curve, as in [Building the trees](#building-the-trees). The awake tree is
  queried against itself only for items after the one asking, so each pair
  is found once.
- **Contacts.** Each shape pair has its own test. Box against box tries the
  15 separating axes, then clips a face to up to 4 points or meets two edges
  at one. Faces win near-ties so a resting box keeps the same contact from
  step to step. A capsule against a box takes the closest points, and clips
  to the face when it lies flat. Triangles are in [Triangle
  meshes](#triangle-meshes).
- **Speculative contacts.** A point is kept while its gap is under 4 × slop
  plus how far the two bodies can travel in one step. The solver lets the
  gap close but never pass zero, so a fast box stops at a surface instead of
  tunnelling into it.
- **Rolling resistance.** See [Rolling resistance](#rolling-resistance).
- **Solver.** Soft contacts over 4 substeps, each a solve with push-out and a
  relax without it, then one restitution pass. Overlap of up to `SLOP` (5 mm)
  is allowed at rest, which stops resting contacts flickering. Each contact
  sinks by about that much, more under more weight. Friction is solved before
  the normal rows, see [Sleeping part of a pile](#sleeping-part-of-a-pile).
- **Warm starting.** Each step starts from last step's impulses. Points are
  matched by their anchor in the first body's frame, within a tenth of the
  smaller body's size. The larger body's size let every point of a box on a
  wide ground match the same old point, and fixing that cut an 8-box stack's
  lean in `native` from 1.07 m to 3.2 cm. Pairs are keyed by a
  body serial rather than its slot, so a reused slot never inherits old
  impulses. Last step's contacts are kept in the order they were found, with
  the start of each tree leaf's run. A lookup scans the runs of the pair's
  two leaves, which are short and still in cache. Islands that just woke go
  in a small hash map instead.
- **Sleep.** A body has rested once it has stayed under 0.05 m/s, and
  within 2.5 cm of where it stopped, for 0.5 s. A rested body whose awake
  neighbours have all rested goes to sleep, in an island with the sleepers
  it touches, and the island keeps its impulses for when it wakes. A
  sleeper wakes its island when a body touching it goes past that speed or
  that drift. Removing a body or adding a fixed or kinematic one wakes the
  sleepers around it. See [Sleeping part of a pile](#sleeping-part-of-a-pile).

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
- **The rest.** The curve sort is a parallel radix sort, and the tree build
  splits its two halves across threads. The awake list is kept in last
  step's tree order, so each thread touches the bodies it had last step.
  Islands are joined with a lock-free union-find that always links the
  larger root under the smaller. So each island's root is its smallest
  body, on any number of threads. A big island shares one slot for its
  sleep time, so a thread reads it before writing and skips a write that
  wouldn't lower it. Coloring is still on one thread.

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

`ENGINE_PHYSICS_THREADS` caps the recruits. It defaults to the whole pool,
which is itself one thread per core by default, so 128 on this machine. The
lowest 1/8 of them is left to the frame (see Time). The table below was
measured before the pool pinned its threads, when a core's second thread made
every pile slower. In the bench on one node, the settled pile takes this long:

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
- **One-thread phases.** Coloring and the island assignment still run on
  one thread.

Three fixes found while testing scaling. Each step used to unmap the
constraint buffer and fault it back in, about 5 ms at 40,000 bodies, so the
constraints and contacts now keep their buffers between steps. Joining
islands on one thread took 3 ms at 40,000 bodies. And the wake scan and
the moved list are parallel now.

The table above predates the shared-phase work below. At 80,000 bodies on
128 threads those phases took this long per step:

| Phase | Before | After |
|---|---|---|
| Awake tree build | 3.1 ms | 1.9 ms |
| Rest tree build | 0.3–0.9 ms | 0.25 ms |
| Pair finding and contacts | 8.9 ms | 6.4 ms |
| Sleep | 4.2 ms | 1.9 ms |
| Warm-start rebuild | 3.0 ms | 0.6 ms |
| Awake list and boxes | 2.5 ms | 0.85 ms |

- **Sleep.** Every body of a big island did an atomic `fetch_min` on one
  slot, so the cores fought over that cache line.
- **Warm start.** The old cache was 64 hash maps that pointed into the
  contact list. Its keys hashed poorly in the low bits, and each lookup was
  a random read of a 260-byte contact.
- **Curve order.** The solver numbers bodies in tree order, so the curve
  sort also cut `avbd`'s solve from 30 to 22 ms.
- **Flat build.** The top of a tree splits the curve order at the middle
  until each part has at most 2,048 boxes. Where each node goes follows from
  the box count alone, so one dispatch builds every part, and the few
  hundred nodes above them are bounded after. Forking both halves of each
  split as a nested dispatch went past the pool's nesting limit of 8 at a
  million boxes.
- **Tried and dropped.** Walking the awake tree against itself in pairs of
  nodes found the same pairs but was no faster overall. Leaves of 8 or 16
  boxes cut node visits but not time. A parallel tree-order pass matched
  the serial one.

The write-back to engine transforms uses the same capped dispatch as the
solver, with one thread per 2,048 poses, and `native` gathers the poses in
parallel too. Each thread reads a parent's global pose once, because every
box under one parent would otherwise queue on that parent's lock. With no
moved bodies it returns at once, and under 2,048 poses it stays on the
calling thread.

It used to dispatch over every pool thread, with poses grouped by the
engine's component-sweep split. Spread over both sockets, a pose then cost
1–2 µs, so 80,000 boxes took 9–11 ms a frame. Now they take 0.7 ms, and
10,000 boxes take 0.36 ms instead of 0.58, without the grouping.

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

In the game at 10,000 boxes, 128 threads still gave frames near 10 FPS at
worst, while 64 gave a step of 8–9 ms and FPS readings above 1,500. Pinning
the pool's threads fixed the rest ([thread-pool](thread-pool.md#pinning)).
Pinned, the bench's settled 80,000-box pile takes this long:

| Threads | `native` | `avbd` |
|---|---|---|
| 64 | 43.6 ms | 28.8 ms |
| 128 | 43.5 ms | 27.6 ms |

128 is a little faster from 40,000 boxes up and a little slower below.
In the game at 80,000 `avbd` boxes it gives 33 FPS against 31.

A million boxes in 1,024 piles of about 1,000 (`--bodies 1000000 --piles
1024`), settled:

| Run | `native` | `avbd` | `avbd` p95 | `avbd` max |
|---|---|---|---|---|
| Node 0, 128 threads | 496 ms | 310–311 ms | 318 ms | 323–472 ms |
| Both sockets, 256 threads | 530 ms | 317–341 ms | 387–399 ms | 736–1,155 ms |

Doubling the threads across the second socket gains nothing. The settled
step is the same or up to 10% slower, and the slowest steps are two to
three times as long. A first run in a noisier session read 438 ms on both
sockets, so compare runs from one session.

Timing each phase over the settled quarter shows the second socket is not
the problem here. A core's second thread is. Memory placement matters too,
as [one solver per socket](#one-solver-per-socket) shows.

| Phase | Node 0, 128 threads | Both, 256 threads | Both, 128, one per core |
|---|---|---|---|
| Step | 301 ms | 388 ms | 272 ms |
| Awake and rest trees | 21 ms | 40 ms | 23 ms |
| Pairs and contacts | 53 ms | 47 ms | 38 ms |
| `avbd` body solve | 93 ms | 126 ms | 78 ms |
| `avbd` dual update | 36 ms | 44 ms | 36 ms |
| `avbd` coloring | 15 ms | 21 ms | 14 ms |
| Sleep | 11 ms | 20 ms | 15 ms |

One thread per core on both sockets is the fastest, 10% under node 0's 128
threads. Every step takes about 108 dispatches in all three. With 256 threads
each dispatch splits its work twice as fine over threads that share cores,
and the body solve, trees, coloring and sleep all slow down. Interleaving
the pages over both nodes took 256 threads from 388 to 351 ms, still behind
one per core.

The pool now pins every core's first thread before any second one
([thread-pool](thread-pool.md#pinning)). So the default of one physics
thread per core gets that layout on both sockets. With every thread count
left at its default, a 256-thread pool settles at 288 ms, against 337 ms for
node 0's 128.

The engine used to confine itself to the GPU's socket, and the bench never
did. Memory shared across the two sockets made the bench scale badly then.
Now neither is confined by default (`ENGINE_GPU_NODE_AFFINITY=1` turns it back
on in the engine), and the bench defaults to one thread per core as the
engine does. Run it under `numactl
--cpunodebind=0 --membind=0` to compare. Its `settled` column is the mean of
the last quarter of the steps, once the pile has landed and contacts peak.

Rapier's pile falls asleep after about 30 s in the game. The native piles
now sleep in part, see [Sleeping part of a pile](#sleeping-part-of-a-pile).

### One solver per socket

`avbd` gives each NUMA node's threads, a team, its own slice of the awake
bodies in tree order. Each team solves its own slice color by color, on its
own threads only. A body touching another team's is solved afterwards in one
shared pass per color, about 3,500 of a million. Same-color bodies never
touch, so the result is exactly the one-team solve.

Each team's movers, poses, constraints and edge lists are a buffer of its own,
kept from step to step. When one grows, it gets a new allocation, not a copy
of the old one, at least twice the old size, with huge pages asked for when
over 32 MB. `mbind` binds it to the team's node before anything writes it. A
contact belongs to the team of its first solved body. A test checks with
`move_pages` that every page sits on its team's node, and a 1M run checked up
to 174,000 pages with none off.

| 1M boxes, 1,024 piles, both sockets | Settled `avbd` step |
|---|---|
| One solve over both sockets | 273–279 ms |
| A solve per team, memory on node 0 | 295–296 ms |
| A solve per team, memory per team | 218–232 ms |
| Two independent 500k runs, one per socket | 153–158 ms |

Splitting the work without moving its memory made it slower, because node
1's team read everything across the link.

### Shared phases on both sockets

Timing each phase against 500k boxes on one socket alone showed which ones
didn't gain from the second socket. Those took twice as long at 1M, and
nearly all of them held a pass over every body on main.

| Phase, 1M settled | Before | After | 500k alone |
|---|---|---|---|
| Awake tree | 20 ms | 10–11 ms | 6.2 ms |
| Pairs and contacts | 37–39 ms | 36–37 ms | 31 ms |
| `avbd` coloring | 18–19 ms | 7–9 ms | 5.1 ms |
| Sleep | 11 ms | 5.5 ms | 3.1 ms |
| Tree order | 5.6 ms | 1.6 ms | 0.7 ms |
| Warm-start rebuild | 4.6 ms | 1.8 ms | 0.8 ms |
| Step | 224–233 ms | 192–196 ms | 140 ms |

- **One-thread passes.** Tree order, the body-to-slot maps of `avbd` and
  sleep, sleep's island scan and its atomics, and the coloring's counting
  sort each walked every body on main. They are parallel now.
- **Node counts.** The tree counted a subtree's nodes by walking it, so its
  top took 2.4 million calls on main at 1M boxes. Each level of a median
  split has only two sizes, so a count now takes one step a level. The node
  array is also kept between steps, because the build writes every node.
- **Radix prefix.** The curve sort summed 256 digits across 977 chunks on
  one thread, 5 ms a step. Each digit now sums its own column.
- **Warm runs.** The warm cache cleared a run slot for every possible leaf
  each step, 32 MB. A run left over from an older step now fails a check
  instead, because its first contact belongs to another leaf.
- **Coloring rounds.** A settled million-box pile takes about 9.5 rounds a
  step. Only the first round looks at every body now, as
  [coloring](#the-avbd-backend) says. One run in three spent 72–90 ms
  coloring with the same rounds as the others. The likely cause was every
  thread storing to one shared `changed` flag, and that flag is gone.
- **Placing `bodies` didn't help.** Moving each page of `bodies` and its
  colliders to the node of the team using it changed no phase measurably.

### Building the trees

A tree's build at 1M boxes took 14 ms with its leaf boxes, and now takes
6.3 ms.

- **Sort.** Box centers get a 30-bit Z-order key, which a radix sort orders
  in three 10-bit passes. Eight bits took four passes and 1.7 ms, and 11 bits
  took 1.75 ms, because 2048 buckets spread each chunk's writes too thin.
- **Buffers kept.** Most of the old sort's 7 ms was fresh memory. Each build
  allocated its keys, items and scratch, and freed last step's. On 128
  threads the page faults and the flushes that freeing forces on every core
  cost as much as the sort. The tree now keeps every buffer, and the sort
  takes 1.4 ms.
- **Bottom-up.** The sorted items are cut at the middle into parts of at most
  2,048, and each part is bounded on one thread. The second thread to reach
  a node above the parts bounds it and climbs on, and the first stops, as a
  GPU build does. That took nodes from 1.75 to 0.4 ms.
- **Splits.** Inside a part, a node splits where the highest bit of its keys
  changes, as in Karras's radix tree, so splits follow space. Splitting at
  the middle of the curve order built faster too, but its pair search took
  28 ms against 24. A part's node count then depends on its keys, so it gets
  room for 2n − 1 nodes and leaves the rest unused. An internal node keeps
  its left child's item count, so a query over later items still skips the
  earlier ones.

### The pair search

At 1M boxes the search went from 24.7 to 17.9 ms a step and finds the same
2.67M contacts.

- **One walk per 4 leaves.** Both trees are walked once for each 4
  neighbouring leaves in tree order, with their combined box. That halved
  the walking, from 1.16 to 0.57 thread-seconds a step, but each leaf then
  checked 11.5M found boxes instead of 4.9M. It saved 0.8 ms, and 8 leaves
  was no better.
  - Leaves that neighbour in tree order can still be far apart, mostly once
    few bodies are awake. One such group's walk found 425k boxes, so one
    thread worked while the rest waited, and mixed shapes searched for
    46 ms a step by step 300.
  - So a group whose box is over 8 times its largest leaf walks one leaf at
    a time. That brought mixed shapes' search at step 300 down to 7 ms and
    boxes' from 8 ms to 5.8. Limits of 4 split too many groups, and 16 was
    no different from 8.
- **Four boxes at once.** The 4 leaves' boxes sit in SIMD lanes, so each
  found box is checked against all of them in one go, 1.9 ms.
- **Prefetching.** After that check the group knows every pair it will
  test, so it starts loading their bodies and its leaves' warm runs first.
  The misses then overlap instead of coming one by one, 1.3 ms.
- **Box against box** takes all 15 axes from one rotation of B into A's
  frame, as in Gottschalk's OBB test, rather than 9 cross products and
  square roots, 0.9 ms.
  - An edge axis's length has to come from the other two entries of its
    column. `sqrt(1 − r²)` cancels to about 3e-4 for near-parallel edges,
    so that axis wasn't skipped, and its separation was noise. Stacked boxes
    lost contact and no pile ever slept. A test turns a stack of two boxes
    200 ways to catch this.
- **Many box pairs at once.** A group's box pairs run their 15 axes
  together in `native/separate.rs`, one pair per SIMD lane, then each pair
  that touches is clipped on its own. A batch has no early exit, but every
  lane's answer matches the one-pair test, and a test checks that.
  - 8 lanes with AVX2 saved 1.8 ms and 4 lanes 1.0 ms. The lane count is
    picked when the program starts rather than at build time, so one binary
    runs on any x86-64. `ENGINE_SAT_LANES=1` or `4` forces the others.
  - Building for the native CPU instead changed the whole step by under 2%,
    so the compiler wasn't finding this on its own.
- **What's left** in a contact, in thread-ms at step 60, before the batched
  box test: the exact test about 1,040, finding the two bodies 430, the
  warm-start lookup 420, and building the contact about 500. Finding each
  leaf's warm run once rather than once per pair saved nothing, because the
  run was already cached.
- **Reusing last step's contact didn't pay.** A contact kept B's pose in
  A's frame from its last test, and while B's farthest point stayed within
  a tolerance of that pose, its points were carried along instead of
  testing the shapes again.
  - At 1 mm it fired on 0–15% of contacts while the 100k piles fell, and on
    55–60% once they settled. By then few bodies are awake and they sleep
    within 0.5 s anyway.
  - Finding last step's contact before the test, for every candidate,
    cost 1.5 ms at 1M with reuse switched off. At 1 mm the search over 400
    steps was no faster than without it.
  - At 2.5 mm the piles settled differently, and the search grew to 40 ms
    by step 300.

### Contacts in each thread's buffer

Pairs used to spend 28 ms searching and 8.6 ms copying 1.9 million contacts
of 272 bytes out of each thread's list into one. That copy was
bandwidth-bound, so `native/contacts.rs` now leaves them where they were
found.

- **One buffer per thread slot.** A search call appends to the buffer of
  the thread running it ([thread-pool](thread-pool.md#pinning)), and records
  its run as a part. Parts sorted by their first leaf give the same order
  as before, on any thread count. A pinned thread writes its buffer first,
  so its contacts sit on its own node.
- **Two sets of buffers.** Last step's contacts stay readable for the warm
  start while this step's are found, and the two swap each step.
- **Indexing.** Passes over contacts walk the parts in order. A contact
  looked up by its index finds its part by binary search, among about two
  thousand. The warm cache keeps a leaf's run as its part, start and length,
  because one search call always covers whole leaves.
- **Cost.** Pairs went from 37 to 30 ms and `avbd`'s force writeback from
  9.5 to 8 ms. Sleep and constraint setup each took about 0.4 ms more.

### Sleeping part of a pile

An island used to sleep only once every body in it had rested at the same
time. About 2% of `avbd`'s boxes never stop, about 17 per 1,000-box pile,
so no pile ever slept. At 38 s, 84.6k of 100k boxes in 100 piles were
awake, and 79k of those had rested.

The moving boxes aren't shaking in place, because a rest test by distance
moved changed nothing. Extra damping on slow bodies, 12 iterations and 24
iterations didn't change it either. The solve itself moves them. Their
contact points miss the warm start 6% of the time per step, against 0.1%
for still boxes. And 18% of them sit over 2 cm deep in a neighbour,
against 0.7% of still boxes. One box sat 9 cm deep and bounced at the
speed `ALPHA` pushes out 9 cm, 4.5 mm a step.

So now only rested bodies sleep, and only those whose awake neighbours
have rested too. Those neighbours stay awake as a buffer, so a box that
doesn't stop never touches a sleeper. A sleeper wakes when a body touching
it moves, by speed or by drift. The drift catches a support sliding out
too slowly to pass the speed.

| 100 piles, 100k boxes | awake at 35 s | step |
|---|---|---|
| Whole islands | 84.6k | 26.4 ms |
| Part of a pile | 6.0k | 8.0 ms |
| With two resting trees | 4.2k | 6.3 ms |

| 1,024 piles, 1M boxes, two sockets | awake at 35 s | step |
|---|---|---|
| Whole islands | 841k | 194 ms |
| Part of a pile | 58k | 49 ms |
| With two resting trees | 53k | 31 ms |

The step didn't fall as far as the awake count. Something falls asleep or
wakes on every step, and each time the tree of resting bodies was rebuilt over
every body, 1.8 ms of the 8 ms step at 100k. So bodies that fall asleep now go
in a small second tree, and only that one is rebuilt. A woken body keeps its
leaves, and a query skips them by checking which tree the body sits in. Both
trees are rebuilt as one once the small tree passes an eighth of the big one,
or woken leaves pass half of it. A removed body or a new fixed one also
rebuilds both, because a removal moves another body's index. The settled 1M
step went from 49 to 31 ms. Pairs come out of the two trees in a different
order, so the runs play out differently, and part of that is fewer boxes
awake.

`native` used to creep on a still base. Sleep only made it show, because
a stack of 3 or more boxes on a fixed box crept with sleep off too, 14 cm
in 20 s, while 1 or 2 boxes stood still. The four corners of a contact are
solved one after another, so the first ones take more of the load and the
box turns slightly. Friction was solved after them and turned that turn
into a slide. Solving friction first, as Box2D v2 does, fixed it:

| | 8-box stack lean | awake at step 500, 16 piles of 1,024 | awake at step 500, one pile of 4,096 |
|---|---|---|---|
| friction last | 6.7 cm | 78 | 1,497 |
| friction first | 1.4 cm | 3 | 1,141 |

Reversing the corners' order on the relax pass cut the creep as much, but
leaned the stack 2.3 cm and left more of the piles awake.

Per-object sleep is the step after this. Each body would sleep on its own,
and a moving body would wake only the sleepers it touches. A woken body
would wake its own neighbours only if it moves too, so a hit wakes only as
far as the motion spreads, one contact per step. Contacts between two
sleepers would keep their impulses in one map by key. Islands here wake
whole, so one jostle near a sleeping pile wakes the pile for at least
0.5 s.

## The avbd backend

`avbd` is `native` with its solver swapped for augmented vertex block descent
(Giles, Diaz and Yuksel, SIGGRAPH 2025). The trees, contacts, warm-start
cache and sleep are shared, and only `native/avbd.rs` differs. It takes one
step per frame with 6 iterations and no substeps.

- **Bodies, not contacts.** Each iteration gives every moving body one
  Newton step on its own position and turn, with its neighbours held still.
  The body adds up a 6×6 system from its inertia and its contacts, and
  solves it as a 3×3 block and its complement.
- **Forces that grow.** After each iteration every contact sets its force
  to stiffness × error + last force, clamped so the normal only pushes and
  friction stays in its cone. Its stiffness grows while the error is large.
  So a contact ends up hard without ever being a stiff spring.
- **Linear errors.** A contact's error is linearized once at the start of
  the step, so iterations don't rerun the collision test.
- **Starting stiffness.** A contact's stiffness never starts below the
  lighter body's mass over the step squared, the stiffness that moves the
  body halfway to holding the contact in one Newton step. From `K_MIN`, a
  new contact took most of the 6 iterations to stiffen. So a box landing on
  a column sank in and skidded off, and the columns of a dropped pile fell
  at once, where `native` kept them standing for seconds. A contact that
  ramped up within one step also threw boxes. At 1M boxes in 1,024 piles,
  one reached 95 m and about 50 fell through the floor.

  | 1M boxes, 1,024 piles | from `K_MIN` | from mass | `native` |
  |---|---|---|---|
  | above 1.2 m at 5 s | 404k | 464k | 523k |
  | above 1.2 m settled | 401k | 444k | 415k |
  | highest at 5 s | 95 m | 9.2 m | 9.5 m |
  | below the floor at 20 s | about 50 | 1 | 0 |
  | awake at step 200 | 245k | 167k | |
  | settled bench step | 61 ms | 21 ms | |

  More iterations now help, where before they made it worse. On one pile,
  874 of 1,000 boxes stand at 2.5 s with 24 iterations, against 899 in
  `native`. Before, 24 iterations threw 895 of the boxes.
- **Sliding friction.** It also fixed a 1 kg box sliding twice as far as
  friction allows, 11.8 m against 5.9 m, which
  `a_sliding_box_stops_where_friction_says` checks. A contact that stuck
  for one iteration had grown much stiffer than the box's mass. So each
  step took only a fraction of friction's slowing. Weighting a sliding
  contact's tangent stiffness by how much its force was cut also fixed the
  slide. But it shrank the Newton step's stiffness while the force stayed
  at its bound, so 24 iterations threw the pile apart, and together with
  the starting stiffness it braked a slide to 4.3 m. So it was dropped.
- **Friction at any step.** At 1/30 a box slid 6.9 m against 5.9 m, though its
  contact held the full normal force and friction. Every point started at the
  body's starting stiffness, so 4 points made the Newton step 5 times the
  body's own, and 6 iterations applied about three quarters of the slowing. On
  a mesh a box touched 22 points and slowed at a quarter of μg. 24 iterations
  fixed it at every step. Three changes fixed it at 6:
  - A point's tangent stiffness starts from the lighter body's floor shared
    over all its contact points.
  - Friction is bounded by the normal force the point ended last step with,
    or by the lighter body's weight shared the same way for a new contact.
    A new contact let the box fall through its slop in the first iteration,
    and then pushed back at 12 times its weight. Friction that followed it
    braked at twice μg.
  - Friction lasts until a contact has parted by a slop, because a resting
    contact opens in some iterations. Dropping it there slid a box 6.4 m.

  | slide, friction says 5.89 m | 1/24 | 1/30 | 1/60 | 1/120 |
  |---|---|---|---|---|
  | before | 5.95 | 6.88 | 7.42 | 7.94 |
  | after | 5.74 | 5.78 | 5.86 | 5.72 |

At 1/30, 100 piles of 1,000 settle with none awake against 6, and their
settled step went from 0.57 to 0.40 ms. 1M boxes in 1,024 piles end with 712
awake against 1,011, at 5.2 ms against 10.5, but 1 went through the floor.
Sharing the normal floor too also fixed a new contact's first step, but left
44,066 of the 1M awake. A box sliding over a mesh still brakes too hard at
1/60 and below, stopping at 4.9 m at 1/60 and 4.4 m at 1/120, where `native`
slides about 6 m.
- **An open contact** adds only the stiffness that cancels its force, as in
  the paper's equation 14. Leaving it out let a resting body fall freely in
  every other iteration, and a capsule sank through the ground.
- **Coloring.** Bodies are colored so no two of one color touch, and a color
  is solved in parallel with no locks. Each round, a body takes the lowest
  color its higher-ranked neighbours don't have, until nothing changes. The
  rank is a hash of the body's serial, and each step starts from last step's
  colors. That cut coloring from 12 rounds to about 2 and from 16% of the
  step to 1.5%. Lists are sorted, so results don't depend on the thread
  count. Only a body ranked below one that changed can change next round,
  so after the first round only those are looked at. The colors follow from
  the ranks alone, so they come out the same.
- **Memory.** A constraint is a 76-byte header, and its points are kept
  apart at 56 bytes each, against about 226 bytes a point in `native`.
  `avbd` keeps 4 places a constraint, filled or not, and `islands` keeps only
  the points a contact has
  ([prepare](physics-million-awake.md#prepare)).
- **The body pass is most of the step.** At 1M boxes its six iterations
  took 102 ms of a 234 ms step, against 4 ms for the six dual updates over
  the same contacts. So it was waiting and computing, not streaming memory.
  - A body's constraints sit at random places, and loading them was a fifth
    of its time. The loop now prefetches the constraints of the body two
    ahead in its list, both the header and its 4 point places.
    That made 102 ms into 85 ms. Prefetching further ahead, or the
    neighbours' positions too, did not help.
  - The body's own position is read once, and each constraint reads only
    the other end. The linear and cross blocks are summed per row of the
    contact frame before the outer products, since they are linear in each
    point's stiffness and arm. The math runs on `Vec3A`/`Mat3A`. That made
    85 ms into 78 ms.
  - The colors run in order, because a color reads what the one before
    wrote. Running them side by side would race. So an iteration is one
    dispatch per team, and its threads wait for each other between colors.
    A dispatch per color kept only about 40 of a team's 49 or 63 threads
    busy.
  - A team mixes lone cores with cores whose second thread is busy too, so
    its threads run at different speeds. Equal fixed shares made fast
    threads wait 5.5 ms for every 14 ms of work, which was slower than
    before at 84 ms. So each share is cut into up to 32 blocks. A thread
    runs its own from the front, then takes the unstarted blocks of the
    others from the back. That made bodies 79 ms and the team-edge pass
    6.7 ms into 74 and 5.3 ms. A block's flag is read before it is
    claimed, and claiming without that read cost the edge pass 1.5 ms.

The paper's settings, with two changes found on a 20-box stack and a
1,000-box pile:

| | Value | Why |
|---|---|---|
| α | 0.95 | 0.99 eased overlap out too slowly and the stack's bottom box sank |
| γ | 0.999 | 0.99 lost 5% of every contact's force a step, so a box sank 5 cm |
| β | 10⁴ per m | the reference demo's value. The paper's 10 is for its own units |
| iterations | 6 | at 4 the 20-box stack leaned 24 cm, at 6 and 8 it stood straight. 4 took a settled 1M-box bench step from 194 to 172 ms |

A carried-over force is still scaled by αγ as the paper says. Scaling it by
γ alone toppled the stack.

A carried-over force is also capped at k × 1 cm, so it can push two bodies at
most 1 cm apart before it fades. Without the cap, the force a contact took
from an impact came back whole the next step. A resting contact's k is low, so
that force went on pushing well after the bodies parted, and a stack burst
apart. The boxes below were driven up to 1.1 m into the floor in one step, and
some went out its bottom. At a 1/24 step, 129 of 100,000 boxes in 100 piles
fell through. More iterations made it worse, at 219, and a 1/60 step had none.
With the cap none fell through, and the settled step went from 21.9 to 23.7
ms. A 5 mm cap let 1 through and cost more. Other fixes failed:
- β ×10 or ×100 blew up.
- K_MIN of 10³ let 22 through and doubled the settled step.
- Raising k to hold the force within the gap broke the single-precision Newton
  step.
- Carrying no force stopped the piles settling.

The cap also makes a stack sink. A new contact's k is about the box's mass
over the step squared, so at 1/24 the cap held about 10 N. The bottom
contact of an 8-box stack needs about 38 N per corner while it lands, so it
sank to 13 mm. α eases that out over about a second, and the stack fell
asleep first at 10.5 mm. With sleep off it settles at 6 mm. At 1/30 it
sleeps at 8.8 mm. Other fixes cost elsewhere:
- A 4× cap sank it only 7.5 mm, but let 8 of 1M boxes through the floor. A
  2× cap left 516 of them awake at the end against 267.
- Capping at the force the contact held the step before, when that is
  larger, sank it 8.3 mm. But 1 of 1M boxes went through, and 445 stayed
  awake.
- α of 0.9 hopped a box sliding over mesh seams 19 cm. Using it only between
  bodies under 0.05 m/s left 71 of 100,000 boxes awake at 75 s against 6.

At 1/30 the slide fix above stopped holding, see
**Friction at any step** in [The avbd backend](#the-avbd-backend).

On that stack `native` topples, and its top box lands 14.5 m away. `avbd`
stands, sinking about 7 mm per contact. Settled pile times in the bench, on
one node:

| Bodies | `native` | `avbd` | rapier |
|---|---|---|---|
| 10,000 | 7.7 ms | 6.7 ms | 10.8 ms |
| 20,000 | 12.7 ms | 11.0 ms | 23.7 ms |
| 40,000 | 25.9 ms | 20.3 ms | 41.0 ms |
| 80,000 | 45.1 ms | 35.0 ms | 91.1 ms |

At 80,000 bodies `native` solves in about 31 ms and `avbd` in about 22 ms,
and the shared phases take about 13 ms. In the game at 10,000 boxes the
step is 6.6 ms against `native`'s 7.5 ms.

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
