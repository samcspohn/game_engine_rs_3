# Batched spawns and destroys

At `--fountain 1000000` a frame spawns and destroys about 33k entities each.
One at a time on the main thread, they took about 12 ms of a 30 ms frame, and
the workers sat idle about 72% of it. The batch follows the previous engine's
`instantiate_many`: one queued command for many entities, slots reserved up
front, and each entity built on the pool's threads.

## `spawn_many`

`World::spawn_many(n)` describes a batch, and `build` queues it as one change.
`with_transform` and `with` take closures of the entity's place in the batch,
from 0 to `n`, so each entity can differ. The fountain derives each
projectile's aim from that place and a per-batch seed.

At the boundary:

- **Slots.** The batch takes the lowest freed slots first, then new ones.
  `Avail::take` selects them in one pass over the free list and sorts them,
  instead of popping a heap once per slot. Below 1/16 of the free list it
  still pops.
- **Transforms.** Every array grows once. Each slot is written on the pool,
  and its sibling links point at its neighbours in the batch. The chain is
  then spliced onto the root's last child in one step.
- **Components.** Each type's storage is registered and grown to the
  batch's highest slot once. Each slot is then written on the pool, and its
  `init` runs there.

A batch makes unnamed entities at the root, and a transform with a name or a
parent panics. `init` runs on any pool thread, so it must not assume the main
thread. `MeshRenderer::many(mesh, n)` takes all `n` mesh references in one
lock, because `Clone` and `from_id` lock the asset registry per renderer.

## Destroys

Every destroy queued at a boundary is removed together, not only a batch's.
A destroy goes to the world's own `to_destroy` queue as an entity and its
generation. Spawns, copies, edits and `mutate`s share `to_spawn` and run in
the order they were queued, because a `mutate` or an edit depends on what was
queued before it. Both queues keep their size from the last frame, so
33k destroys don't regrow one.

- **One thread** checks that each is still the entity it was queued for,
  collects its subtree, and unlinks it from its parent's child list.
  Neighbours in that list often die in the same frame, so unlinking them at
  once would race.
- **The pool** frees the slots, then deinits and drops their components one
  storage at a time. Only storages one of the slots has a component in are
  visited.
- A repeat destroy, or one under another destroyed entity, still runs once,
  because the first clears the slot's active bit.

So a destroyed entity's components are deinited storage by storage rather
than entity by entity. `deinit` only gets the transform, so it can't see the
difference.

## Spawn records

`MeshRenderer`'s `init` and `deinit` push GPU records from the pool now, so
the queue is 64 shards instead of one mutex. A slot's records always land in
the same shard. That keeps a destroyed slot's `NO_RENDERER` record ahead of
the record of the next entity that spawns into it at the same boundary.

## Small batches

The pool recruits one worker per item, up to every thread. With every
dispatch recruiting like that, a 125-entity batch woke 116 threads about 17
times a frame. At `--fountain 100000` the boundary took 1.2 ms and the frame
rate halved, from about 790 to 400. `parallel::global::parallel_for_per` asks
for one thread per 256 items, so a small batch runs on the main thread.

## Results

| | One at a time | Batched |
|---|---|---|
| `--fountain 1000000` FPS | 32–34 | 83–88 |
| Boundary | about 12 ms (profiled) | 1.5 ms |
| `sim_update` | 13–14 ms | 8.7–9.6 ms |
| Rays a second | 190–220M | 505–513M |
| `--fountain 100000` FPS | 777–804 | 780–817, boundary 85 µs |

The FPS line now prints `boundary`, which is `worlds::apply_pending`.

The table's runs timed every ray. Timing 1 ray in 64 since takes the frame
to 114 fps and `sim_update` to 5.7 ms ([physics](physics.md)). What is left
at 1M a second is the serial part of the boundary. Checking each destroy,
unlinking, and taking and sorting free slots still run on one thread.
